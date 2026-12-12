"""Pretrain a chess network on labelled positions: predict a move and a value.

    uv run python examples/prepare_chessbench.py
    uv run python examples/pretrain_chess.py data/chessbench/train-policy.npz \\
        data/chessbench/train-value.npz \\
        --held-out data/chessbench/test-policy.npz data/chessbench/test-value.npz

    uv run python examples/prepare_chess_data.py ... --output data/chess/lichess.npz
    uv run python examples/pretrain_chess.py data/chess/lichess.npz --minutes 30

Each `.npz` holds the state fields of `chess_data` records plus an `action` (the move to
learn), a `value` (for the player to move, in [-1, 1]) or a `result` (a game result,
used as the value), or both. Every file fills an equal share of each batch and trains
the heads it has targets for. Without `--held-out`, every 50th game of each file (its
`game` field) is held out.

At each evaluation the log next to the checkpoint gets the held-out move accuracy (the
most likely legal move is the target move), the policy cross-entropy, and the value's
squared error. The learning rate follows a cosine from `--learning-rate` to zero over
`--minutes`.
"""

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from mac_alpha_zero import chess_data, games
from mac_alpha_zero.network import AlphaZeroNet

STATE_FIELDS = [k for k in chess_data.FIELDS if k not in ("action", "result")]


class Source:
    """Records `index` of one file, with the targets it has."""

    def __init__(self, data: dict, index: np.ndarray):
        self.data, self.index = data, index
        self.has_action, self.has_value = "action" in data, "value" in data

    def sample(self, rng, n: int) -> "Source":
        return Source(self.data, np.sort(rng.choice(self.index, min(n, len(self.index)), False)))


def load(path: str) -> dict:
    data = dict(np.load(path))
    if "value" not in data and "result" in data:
        data["value"] = data.pop("result").astype(np.float32)
    if "action" not in data and "value" not in data:
        raise ValueError(f"{path} has neither moves nor values")
    return data


def split(data: dict, holdout: int) -> tuple[Source, Source]:
    if "game" not in data:
        raise ValueError("without --held-out, every file needs a `game` field")
    held_out = data["game"] % holdout == 0
    return Source(data, np.flatnonzero(~held_out)), Source(data, np.flatnonzero(held_out))


def gather(parts: list[tuple[Source, np.ndarray]]):
    """Network inputs and targets for records `i` of each source. Missing targets are
    zero with zero weight."""
    state = {f: np.concatenate([s.data[f][i] for s, i in parts]) for f in STATE_FIELDS}

    def column(key, has, dtype):
        return np.concatenate(
            [s.data[key][i] if has(s) else np.zeros(len(i), dtype) for s, i in parts]
        ).astype(dtype)

    def weight(has):
        return np.concatenate([np.full(len(i), float(has(s)), np.float32) for s, i in parts])

    return (
        {k: mx.array(v) for k, v in state.items()},
        mx.array(column("action", lambda s: s.has_action, np.int32)),
        mx.array(weight(lambda s: s.has_action)),
        mx.array(column("value", lambda s: s.has_value, np.float32)),
        mx.array(weight(lambda s: s.has_value)),
    )


def loss_fn(net, obs, action, policy_weight, value, value_weight):
    logits, predicted = net(obs)
    chosen = mx.take_along_axis(logits, action[:, None], axis=-1)[:, 0]
    cross_entropy = mx.logsumexp(logits, axis=-1) - chosen
    policy_loss = (cross_entropy * policy_weight).sum() / mx.maximum(policy_weight.sum(), 1)
    squared = mx.square(predicted - value)
    value_loss = (squared * value_weight).sum() / mx.maximum(value_weight.sum(), 1)
    return policy_loss + value_loss


def evaluate(game, net, sources: list[Source], batch: int = 1024) -> dict:
    net.eval()
    sums = {"correct": 0.0, "cross_entropy": 0.0, "moves": 0, "squared": 0.0, "values": 0}
    for source in sources:
        for start in range(0, len(source.index), batch):
            part = source.index[start : start + batch]
            state = chess_data.batch_state(source.data, part)
            logits, value = net(game.observe(state))
            if source.has_action:
                actions = mx.array(source.data["action"][part].astype(np.int32))
                legal_logits = mx.where(game.legal_mask(state), logits, -mx.inf)
                sums["correct"] += (mx.argmax(legal_logits, axis=-1) == actions).sum().item()
                chosen = mx.take_along_axis(logits, actions[:, None], axis=-1)[:, 0]
                sums["cross_entropy"] += (mx.logsumexp(logits, axis=-1) - chosen).sum().item()
                sums["moves"] += len(part)
            if source.has_value:
                target = mx.array(source.data["value"][part].astype(np.float32))
                sums["squared"] += mx.square(value - target).sum().item()
                sums["values"] += len(part)
    net.train()
    result = {}
    if sums["moves"]:
        result["move_accuracy"] = round(sums["correct"] / sums["moves"], 4)
        result["policy_loss"] = round(sums["cross_entropy"] / sums["moves"], 4)
    if sums["values"]:
        result["value_mse"] = round(sums["squared"] / sums["values"], 4)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", nargs="+", help=".npz files of training records")
    parser.add_argument("--held-out", nargs="+", default=[], help=".npz files to evaluate on")
    parser.add_argument("--checkpoint", default="checkpoints/chess-pretrained.safetensors")
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--eval-every-minutes", type=float, default=2)
    parser.add_argument("--eval-positions", type=int, default=16384, help="per file")
    parser.add_argument("--holdout", type=int, default=50, help="hold out every n-th game")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    game = games.Chess()
    rng = np.random.default_rng(args.seed)
    if args.held_out:
        train = [Source(d, np.arange(len(d["player"]))) for d in map(load, args.data)]
        held = [Source(d, np.arange(len(d["player"]))) for d in map(load, args.held_out)]
    else:
        train, held = zip(*(split(load(path), args.holdout) for path in args.data), strict=True)
    held = [s.sample(rng, args.eval_positions) for s in held]
    for name, sources in (("training", train), ("held out", held)):
        sizes = ", ".join(f"{len(s.index):,}" for s in sources)
        print(f"{name}: {sizes} positions", flush=True)

    mx.random.seed(args.seed)
    net = AlphaZeroNet(game.observation_shape, game.num_actions, args.channels, args.blocks)
    net.train()
    optimizer = optim.AdamW(learning_rate=args.learning_rate, weight_decay=1e-4)
    loss_and_grad = nn.value_and_grad(net, loss_fn)
    weights = Path(args.checkpoint)
    weights.parent.mkdir(parents=True, exist_ok=True)
    log_path = weights.with_suffix(".log.jsonl")
    log_path.write_text("")
    shares = [len(p) for p in np.array_split(np.arange(args.batch_size), len(train))]

    def report(minutes, steps, losses):
        row = {
            "minutes": round(minutes, 2),
            "steps": steps,
            "positions": steps * args.batch_size,
            "learning_rate": float(optimizer.learning_rate.item()),
            "train_loss": round(float(np.mean(losses)), 4) if losses else None,
            **evaluate(game, net, held),
        }
        print(json.dumps(row), flush=True)
        with log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        net.save_weights(str(weights))

    budget = args.minutes * 60
    start = time.perf_counter()
    next_eval, steps, losses = 0.0, 0, []
    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= next_eval or elapsed >= budget:
            report(elapsed / 60, steps, losses)
            losses = []
            next_eval += args.eval_every_minutes * 60
            if elapsed >= budget:
                break
        cosine = 0.5 * (1 + math.cos(math.pi * elapsed / budget))
        optimizer.learning_rate = args.learning_rate * cosine
        parts = [(s, rng.choice(s.index, n)) for s, n in zip(train, shares, strict=True)]
        state, *targets = gather(parts)
        loss, grads = loss_and_grad(net, game.observe(state), *targets)
        optimizer.update(net, grads)
        mx.eval(net.parameters(), optimizer.state)
        losses.append(loss.item())
        steps += 1
    print(f"saved {weights}; log {log_path}")


if __name__ == "__main__":
    main()
