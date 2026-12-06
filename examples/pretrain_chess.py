"""Pretrain a chess network on human games: predict the move played and the result.

    uv run python examples/prepare_chess_data.py ... --output data/chess/lichess.npz
    uv run python examples/pretrain_chess.py data/chess/lichess.npz --minutes 30

Every 50th game is held out. At each evaluation the log next to the checkpoint gets the
held-out move-prediction accuracy (the most likely legal move is the one played), the
policy cross-entropy, and the value's squared error against the game result. The
learning rate follows a cosine from `--learning-rate` to zero over `--minutes`.
"""

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from mac_alpha_zero import chess_data, games
from mac_alpha_zero.network import AlphaZeroNet
from mac_alpha_zero.train import train_step


def load(path: str, holdout: int) -> tuple[dict, np.ndarray, np.ndarray]:
    data = dict(np.load(path))
    held_out = data["game"] % holdout == 0
    return data, np.flatnonzero(~held_out), np.flatnonzero(held_out)


def targets(data: dict, index: np.ndarray, num_actions: int) -> tuple[mx.array, mx.array]:
    actions = mx.array(data["action"][index].astype(np.int32))
    policy = (mx.arange(num_actions)[None] == actions[:, None]).astype(mx.float32)
    return policy, mx.array(data["result"][index].astype(np.float32))


def evaluate(game, net, data: dict, index: np.ndarray, batch: int = 1024) -> dict:
    net.eval()
    correct = cross_entropy = squared = 0.0
    for start in range(0, len(index), batch):
        part = index[start : start + batch]
        state = chess_data.batch_state(data, part)
        logits, value = net(game.observe(state))
        actions = mx.array(data["action"][part].astype(np.int32))
        legal_logits = mx.where(game.legal_mask(state), logits, -mx.inf)
        correct += (mx.argmax(legal_logits, axis=-1) == actions).sum().item()
        played = mx.take_along_axis(logits, actions[:, None], axis=-1)[:, 0]
        cross_entropy += (mx.logsumexp(logits, axis=-1) - played).sum().item()
        result = mx.array(data["result"][part].astype(np.float32))
        squared += mx.square(value - result).sum().item()
    net.train()
    n = len(index)
    return {
        "move_accuracy": round(correct / n, 4),
        "policy_loss": round(cross_entropy / n, 4),
        "value_mse": round(squared / n, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", help=".npz from examples/prepare_chess_data.py")
    parser.add_argument("--checkpoint", default="checkpoints/chess-pretrained.safetensors")
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--eval-every-minutes", type=float, default=2)
    parser.add_argument("--eval-positions", type=int, default=16384)
    parser.add_argument("--holdout", type=int, default=50, help="hold out every n-th game")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    game = games.Chess()
    data, train, held_out = load(args.data, args.holdout)
    rng = np.random.default_rng(args.seed)
    eval_index = np.sort(rng.choice(held_out, min(args.eval_positions, len(held_out)), False))
    print(f"{len(train):,} training positions, {len(held_out):,} held out", flush=True)

    mx.random.seed(args.seed)
    net = AlphaZeroNet(game.observation_shape, game.num_actions, args.channels, args.blocks)
    net.train()
    optimizer = optim.AdamW(learning_rate=args.learning_rate, weight_decay=1e-4)
    weights = Path(args.checkpoint)
    weights.parent.mkdir(parents=True, exist_ok=True)
    log_path = weights.with_suffix(".log.jsonl")
    log_path.write_text("")

    def report(minutes, steps, losses):
        row = {
            "minutes": round(minutes, 2),
            "steps": steps,
            "positions": steps * args.batch_size,
            "epochs": round(steps * args.batch_size / len(train), 3),
            "learning_rate": float(optimizer.learning_rate.item()),
            "train_loss": round(float(np.mean(losses)), 4) if losses else None,
            **evaluate(game, net, data, eval_index),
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
        index = rng.choice(train, args.batch_size)
        state = chess_data.batch_state(data, index)
        policy, z = targets(data, index, game.num_actions)
        losses.append(train_step(net, optimizer, game.observe(state), policy, z))
        steps += 1
    print(f"saved {weights}; log {log_path}")


if __name__ == "__main__":
    main()
