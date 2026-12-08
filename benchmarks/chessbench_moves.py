"""Score a chess network's moves with Stockfish's win probabilities for every legal move.

    uv run python examples/prepare_chessbench.py   # fetches the small test files
    curl -o data/chessbench/raw/test-action_value.bag \\
        https://storage.googleapis.com/searchless_chess/data/test/action_value_data.bag
    uv run python benchmarks/chessbench_moves.py \\
        --checkpoint checkpoints/chess-chessbench.safetensors

ChessBench's `action_value` test file (141 MB) gives Stockfish 16's win probability after
every legal move of about 62,500 positions. For a random sample of them, each agent picks
a move and gets:

- accuracy: the share of positions where its move has the highest win probability
  (DeepMind's "action accuracy");
- regret: the mean win probability lost against the best move;
- blunders: the share of moves that lose at least 0.2 of win probability.
"""

import argparse
import time
from collections import defaultdict

import mlx.core as mx
import numpy as np

from mac_alpha_zero import arena, chessbench, games, reference
from mac_alpha_zero.network import AlphaZeroNet, network_evaluator
from mac_alpha_zero.reference.chess import from_fen


def load(path: str) -> dict[str, dict[str, float]]:
    """Win probability of every move, by position."""
    data = open(path, "rb").read()
    moves: dict[str, dict[str, float]] = defaultdict(dict)
    for record in chessbench.records(data):
        fen, move, win_prob = chessbench.decode(record, "action_value")
        moves[fen][move] = win_prob
    return moves


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/chessbench/raw/test-action_value.bag")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--positions", type=int, default=4096)
    parser.add_argument("--simulations", type=int, nargs="*", default=[32, 128])
    parser.add_argument("--batch", type=int, default=256, help="positions searched at once")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    game = games.Chess()
    ref = reference.Chess()
    moves = load(args.data)
    rng = np.random.default_rng(args.seed)
    fens = sorted(moves)
    fens = [fens[i] for i in rng.permutation(len(fens))]
    # Positions the reference rules count as drawn have no legal actions.
    states = []
    for fen in fens:
        state = from_fen(fen)
        if ref.legal_mask(state).any():
            states.append((fen, state))
        if len(states) == args.positions:
            break
    # Win probability by action index, -1 for actions that are not legal moves.
    values = np.full((len(states), game.num_actions), -1.0)
    for i, (fen, state) in enumerate(states):
        for move, win_prob in moves[fen].items():
            values[i, chessbench.move_action(move, state.player)] = win_prob
    best = values.max(axis=1)

    net = AlphaZeroNet(game.observation_shape, game.num_actions, args.channels, args.blocks)
    net.load_weights(args.checkpoint)
    net.eval()

    def policy(state):
        logits, _ = net(game.observe(state))
        return mx.argmax(mx.where(game.legal_mask(state), logits, -mx.inf), axis=-1)

    agents = {"network, policy only": policy}
    for sims in args.simulations:
        evaluator = network_evaluator(game, net)
        agents[f"network + Gumbel search, {sims} sims"] = arena.gumbel_agent(game, evaluator, sims)

    print(f"{len(states)} positions from {args.data}")
    print(f"{'agent':<36}{'accuracy':>10}{'regret':>10}{'blunders':>10}{'seconds':>10}")
    for name, agent in agents.items():
        start = time.perf_counter()
        chosen = []
        for first in range(0, len(states), args.batch):
            part = [s for _, s in states[first : first + args.batch]]
            chosen.append(np.array(agent(game.from_reference(part))))
        chosen = np.concatenate(chosen)
        picked = values[np.arange(len(states)), chosen]
        if (picked < 0).any():
            raise ValueError(f"{name} played a move without a win probability")
        regret = best - picked
        print(
            f"{name:<36}{np.mean(regret == 0):>10.3f}{regret.mean():>10.4f}"
            f"{np.mean(regret >= 0.2):>10.3f}{time.perf_counter() - start:>10.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
