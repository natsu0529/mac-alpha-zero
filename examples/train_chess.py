"""Fine-tune a pretrained chess network by Gumbel self-play.

    scripts/pretrain_chessbench.sh 480   # once, for the starting weights
    brew install stockfish               # optional, to measure strength against it
    uv run python examples/train_chess.py --minutes 60
    uv run python examples/train_chess.py --minutes 120 --resume

The run starts from `--init-weights` (by default the ChessBench network). Every few
iterations the network plays Stockfish at limited strength and the starting weights,
both with search and with the raw policy. The starting weights always use search with
the same number of simulations, so that score shows what self-play added. Games start
from random openings, each played with both colours.
"""

import argparse
import shutil
from pathlib import Path

from mac_alpha_zero import arena, games, runner
from mac_alpha_zero.network import AlphaZeroNet, network_evaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    runner.add_arguments(
        parser,
        checkpoint="checkpoints/chess.safetensors",
        init_weights="checkpoints/chess-chessbench.safetensors",
        blocks=6,
        # One sample is about 24 KB (a 4,672-move policy target), so 100k take 2.4 GB.
        buffer=100_000,
        # The first games to finish are the shortest; training on them alone hurt.
        min_buffer=50_000,
        learning_rate=5e-4,
        eval_games=64,
        eval_every=200,
    )
    parser.add_argument("--stockfish-levels", type=int, nargs="*", default=[1600])
    parser.add_argument("--stockfish-movetime-ms", type=int, default=100)
    parser.add_argument("--stockfish-processes", type=int, default=8)
    parser.add_argument("--opening-plies", type=int, default=4, help="random moves first")
    args = parser.parse_args()
    baseline = args.init_weights
    if baseline and not Path(baseline).exists():
        parser.error(f"{baseline} not found: pretrain first or pass --init-weights ''")
    if args.resume:
        args.init_weights = None  # The run continues from its own saved weights.

    game = games.Chess()
    start = arena.random_openings(game, args.eval_games // 2, args.opening_plies, args.seed)
    opponents = {}
    if shutil.which("stockfish"):
        from mac_alpha_zero.stockfish import stockfish_agent

        for level in args.stockfish_levels:
            agent = stockfish_agent(level, args.stockfish_movetime_ms, args.stockfish_processes)
            opponents[f"Stockfish {level}"] = (agent, start)
    else:
        print("stockfish not found: skipping the Stockfish opponents")
    if baseline:
        net = AlphaZeroNet(game.observation_shape, game.num_actions, args.channels, args.blocks)
        net.load_weights(baseline)
        net.eval()
        agent = arena.gumbel_agent(game, network_evaluator(game, net), args.simulations)
        opponents["start weights + search"] = (agent, start)
    if not opponents:
        # Rollout MCTS, the runner's other default, is too slow in chess.
        opponents = {"random": (arena.random_agent(game, seed=args.seed + 1), None)}
    runner.run(game, args, opponents)


if __name__ == "__main__":
    main()
