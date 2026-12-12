"""Play a chess network against Stockfish at set Elo levels.

    brew install stockfish
    uv run python benchmarks/stockfish_match.py \\
        --checkpoint checkpoints/chess-chessbench.safetensors

Every game starts after `--opening-plies` random moves, and each opening is played
twice, once with each side to move. Stockfish limits its strength with `UCI_Elo`, which
its authors calibrated against CCRL 40/4 ratings, by picking weaker moves at random.
The score is the mean result (win 1, draw 0.5); the Elo column turns it into a
performance rating, `level + 400 log10(score / (1 - score))`, a rough guide only.
"""

import argparse
import math
import time

import mlx.core as mx

from mac_alpha_zero import arena, games
from mac_alpha_zero.network import AlphaZeroNet, network_evaluator
from mac_alpha_zero.stockfish import stockfish_agent


def performance(level: int, score: float) -> str:
    if score <= 0 or score >= 1:
        return ("<" if score <= 0 else ">") + str(level)
    return str(round(level + 400 * math.log10(score / (1 - score))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--simulations", type=int, nargs="*", default=[128])
    parser.add_argument("--no-policy", action="store_true", help="skip the policy-only agent")
    parser.add_argument("--levels", type=int, nargs="+", default=[1320, 1600, 2000])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--opening-plies", type=int, default=4)
    parser.add_argument("--movetime-ms", type=int, default=100)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.games < 2 or args.games % 2:
        parser.error("--games must be even and at least two for paired openings")

    game = games.Chess()
    start = arena.random_openings(game, args.games // 2, args.opening_plies, args.seed)
    net = AlphaZeroNet(game.observation_shape, game.num_actions, args.channels, args.blocks)
    net.load_weights(args.checkpoint)
    net.eval()

    def policy(state):
        logits, _ = net(game.observe(state))
        masked = mx.where(game.legal_mask(state), logits, -mx.inf)
        return mx.argmax(masked, axis=-1).astype(mx.int32)

    agents = {} if args.no_policy else {"network, policy only": policy}
    for sims in args.simulations:
        evaluator = network_evaluator(game, net)
        agents[f"network + Gumbel, {sims} sims"] = arena.gumbel_agent(game, evaluator, sims)

    print(
        f"{args.games} games per cell, {args.opening_plies} random opening plies, "
        f"Stockfish {args.movetime_ms} ms per move"
    )
    for name, agent in agents.items():
        for level in args.levels:
            began = time.perf_counter()
            opponent = stockfish_agent(level, args.movetime_ms, args.processes)
            result = arena.evaluate(game, agent, opponent, args.games, start)
            print(
                f"{name:<30} vs Stockfish {level}: score {result.score:.3f} "
                f"({result.wins}-{result.draws}-{result.losses}), "
                f"performance {performance(level, result.score)}, "
                f"{time.perf_counter() - began:.0f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
