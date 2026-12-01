"""The `mac-alpha-zero` command."""

import argparse
from pathlib import Path

from mac_alpha_zero import __version__


def _play_othello(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from mac_alpha_zero import play, pretrained

    if args.simulations < 1:
        parser.error("--simulations must be positive")
    if args.path is not None and args.checkpoint is not None:
        parser.error("give the checkpoint once, either as PATH or --checkpoint")
    args.checkpoint = args.checkpoint or args.path
    if args.checkpoint is None:
        checkpoint = pretrained.fetch(pretrained.OTHELLO)
    elif args.checkpoint.is_file():
        checkpoint = args.checkpoint
    else:
        parser.error(f"checkpoint not found: {args.checkpoint}")
    agent = play.othello_agent(
        checkpoint,
        simulations=args.simulations,
        channels=args.channels,
        blocks=args.blocks,
        improved_nonroot=args.improved_nonroot,
    )
    play.play(agent, 1 if args.color == "black" else -1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mac-alpha-zero", description="AlphaZero-style agents on Apple Silicon."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    play_parser = commands.add_parser("play", help="play a game against a trained agent")
    play_games = play_parser.add_subparsers(dest="game", required=True, metavar="game")
    othello = play_games.add_parser(
        "othello",
        help="Othello against the released agent",
        description="Play Othello in the terminal. Without a checkpoint, the released "
        "v0.1.2 weights are downloaded once and checked by SHA-256.",
    )
    othello.add_argument("path", nargs="?", type=Path, help="your own weights instead")
    othello.add_argument("--checkpoint", type=Path, help="same as PATH")
    othello.add_argument("--color", choices=("black", "white"), default="black", help="your discs")
    othello.add_argument("--simulations", type=int, default=32)
    othello.add_argument("--channels", type=int, default=64)
    othello.add_argument("--blocks", type=int, default=4)
    othello.add_argument("--improved-nonroot", action="store_true")
    othello.set_defaults(run=lambda args: _play_othello(args, othello))
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
