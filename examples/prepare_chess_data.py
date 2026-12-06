"""Turn PGN game records into supervised chess training positions.

    curl -O https://database.lichess.org/standard/lichess_db_standard_rated_2014-12.pgn.zst
    uv run python examples/prepare_chess_data.py lichess_db_standard_rated_2014-12.pgn.zst \\
        --output data/chess/lichess-2014-12.npz --min-elo 2000 --min-seconds 180

The Lichess database is released under CC0. Compressed `.zst` files are read through
the `zstd` command (`brew install zstd`). Games are replayed with the reference rules in
parallel processes; see `mac_alpha_zero.chess_data` for what each record holds. A JSON
file next to the output records the inputs, filters and counts.
"""

import argparse
import json
import multiprocessing
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from mac_alpha_zero import chess_data


def open_pgn(path: str) -> Iterator[str]:
    if path.endswith(".zst"):
        process = subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE, text=True)
        yield from process.stdout
        if process.wait() != 0:
            raise RuntimeError(f"zstd failed on {path}")
    else:
        with open(path) as f:
            yield from f


def convert(chunk: list[tuple[str, str]]) -> list[dict[str, np.ndarray] | None]:
    return [chess_data.game_records(movetext, result) for movetext, result in chunk]


def chunks(args: argparse.Namespace, counts: dict) -> Iterator[list[tuple[str, str]]]:
    chunk = []
    for path in args.inputs:
        for headers, movetext in chess_data.read_pgn(open_pgn(path)):
            counts["read"] += 1
            if not chess_data.accept(headers, args.min_elo, args.min_seconds):
                continue
            counts["accepted"] += 1
            chunk.append((movetext, headers["Result"]))
            if len(chunk) == args.chunk:
                yield chunk
                chunk = []
            if counts["accepted"] == args.max_games:
                break
        if counts["accepted"] == args.max_games:
            break
    if chunk:
        yield chunk


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("inputs", nargs="+", help=".pgn or .pgn.zst files")
    parser.add_argument("--output", required=True, help="the .npz file to write")
    parser.add_argument("--min-elo", type=int, default=2000, help="for both players")
    parser.add_argument(
        "--min-seconds", type=int, default=180, help="base + 40 x increment; 180 drops bullet"
    )
    parser.add_argument("--max-games", type=int, default=0, help="stop after this many (0: all)")
    parser.add_argument("--workers", type=int, default=multiprocessing.cpu_count())
    parser.add_argument("--chunk", type=int, default=256, help="games per worker task")
    args = parser.parse_args()
    if args.max_games <= 0:
        args.max_games = None

    counts = {"read": 0, "accepted": 0, "rejected": 0}
    records = []
    start = time.perf_counter()
    with multiprocessing.Pool(args.workers) as pool:
        for i, results in enumerate(pool.imap(convert, chunks(args, counts))):
            counts["rejected"] += sum(r is None for r in results)
            records.extend(r for r in results if r is not None)
            if i % 40 == 0:
                positions = sum(len(r["action"]) for r in records)
                print(
                    f"{time.perf_counter() - start:7.0f}s  read {counts['read']:,}  "
                    f"games {len(records):,}  positions {positions:,}",
                    flush=True,
                )

    data = chess_data.concatenate(records)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **data)
    summary = {
        "inputs": [Path(p).name for p in args.inputs],
        "min_elo": args.min_elo,
        "min_seconds": args.min_seconds,
        "games_read": counts["read"],
        "games_accepted": counts["accepted"],
        "games_rejected": counts["rejected"],
        "games": len(records),
        "positions": int(len(data["action"])),
        "seconds": round(time.perf_counter() - start, 1),
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
