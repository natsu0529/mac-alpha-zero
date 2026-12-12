"""Download part of DeepMind's ChessBench and convert it for examples/pretrain_chess.py.

    uv run python examples/prepare_chessbench.py --positions 40000000

ChessBench labels Lichess positions with Stockfish 16: `behavioral_cloning` gives its
move and `state_value` the win probability for the player to move (see
`mac_alpha_zero.chessbench`). The training files are shuffled, so the first records are
a random sample: only those bytes are fetched, with HTTP range requests through `curl`.
The full test files (about 63,000 positions each) are fetched as they are.

Writes, under `--output-dir`:

- `raw/`: the downloaded bag files (`train-…` holds the first `--positions` records).
- `train-policy.npz`, `train-value.npz`, `test-policy.npz`, `test-value.npz`.
- `chessbench.json`: sources, counts and the license.

Existing files are reused, so a run that stopped can be started again. ChessBench is
released under CC BY 4.0 by Google DeepMind; credit it wherever trained weights go.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from mac_alpha_zero import chessbench

TARGETS = {"behavioral_cloning": "policy", "state_value": "value"}
CHUNK = 1_000_000


def curl(url: str, output: Path | None = None, start: int | None = None, end: int | None = None):
    """Bytes `start` to `end` (inclusive) of `url`, into `output` or returned."""
    command = ["curl", "--fail", "--silent", "--show-error", "--retry", "5", "--location"]
    if start is not None:
        command += ["--range", f"{start}-{end}"]
    if output is not None:
        command += ["--output", str(output)]
    return subprocess.run(command + [url], check=True, stdout=subprocess.PIPE).stdout


def size(url: str) -> int:
    headers = subprocess.run(
        ["curl", "--fail", "--silent", "--show-error", "--head", url],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    for line in headers.splitlines():
        name, _, value = line.partition(":")
        if name.strip().lower() == "content-length":
            return int(value)
    raise RuntimeError(f"no content length for {url}")


def download_prefix(url: str, path: Path, n: int) -> None:
    """A bag file holding the first `n` records of the bag file at `url`."""
    total = size(url)
    index_start = int.from_bytes(curl(url, start=total - 8, end=total - 1), "little")
    n = min(n, (total - index_start) // 8)
    ends = curl(url, start=index_start, end=index_start + 8 * n - 1)
    data_end = int.from_bytes(ends[-8:], "little")
    part = path.with_suffix(".part")
    print(f"downloading {data_end / 1e9:.2f} GB of {url}", flush=True)
    curl(url, part, 0, data_end - 1)
    if part.stat().st_size != data_end:
        raise RuntimeError(f"{part} is incomplete")
    with part.open("ab") as f:
        f.write(ends)
    part.rename(path)


def convert(path: Path, kind: str, output: Path) -> dict:
    start = time.perf_counter()
    data = path.read_bytes()
    n = len(chessbench.limits(data))
    chunks = []
    for first in range(0, n, CHUNK):
        chunks.append(chessbench.convert(data, kind, first, min(first + CHUNK, n)))
        print(f"  {output.name}: {min(first + CHUNK, n):,} / {n:,} records", flush=True)
    joined = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
    del chunks
    np.savez(output, **joined)
    return {
        "records": n,
        "positions": len(joined["player"]),
        "dropped_as_drawn": n - len(joined["player"]),
        "seconds": round(time.perf_counter() - start, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--positions", type=int, default=40_000_000, help="per training file")
    parser.add_argument("--output-dir", default="data/chessbench")
    args = parser.parse_args()

    out = Path(args.output_dir)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    summary_path = out / "chessbench.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update(
        source="ChessBench, Google DeepMind (github.com/google-deepmind/searchless_chess)",
        license="CC BY 4.0",
    )
    for split in ("test", "train"):
        for kind, target in TARGETS.items():
            url = f"{chessbench.URL}{split}/{kind}_data.bag"
            if split == "test":
                raw = out / "raw" / f"test-{kind}.bag"
                if not raw.exists():
                    print(f"downloading {url}", flush=True)
                    curl(url, raw.with_suffix(".part"))
                    raw.with_suffix(".part").rename(raw)
            else:
                raw = out / "raw" / f"train-{kind}-{args.positions}.bag"
                if not raw.exists():
                    download_prefix(url, raw, args.positions)
            output = out / f"{split}-{target}.npz"
            name = output.name
            if summary.get(name, {}).get("raw") != raw.name or not output.exists():
                summary[name] = {"url": url, "raw": raw.name, **convert(raw, kind, output)}
                summary_path.write_text(json.dumps(summary, indent=2) + "\n")
            print(f"{output}: {summary[name]['positions']:,} positions", flush=True)


if __name__ == "__main__":
    main()
