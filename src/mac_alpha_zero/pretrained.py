"""Released weights, downloaded once into a user cache and checked by SHA-256."""

import hashlib
import os
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Weights:
    name: str
    url: str
    sha256: str
    size: str


OTHELLO = Weights(
    name="othello-v0.1.0.safetensors",
    url="https://github.com/natsu0529/mac-alpha-zero/releases/download/v0.1.0/othello.safetensors",
    sha256="7f9d0a671fccd67ba6ac7b29b5719a91b1d27cea216449919efcb04138f66bb6",
    size="1.25 MB",
)


def cache_dir() -> Path:
    """`$MAC_ALPHA_ZERO_CACHE`, else `$XDG_CACHE_HOME/mac-alpha-zero`, else ~/.cache."""
    if path := os.environ.get("MAC_ALPHA_ZERO_CACHE"):
        return Path(path)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "mac-alpha-zero"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(weights: Weights = OTHELLO) -> Path:
    """Returns the cached weights, downloading them first if missing or corrupted."""
    path = cache_dir() / weights.name
    if path.is_file() and _sha256(path) == weights.sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {weights.name} ({weights.size}) to {path.parent}", file=sys.stderr)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as part:
        tmp = Path(part.name)
    try:
        with urllib.request.urlopen(weights.url, timeout=60) as response:
            tmp.write_bytes(response.read())
        digest = _sha256(tmp)
        if digest != weights.sha256:
            raise RuntimeError(
                f"{weights.url} has SHA-256 {digest}, expected {weights.sha256}; not using it"
            )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
