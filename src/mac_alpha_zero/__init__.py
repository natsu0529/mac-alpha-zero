"""AlphaZero-style self-play training on Apple Silicon, built on MLX."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mac-alpha-zero")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "unknown"
