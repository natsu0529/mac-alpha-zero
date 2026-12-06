#!/bin/sh
# Download part of ChessBench (about 5 GB), convert it, and pretrain a chess network on
# it. Files already downloaded or converted are reused.
#
#   scripts/pretrain_chessbench.sh [minutes]    # default 480
#
# Weights go to checkpoints/chess-chessbench.safetensors, the evaluations every 15
# minutes to checkpoints/chess-chessbench.log.jsonl. ChessBench is CC BY 4.0 (Google
# DeepMind); see src/mac_alpha_zero/chessbench.py.
set -eu
cd "$(dirname "$0")/.."
minutes="${1:-480}"
uv run python examples/prepare_chessbench.py
uv run python examples/pretrain_chess.py \
    data/chessbench/train-policy.npz data/chessbench/train-value.npz \
    --held-out data/chessbench/test-policy.npz data/chessbench/test-value.npz \
    --minutes "$minutes" --eval-every-minutes 15 \
    --checkpoint checkpoints/chess-chessbench.safetensors
