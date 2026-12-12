# mac-alpha-zero

Game-agnostic batched MCTS and Gumbel AlphaZero–style self-play training on MLX for Apple Silicon. The plan and milestones are in ROADMAP.md; keep it current when scope or measurements change.

This is the research repository. The product is a separate C++ port that uses this repository as its correctness oracle, with the target "strongest agent after one night (8 hours, pretraining included) of training on an M5 with 24 GB, playable on a 16 GB Mac" (ROADMAP.md, "Research repository and product").

## Commands

```sh
uv sync                    # install (Python >= 3.10, managed by uv)
uv run pytest              # tests
uv run ruff check .        # lint
uv run ruff format .       # format
uv run python benchmarks/search_speed.py --backend metal              # search speed (or mlx)
uv run --group bench python benchmarks/search_speed.py --backend mctx # JAX/CPU baseline
uv run python benchmarks/search_speed.py --backend metal --network 64x4 # search speed with a ResNet
uv run python benchmarks/chess_rules_speed.py --backend metal          # chess rules speed (or reference, pgx)
uv run python benchmarks/solver_agreement.py --checkpoint checkpoints/connect4.safetensors # optimal-move rate
uv run mac-alpha-zero play othello                                    # play the released agent (uvx mac-alpha-zero ... once published)
uv run python examples/train_connect4.py --minutes 10                 # train Connect4 end to end
uv run python examples/train_othello.py --minutes 10                  # train Othello end to end
uv run python examples/train_othello.py --minutes 60 --resume         # continue that run
uv run python examples/tictactoe.py --minutes 3 --symmetries          # tutorial game (docs/custom-game.md)
uv run python benchmarks/mac_report.py                                # quickstarts + speed report for issues #10 / #31
uv run python examples/prepare_chess_data.py lichess_db_standard_rated_2014-12.pgn.zst --output data/chess/lichess-2014-12.npz
uv run python examples/pretrain_chess.py data/chess/lichess-2014-12.npz --minutes 30  # supervised chess pretraining
uv run python examples/prepare_chessbench.py --positions 40000000        # ChessBench subset (~5 GB) into data/chessbench/
scripts/pretrain_chessbench.sh 480                                    # prepare + pretrain on ChessBench for 480 minutes
uv run python examples/train_chess.py --minutes 60                   # self-play from the ChessBench weights, half of each batch from ChessBench
scripts/build_edax.sh                                                 # build Edax into third_party/ (once)
uv run python benchmarks/edax_match.py --checkpoint checkpoints/othello.safetensors # score vs Edax levels
uv run python benchmarks/chessbench_moves.py --checkpoint checkpoints/chess-chessbench.safetensors # move quality vs Stockfish win probabilities
uv run python benchmarks/stockfish_match.py --checkpoint checkpoints/chess-chessbench.safetensors # score vs Stockfish Elo levels (brew install stockfish)
```

CI (GitHub Actions, macos-latest) runs lint, format check, and tests. Hosted runners may not expose the Metal GPU, so tests must pass on the MLX CPU device. Speed is measured locally on the M5, never in CI.

## Layout

- `src/mac_alpha_zero/reference/` — slow, single-game NumPy implementations: the correctness oracle. Clarity over speed. Do not optimize these.
  - `game.py` — the `Game` protocol. Values are always for the player to move.
  - `connect4.py`, `othello.py` (explicit pass action 64, so players always alternate), `mcts.py` (PUCT), `solver.py` (depth-limited negamax).
  - `chess.py` — rules with automatic draws (threefold, 50-move, insufficient material), FEN/UCI helpers and `perft`. Actions use AlphaZero's 8×8×73 = 4,672 encoding, seen from the player to move (Black's ranks mirrored). Checked against published perft counts.
- `src/mac_alpha_zero/games/` — batched MLX environments (`BatchedGame` protocol in `base.py`). States are dicts of arrays with a leading batch dimension. `othello.py` uses uint64 bitboards (`own` / `opp` of the player to move) and is checked against the reference and perft to depth 9. `chess.py` runs its rules as Metal kernels, one GPU thread per game, whatever the default device; repetitions use Zobrist keys of the reference's repetition key. It is checked against the reference after every ply of random games and needs Metal.
- `src/mac_alpha_zero/mcts.py` — batched PUCT search. With `dtype=mx.float64` on the CPU it matches `reference.run_mcts` bit for bit; keep it that way (same operation order, first-index argmax tie-break). Write large tree arrays with `x = x.at[i].add(v)` into slots that still hold their initial value: `x[i] = v` copies the whole array, which dominated chess search.
- `src/mac_alpha_zero/kernels.py` — fused Metal kernels (tree descent, backup), one GPU thread per tree. `search(..., use_kernels=True)` must give the same visit counts as the pure-MLX path; tests skip when Metal is unavailable.
- `src/mac_alpha_zero/gumbel.py` — batched Gumbel root selection with Sequential Halving (`reference/gumbel.py` is its oracle; `sequential_halving.py` is the shared schedule). Nodes below the root use PUCT by default. Pass `--improved-nonroot` to use the paper's deterministic rule with MLX descent.
- `network.py` (ResNet + `network_evaluator`), `selfplay.py` (parallel games with auto-restart), `replay.py`, `train.py` (loss and one gradient step), `arena.py` (batched matches between agents). `runner.py` is the training loop that ties them together: it evaluates against a dict of opponents every `--eval-every` iterations, appends the scores to `<checkpoint>.log.jsonl`, saves weights + optimizer + replay buffer + counters next to the checkpoint, and continues from them with `--resume`; `examples/train_connect4.py`, `examples/train_othello.py` and `examples/train_chess.py` call it with per-game defaults (chess starts from pretrained weights via `--init-weights`, waits for `--min-buffer` samples before training, and by default takes half of every batch from ChessBench (`--anchor-fraction 0.5`): without it self-play made the network weaker); checkpoints go to `checkpoints/` (git-ignored).
- `chess_data.py` — supervised chess records from PGN (Lichess database, CC0): replays games with the reference rules, one record per position (state fields for `games.Chess.observe`, move played, result for the player to move). `examples/prepare_chess_data.py` converts `.pgn` / `.pgn.zst` files (needs the `zstd` command) and `examples/pretrain_chess.py` trains on them. Downloaded data goes to git-ignored `data/`.
- `chessbench.py` — DeepMind's ChessBench (CC BY 4.0: credit it wherever weights trained on it go): bag-file and Apache Beam record decoding without Beam, and conversion of `behavioral_cloning` / `state_value` records to the same state fields plus `action` or `value`. Training files are globally shuffled, so their first records are a random sample; `examples/prepare_chessbench.py` fetches only those with range requests. `examples/pretrain_chess.py` takes several `.npz` files, each filling an equal share of every batch.
- `cli.py` — the `mac-alpha-zero` console script (`play othello`). `play.py` holds the terminal game; `pretrained.py` downloads released weights once into `~/.cache/mac-alpha-zero/` (or `$MAC_ALPHA_ZERO_CACHE`) and checks their SHA-256. Tests never touch the network.
- `examples/tictactoe.py` — the custom-game tutorial (`docs/custom-game.md`): reference and batched rules, an exact solver and a training script in one file, tested in `tests/test_tictactoe_example.py`. It is a tutorial, not a milestone game, so it does not change the game order below.
- `stockfish.py` — chess agent that runs Stockfish (GPL-3.0) as UCI subprocesses, one per worker thread, with `UCI_Elo` to limit its strength. It infers the opponent's move from the board change so it can send each game's move history. Never copy its code; its live test skips when `stockfish` is not installed (as in CI).
- `edax.py` — Othello agent that runs Edax as a subprocess (`edax -solve` on all positions of a batch, no book). Edax is GPL-3.0: never copy its code or commit its binary; it lives in git-ignored `third_party/` and its tests skip when it is missing (as in CI).

## Design rules

- Core code is game-agnostic. Each game supplies rules, observation encoding, network config, and its own weights.
- Trees are fixed-shape arrays (`[batch, num_simulations + 1, ...]`), mctx-style. No per-node Python objects outside `reference/`.
- MLX has no `while_loop` / `scan` inside compiled graphs. Data-dependent loops (tree descent) are Python loops or Metal kernels.
- Write a custom Metal kernel (`mx.fast.metal_kernel`) only after profiling shows the bottleneck, and test it against the pure-MLX version.
- Games are done strictly in order: Connect4 (test env) → Othello → chess → 9×9 Go. Don't start the next one until the previous one trains end to end.

## Testing conventions

- Every fast implementation gets an equivalence test against the reference: same inputs, same visit counts / values.
- The reference MCTS is deterministic for a deterministic evaluator (ties go to the lowest action index). Keep it that way.
- Random-rollout MCTS can miss some tactics even with many simulations. Tactical tests use positions whose winning moves were precomputed with `solve` at a deeper depth.
- NumPy and MLX add long arrays in different orders. Bit-for-bit float64 tests on games with many actions (Othello: 65) need evaluators whose priors and values are multiples of a power of two, so the sums are exact.
- MLX 0.32.4 evaluates `mx.exp` at float32 precision even for float64 inputs. Anything that goes through exp or softmax can only be compared to the reference with a tolerance (~1e-6).
- `games/connect4_solver.py` (exact bitboard solver) is only fast for positions with roughly 16+ stones; with fewer it can run for minutes or hours. Never call it on early positions in tests.
- Solver calls deeper than ~5 plies take seconds in Python. Precompute and hard-code their results in tests.
