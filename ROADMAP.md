# Roadmap

## Goal

A game-agnostic library for batched MCTS and Gumbel AlphaZero–style self-play training, built on [MLX](https://github.com/ml-explore/mlx) and tuned for Apple Silicon.

The claim we want to be able to make, with numbers: **"Train a strong game-playing agent end to end on a single Mac, and know exactly how much strength each GPU-hour buys."**

### Non-goals

- Beating Lc0 or Stockfish in raw playing strength. They are built on distributed compute that a laptop cannot match. We compete on compute efficiency and on running the whole loop on a Mac.
- 19×19 Go and shogi. Too heavy to train meaningfully on a 24 GB laptop.
- Supporting CUDA. Other libraries already cover that.

### Research repository and product (decided December 10, 2026)

This repository is the research repository: reference implementations, experiments and A/B comparisons. The product will be a separate C++ repository. It ports only what wins here and uses this repository as its correctness oracle: same positions, same results.

The target for both is **the strongest agent after one night of training on one Mac**:

- **Budget.** 8 hours of training on the reference machine (Apple M5, 24 GB). Every training step counts, supervised pretraining included. Downloading and converting data does not.
- **Data.** External data is allowed if anyone can download it under an open licence, such as the Lichess database (CC0) and ChessBench (CC BY 4.0).
- **Inference.** The trained agent must also play on a 16 GB Mac.
- **Score.** Strength against Stockfish Elo levels. Runs on other Macs are reported with the chip name.

Starting from rules alone was ruled out. 8 hours of self-play is about 50,000 chess games on the M5, against AlphaZero's 44 million, so the result would be too weak to show which ideas help. The first number to beat is 480 minutes of ChessBench pretraining. With 128-simulation Gumbel search, it scores 0.550 against Stockfish 1600 ([How well the ChessBench weights play](#how-well-the-chessbench-weights-play)). The self-play runs from those weights come on top of that night, so they are 16-hour results under this rule.

The first port is in `../mlx-alpha-zero` (December 10, 2026). Every module matches this repository's results, and it is no faster yet. One 32-simulation Gumbel search over 256 chess games takes 622 ms in C++ and 630 ms in Python. About 40% of that is the network: 33 evaluations at about 8 ms each. The rest is tree work and rules on the GPU, so speed has to come from changing that work, not from leaving Python. A phase-by-phase profile is in `../mlx-alpha-zero/README.md`. The network is 62–65% of a search. MLX convolutions on 8×8 boards run at 1.1–1.8 TFLOPS, against 6 TFLOPS for large matmuls, so a transformer, or a convolution kernel built for 8×8 boards, is the first thing to test.

Speedups in the C++ port (December 10, 2026): running the network through MPSGraph in float16 (2.2 ms per 256 positions, against 7.2 ms in MLX), a Metal kernel for the Gumbel root action and 32 GPU threads per tree in the descent took a 32-simulation search over 256 positions from 311 ms to 120 ms. Chess self-play went from 1.75 to 5.91 games per second (one 3-minute run each). The search results are unchanged. The Gumbel root action, not the descent, was the second largest cost; the same kernel would help `gumbel.py` here.

Training through MPSGraph and network size (December 11, 2026): with gradients from MPSGraph (float16 activations, BatchNorm in float32) and the next batch's pages read ahead, the C++ port trains 64×6 at 24.6 steps of 512 positions per second, and 60 minutes of ChessBench pretraining reach 0.4125 held-out move accuracy. Self-play runs at 9.97 games per second on a quiet machine. At equal time 64×6 beat 96×10 and 128×6: 0.328 against Stockfish 1600 with 64 simulations, against 0.207 and 0.152 with 32 (128 games each, one run). Details in `../mlx-alpha-zero/README.md`.

The first overnight run of the C++ port (December 12, 2026): 6 hours of ChessBench pretraining and 2 hours of anchored self-play for 64×6 scored 0.801 against Stockfish 1600 and 0.477 against Stockfish 2000 with 128 simulations (128 games each, one run), against 0.550 for the 8 hours of pretraining above. The pretrained weights alone scored 0.559, so the self-play phase added 0.24 in two hours.

## Design principles

- **Game-agnostic core, per-game weights.** The core holds search, self-play, the replay buffer, losses, and evaluation. Each game supplies its own rules (batched state transition + legal-move mask), observation encoding, network config, and trained weights.
- **Batched, fixed-size trees.** Like [mctx](https://github.com/google-deepmind/mctx), every tree is a set of fixed-shape arrays (`[batch, num_simulations + 1, ...]`), so thousands of games are searched at once without Python-side tree objects.
- **Stay on the GPU, use unified memory.** Rules, search, and network inference run on the GPU where possible. Work the GPU is bad at (e.g. chess move generation) can run on the CPU and hand results over without copies.
- **Profile before writing kernels.** Custom Metal kernels (`mx.fast.metal_kernel`) are written only where profiling shows the bottleneck.

## What we measured so far (2026-11-18, Apple M5, 24 GB, MLX 0.32.4)

- One PUCT select + backup step over 1,024 trees (128 nodes, 64 actions): about **1.4 ms eager, 0.94 ms with `mx.compile`**. The arithmetic is tiny, so most of this is per-op dispatch overhead.
- `uint64` shifts and bitwise ops run on the GPU and give correct results, so bitboards are viable. One early run produced a value we could not explain, so bitboard ops get their own tests in M0.
- Search-only speed on Connect4 (trivial evaluator, 64 simulations, best of 5, `benchmarks/search_speed.py`), in simulations per second:

  | Batch | Pure MLX | MLX + Metal kernels | mctx (JAX, CPU) |
  |---:|---:|---:|---:|
  | 1 | 722 | 2,908 | 735,632 |
  | 64 | 46,109 | 182,349 | 946,714 |
  | 1,024 | 671,797 | 2,178,195 | 1,154,093 |
  | 4,096 | 1,933,470 | 4,126,741 | 1,004,938 |
  | 16,384 | 3,583,192 | 4,821,925 | 850,456 |

  - The fused descent and backup kernels give exactly the same visit counts as pure MLX and are 2–4× faster up to batch 4,096 (1.35× at 16,384).
  - Against mctx on the CPU we lose badly at small batches (a fixed ~0.35 ms of MLX dispatch per simulation step) and win from batch 1,024 up (1.9× at 1,024, 4.1× at 4,096, 5.7× at 16,384).
  - This is without a network. With one, mctx on a Mac has to run inference on the CPU; that comparison is still to be measured.
  - What limits us now: per-step MLX op dispatch at small batches, and whole-array copies when writing node states and statistics at large batches.
  - Update (2026-12-03): the copies were real. `x[i] = v` copied the whole tree array; `mcts.py` now writes the per-action arrays with `x = x.at[i].add(v)`, which MLX does in place. Connect4 search with kernels is 1.1–1.5× faster than in this table ([Tree writes in place](#tree-writes-in-place)).
- First end-to-end training run (2026-11-19, `examples/train_connect4.py --minutes 10`, defaults: 256 parallel games, 32 Gumbel simulations, 4 blocks × 64 channels, Metal kernels on). Score is the mean result over 128 games (win 1, draw 0.5), half with each side moving first:

  | Training minutes | Self-play games | Policy only vs random | Search vs random | Policy only vs rollout MCTS (100 sims) | Search vs rollout MCTS (100 sims) |
  |---:|---:|---:|---:|---:|---:|
  | 0 | 0 | 0.80 | 0.90 | 0.02 | 0.16 |
  | 3.0 | 6,321 | 1.00 | 1.00 | 0.60 | 0.80 |
  | 7.7 | 11,325 | 1.00 | 0.99 | 0.75 | 0.89 |
  | 10.2 | 12,476 | 1.00 | 1.00 | 0.70 | 0.90 |

  One run, one seed, weak opponents: this shows the loop learns, not how strong it gets. About 20 self-play games per second.
- Search speed with a network (2026-11-20, Connect4, random 64-channel 4-block ResNet at every leaf, 64 simulations, best of 3, `benchmarks/search_speed.py --network 64x4`), in simulations per second:

  | Batch | Pure MLX | MLX + Metal kernels | mctx (JAX, CPU) | Kernels vs mctx |
  |---:|---:|---:|---:|---:|
  | 1 | — | 1,167 | 6,353 | 0.18× |
  | 64 | 8,710 | 51,781 | 17,999 | 2.9× |
  | 256 | 28,307 | 70,485 | 18,899 | 3.7× |
  | 1,024 | 34,885 | 62,789 | 13,621 | 4.6× |
  | 4,096 | — | 50,367 | 9,899 | 5.1× |

  - With a network we beat mctx on the CPU from batch 64 up, by 3–5×. Only batch 1 is slower.
  - Network inference is now nearly the whole cost: the network alone runs about 31k–49k positions/s on the M5 GPU, peaking near batch 1,024 and dropping at 4,096. Search throughput peaks around batch 256.
  - So the next speedups have to come from inference (smaller or compiled network, half precision, batch size), not from more tree kernels.
  - Not measured here: JAX on the Mac GPU (jax-metal). It is covered in the 2026-11-27 comparison below. A trained rather than random network is still unmeasured.
- Search speed against mctx on the Mac GPU ([#31](https://github.com/natsu0529/mac-alpha-zero/issues/31), 2026-11-27). This used the same benchmark and random 64x4 network with 64 simulations, best of 5, at commit `65d84b5`. The Mac was on AC power with other apps closed, and `pmset -g therm` reported no thermal warning before any measurement.
  - **Versions.** jax-metal 0.1.1, the latest release, requires JAX 0.4.34. mctx on Metal therefore ran in a separate Python 3.12 environment with jax and jaxlib 0.4.34, jax-metal 0.1.1, mctx 0.0.5, chex 0.1.89 and pgx 2.6.0. mctx on the CPU ran in that environment and in the project environment (JAX 0.12.1, mctx 0.0.71). The CPU runs set `JAX_PLATFORMS=cpu`, and the Metal runs printed `Metal device set to: Apple M5`.

  Simulations per second, with the network:

  | Batch | Pure MLX (GPU) | MLX + Metal kernels (GPU) | mctx, JAX 0.12.1 (CPU) | mctx, JAX 0.4.34 (CPU) | mctx, JAX 0.4.34 (Metal) |
  |---:|---:|---:|---:|---:|---:|
  | 1 | 602 | 1,532 | 8,258 | 3,419 | 838 |
  | 64 | 29,187 | 54,096 | 23,749 | 14,242 | 14,870 |
  | 256 | 57,436 | 74,855 | 26,367 | 16,465 | 17,435 |
  | 1,024 | 73,366 | 79,804 | 25,018 | 15,230 | 18,273 |
  | 4,096 | 59,699 | 61,374 | 24,487 | 14,342 | Did not finish in 900 s |

  The same run without a network (search only):

  | Batch | Pure MLX (GPU) | MLX + Metal kernels (GPU) | mctx, JAX 0.12.1 (CPU) | mctx, JAX 0.4.34 (CPU) | mctx, JAX 0.4.34 (Metal) |
  |---:|---:|---:|---:|---:|---:|
  | 1 | 760 | 3,012 | 699,453 | 82,051 | 964 |
  | 64 | 48,752 | 197,733 | 962,887 | 409,080 | 18,172 |
  | 256 | 188,885 | 727,656 | 934,469 | 495,686 | 21,535 |
  | 1,024 | 692,857 | 2,355,969 | 1,149,006 | 489,894 | 22,367 |
  | 4,096 | 1,973,838 | 4,355,929 | 1,054,587 | 563,346 | Did not finish in 900 s |

  - **GPU against GPU.** With the network, the Metal kernels were 3.6–4.4× faster than mctx on Metal at batches 64–1,024. At JAX 0.4.34, moving mctx from the CPU to Metal gained only 1.0–1.2× at those batches and was 4× slower at batch 1. With jax-metal 0.1.1, the lead over mctx therefore does not come mainly from the GPU.
  - **GPU against CPU.** Against mctx 0.0.71 on the CPU, the kernels were 2.3–3.2× faster from batch 64 up and 5.4× slower at batch 1. This is below the 3–5× measured on November 20.
  - **Kernels against pure MLX** (same GPU, same visit counts): 2.5× at batch 1, 1.85× at 64, 1.30× at 256, 1.09× at 1,024 and 1.03× at 4,096. At large batches, network inference takes almost all of the time.
  - **jax-metal at batch 4,096.** Both mctx runs on Metal printed nothing more after batch 1,024. They were stopped after 900 s, with and without the network. The night before, the same run had hung for hours inside `BlockUntilReady`. No error was printed.
  - **Correctness on Metal is unverified.** We compared mctx action weights between the CPU and Metal devices at JAX 0.4.34. Without a network they matched at batches 64 and 1,024 but not at batch 1. With the network they differed by about as much as the CPU results of JAX 0.4.34 and 0.12.1 differ from each other, so the check is inconclusive.
  - **Change since November 20.** Pure MLX and mctx on the CPU ran faster than on November 20 with the same MLX, JAX and mctx versions: 57,436 against 28,307, and 26,367 against 18,899, at batch 256. That run used best of 3 without recording other load on the Mac, and the search code changed on November 22. We have not isolated the cause.
  - Not measured: earlier M-series chips, the second part of #31.

  Each cell comes from a command like the one below. Replace `--backend mctx` with `metal` or `mlx` for the MLX columns, and drop `--network 64x4` for search only. Run mctx on Metal with the separate environment's Python and without `JAX_PLATFORMS`.

  ```sh
  JAX_PLATFORMS=cpu uv run --group bench python benchmarks/search_speed.py --backend mctx --network 64x4 --batch 1 64 256 1024 4096 --sims 64 --repeats 5
  ```
- Agreement with the exact solver (2026-11-20, `benchmarks/solver_agreement.py`, 1,000 solved positions from random play with 14–30 stones; "quiet" = the 398 positions without an immediate win). Share of moves that keep the best achievable result:

  | Agent | All positions | Quiet only |
  |---|---:|---:|
  | Random | 0.326 | 0.319 |
  | Rollout MCTS, 100 sims | 0.895 | 0.736 |
  | Rollout MCTS, 400 sims | 0.943 | 0.857 |
  | Network (10-minute run), policy only | 0.741 | 0.671 |
  | Network + Gumbel search, 32 sims | 0.878 | 0.739 |
  | Network + Gumbel search, 128 sims | 0.920 | 0.817 |

  After 10 minutes the network with search is about level with 100-simulation rollout MCTS on these positions and below 400. The positions come from random play, which self-play rarely visits, so this understates in-distribution strength; it is still the honest absolute number we have.
- First Othello training run (2026-11-21, `examples/train_othello.py --minutes 10`, defaults: 256 parallel games, 32 Gumbel simulations, 4 blocks × 64 channels, Metal kernels on). Score over 64 games, half with each side moving first:

  | Training minutes | Self-play games | Policy only vs random | Search vs random | Policy only vs rollout MCTS (8 sims) | Search vs rollout MCTS (8 sims) |
  |---:|---:|---:|---:|---:|---:|
  | 0 | 0 | 0.45 | 0.53 | 0.34 | 0.13 |
  | 3.8 | 1,537 | 0.79 | 0.91 | 0.49 | 0.75 |
  | 7.5 | 3,329 | 0.75 | 0.98 | 0.68 | 0.90 |
  | 10.0 | 4,115 | 0.89 | 1.00 | 0.77 | 0.90 |

  One run, one seed, and an 8-simulation rollout MCTS is a very weak opponent: this only shows that the loop learns Othello. About 7 self-play games per second (Connect4: 20). Gumbel search with a random 64x4 network runs about 32k simulations/s at batch 256, against 70k for Connect4, so the bitboard rules now cost about as much as the network. Random rollouts are slow (8 simulations on 64 boards take about 1.1 s), which is why the baseline is so weak; Edax replaces it.
- First match against Edax 4.6 (2026-11-21, `benchmarks/edax_match.py`, the 10-minute network above, 100 games per cell from 50 random 6-ply openings played with both colours, Edax without its book). Score, then wins-draws-losses:

  | Agent | Edax level 1 | Edax level 2 | Edax level 3 |
  |---|---:|---:|---:|
  | Random | 0.020 (2-0-98) | 0.000 (0-0-100) | 0.000 (0-0-100) |
  | Network, policy only | 0.040 (4-0-96) | 0.000 (0-0-100) | 0.000 (0-0-100) |
  | Network + Gumbel search, 32 sims | 0.090 (9-0-91) | 0.000 (0-0-100) | 0.000 (0-0-100) |
  | Network + Gumbel search, 128 sims | 0.130 (12-2-86) | 0.000 (0-0-100) | 0.000 (0-0-100) |

  After 10 minutes the agent is far below even Edax level 1 and wins nothing at level 2. This is the starting point of the strength curve, and it shows how weak the random and rollout baselines are. The whole table takes about 4.5 minutes.
- First long Othello run (2026-11-21, `examples/train_othello.py --minutes 120`, same defaults: 256 parallel games, 32 Gumbel simulations, 4 blocks × 64 channels, constant learning rate 2e-3, 200k-sample buffer; one seed). Scores during training over 64 games per cell, search with 32 simulations:

  | Training minutes | Self-play games | Loss | Policy / search vs Edax level 1 | Policy / search vs Edax level 2 | Policy / search vs Edax level 3 |
  |---:|---:|---:|---:|---:|---:|
  | 0 | 0 | — | 0.00 / 0.00 | 0.00 / 0.03 | 0.00 / 0.02 |
  | 19.5 | 10,010 | 2.228 | 0.04 / 0.19 | 0.00 / 0.02 | 0.00 / 0.00 |
  | 44.5 | 20,231 | 2.189 | 0.16 / 0.22 | 0.03 / 0.05 | 0.00 / 0.00 |
  | 61.2 | 26,933 | 2.224 | 0.17 / 0.23 | 0.02 / 0.05 | 0.00 / 0.05 |
  | 90.5 | 40,491 | 2.189 | 0.19 / 0.17 | 0.02 / 0.02 | 0.00 / 0.03 |
  | 120.0 | 56,076 | 2.203 | 0.17 / 0.29 | 0.05 / 0.01 | 0.00 / 0.02 |

  The final network over 100 games per cell (`benchmarks/edax_match.py`), score and wins-draws-losses:

  | Agent | Edax level 1 | Edax level 2 |
  |---|---:|---:|
  | Random | 0.020 (2-0-98) | 0.000 (0-0-100) |
  | Network, policy only | 0.170 (16-2-82) | 0.005 (0-1-99) |
  | Network + Gumbel search, 32 sims | 0.230 (23-0-77) | 0.020 (2-0-98) |
  | Network + Gumbel search, 128 sims | 0.285 (28-1-71) | 0.100 (10-0-90) |
  | Network + Gumbel search, 512 sims | 0.405 (39-3-58) | 0.070 (6-2-92) |

  - Two hours do not reach Edax level 1. Strength and loss both stop improving after roughly 45–60 minutes (20k–27k games); the second hour buys almost nothing with these settings.
  - More search helps at level 1 (0.23 → 0.41 from 32 to 512 simulations), so the value head carries some signal, but not enough.
  - On 20,000 samples of the final replay buffer the network's value has the right sign 73% of the time (59% with fewer than 20 discs, 86% with 52 or more) and a squared error of 0.62 against outcomes with variance 0.96. The policy is 0.64 nats (KL) away from the search targets, whose own entropy is 0.91.
  - Candidates identified after this first run: the constant learning rate, the small network, the 200k buffer (only the last ~50 iterations), no use of the board's 8 symmetries, and targets from only 32 simulations.
  - The run finished 7.8 games per **training second** (self-play plus optimizer updates). The two slow stretches coincide with closed-lid maintenance wakes on AC power. We aligned all 18 evaluation bursts in the kernel's Edax process log with the 18 JSONL records, using `pmset -g log` to account for time spent asleep. Local times below are JST on November 21.

    | Iterations | Games per training second | Mac power state during training |
    |---|---:|---|
    | 0–200 | 8.2–8.9 per 50 iterations | Lid closed at 04:25, near the end of the interval |
    | 200–350 | 4.8–6.4 | Sleep and maintenance wakes. Silent Running stayed clamped even during the uninterrupted 07:24–07:36 training window. |
    | 350–450 | 11.2–11.3 | `powerd` logged Silent Running unclamped at 07:38:48 |
    | 500–650 | 6.0–6.4 | Silent Running clamped again at 07:54:52. The three training windows contained 11, 10, and 11 sleep entries. |
    | 650–831 | 8.9–11.0 | Lid opened and Silent Running unclamped at 13:04:06 |

    The populated replay buffer stayed at its 200k capacity across both recoveries. Evaluation runs synchronously outside the training timer. The 600–650 window alone took about 70 wall minutes for 8.7 training minutes. Sleep explains the missing wall time, and both changes out of the clamped power state coincide with recovery in awake throughput. The original run did not record GPU clocks, temperature, or swap activity, so it cannot isolate their individual contributions. For comparable throughput, keep the lid open on AC and prevent idle sleep for the duration of the command, e.g. `caffeinate -i uv run python examples/train_othello.py --minutes 120`.
- Ratings for the first 2-hour Othello run, fitted to all 18 evaluations with `uv run python benchmarks/checkpoint_elo.py checkpoints/othello.log.jsonl`. Edax level 1 is fixed at 0 Elo. A Bradley–Terry fit uses the 32-simulation search scores against random and Edax levels 1–3 (64 games per opponent, draws worth half a point), with an 800-Elo Gaussian prior on each free rating to keep undefeated players finite. These are estimates from one seed and repeated openings.

  | Training minutes | 0 | 6.8 | 13.2 | 19.5 | 25.8 | 35.5 | 44.5 | 56.2 | 61.2 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Elo | -1127 | -420 | -396 | -273 | -336 | -280 | -240 | -246 | -189 |

  | Training minutes | 66.1 | 72.1 | 81.6 | 90.5 | 99.2 | 104.3 | 110.1 | 116.1 | 120.0 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Elo | -246 | -210 | -228 | -266 | -189 | -189 | -174 | -210 | -194 |

  The original run overwrote intermediate weights. For a new Othello run, pass `--save-eval-weights` to training, then add `--match-games 64` to the rating command to include adjacent checkpoints playing the same openings as both colors. Redirect stdout to save the ratings as JSONL.
- MLX has no `while_loop` / `scan` inside compiled graphs. Tree descent has a data-dependent depth, so a pure-MLX descent becomes a Python loop that pays dispatch overhead per level. This is the main motivation for a fused Metal kernel.

## Two-hour Othello comparison

On November 22, 2026, two Othello agents trained from scratch on an Apple M5 with 24 GB, macOS 26.6.2 and MLX 0.32.4 at commit `5d22b64`. Both used seed 0, the eight board symmetries, a 4-block 64-channel ResNet, a 200k replay buffer, 256 parallel games and 32 Gumbel simulations with PUCT below the root. The first used a constant learning rate of 0.002. The second started at 0.002 and halved it every 60 training minutes. The [README](README.md#results-so-far) gives the training and match commands. To reproduce the second run, change the checkpoint basename from `sym` to `decay` and add `--lr-half-life-minutes 60` to training.

Each cell below gives the Edax 4.6 **level 1 / level 2** scores, with a draw worth half a point. Each score covers 100 games with opening seed 0, 50 six-ply openings and both colors. The baseline is the November 21 checkpoint.

| Final agent | Baseline, no augmentation | Symmetries, constant rate | Symmetries, decaying rate |
|---|---:|---:|---:|
| Policy only | 0.170 / 0.005 | 0.715 / 0.270 | 0.530 / 0.305 |
| Search, 32 simulations | 0.230 / 0.020 | 0.905 / 0.605 | 0.920 / 0.640 |
| Search, 128 simulations | 0.285 / 0.100 | 0.990 / 0.820 | 0.980 / 0.875 |
| Search, 512 simulations | 0.405 / 0.070 | 1.000 / 0.960 | 1.000 / 0.950 |

| Training run | Self-play + updates | Wall time including evaluations and saves | Self-play games | Training process peak footprint |
|---|---:|---:|---:|---:|
| Baseline | 120.0 min | Interrupted by sleep | 56,076 | Unmeasured |
| Symmetries, constant | 120.0 min | 148.6 min | 78,809 | 1,816,888,208 bytes (1.692 GiB) |
| Symmetries, decaying | 120.1 min | 148.3 min | 77,514 | 1,814,692,800 bytes (1.690 GiB) |

Peaks are macOS `/usr/bin/time -l` peak memory footprints for the timed Python process. The final match processes peaked at 0.122 and 0.123 GiB respectively. Each configuration ran once. The baseline experienced closed-lid slowdowns and generated fewer games, so the comparison cannot isolate the size of the augmentation effect. The [awake rerun below](#awake-baseline-and-a-second-seed) addresses this. Decay helped at some search budgets and hurt at others. We retain the constant rate.

The constant-rate agent scored 0.516 against level 1 at 14.1 training minutes in the 64-game checks. Its final 100-game test at 32 simulations yielded 90 wins, one draw and nine losses. The [strength curve](docs/othello-sym-strength.png) shows all 25 checks and the fitted Elo, ending at +354 relative to level 1. The archived evaluation logs cover both [constant](benchmarks/data/othello/sym-2h.log.jsonl) and [decaying](benchmarks/data/othello/decay-2h.log.jsonl) rates. SHA-256 of the constant-rate final weights: `7f9d0a671fccd67ba6ac7b29b5719a91b1d27cea216449919efcb04138f66bb6`.

### Awake baseline and a second seed

On November 26–27, 2026, two more two-hour runs trained at commit `65d84b5` on the same M5. Both ran on AC power with the lid open, under `caffeinate -is`, with other apps closed. The first repeated the November 21 baseline: seed 0 without augmentation. The second used the eight symmetries with seed 1. Training and match settings were otherwise the same as above, and both passed `--save-eval-weights`.

The run without augmentation was interrupted at 71.4 training minutes (iteration 687). It continued with `--resume` the next night for the remaining 48.6 minutes. Resuming restores the weights, optimizer, replay buffer and counters, but not the games in progress or the random state, so this run is not identical to an uninterrupted one.

Each cell gives the Edax 4.6 **level 1 / level 2** scores with the same 100 games per level as above:

| Final agent | No augmentation, seed 0, Nov 21 (sleep) | No augmentation, seed 0, Nov 27 (awake) | Symmetries, seed 0, Nov 22 | Symmetries, seed 1, Nov 27 |
|---|---:|---:|---:|---:|
| Policy only | 0.170 / 0.005 | 0.195 / 0.010 | 0.715 / 0.270 | 0.640 / 0.360 |
| Search, 32 simulations | 0.230 / 0.020 | 0.290 / 0.065 | 0.905 / 0.605 | 0.910 / 0.765 |
| Search, 128 simulations | 0.285 / 0.100 | 0.435 / 0.070 | 0.990 / 0.820 | 0.990 / 0.880 |
| Search, 512 simulations | 0.405 / 0.070 | 0.520 / 0.115 | 1.000 / 0.960 | 1.000 / 0.950 |

| Training run | Self-play + updates | Wall time including evaluations and saves | Self-play games | Training process peak footprint |
|---|---:|---:|---:|---:|
| No augmentation, seed 0, awake | 120.1 min | 151.6 min (88.7 + 62.9) | 74,273 | 1,820,083,160 bytes (1.695 GiB) before the interruption, 2,130,347,112 bytes (1.984 GiB) after resuming |
| Symmetries, seed 1 | 120.0 min | 149.8 min | 78,312 | 1,816,150,904 bytes (1.691 GiB) |

- **The augmentation effect does not come from sleep.** Awake, the unaugmented run completed 74,273 games instead of 56,076 and scored a little higher than on November 21. It still reached only 0.290 against level 1 at 32 simulations, against 0.905 and 0.910 with symmetries. After 20 training minutes, its 64-game checks at 32 simulations stayed between 0.13 and 0.32 against level 1. The plateau seen on November 21 was therefore not caused by sleep.
- **A second seed gave the same result at level 1.** The seed-1 agent scored 0.910, 0.990 and 1.000 against level 1 at 32, 128 and 512 simulations, within one point of seed 0. At level 2 it scored higher at 32 and 128 simulations (0.765 against 0.605, 0.880 against 0.820). Its policy alone was weaker against level 1 (0.640 against 0.715). With two seeds, level-2 scores varied by up to 0.16 between runs.
- **Memory after resuming.** We did not investigate the 0.29 GiB higher peak after resuming. Loading the saved 200k-entry replay buffer is a likely cause. Each final match process peaked at 0.125 GiB.

The evaluation logs are archived for the [awake run without augmentation](benchmarks/data/othello/nosym-awake-2h.log.jsonl) and the [seed-1 run](benchmarks/data/othello/sym-seed1-2h.log.jsonl).

**Non-root selection at low search budgets.** On the original, unaugmented checkpoint, PUCT below the Gumbel root scored 0.090 at 8 simulations and 0.180 at 16 against Edax level 1. On the same paired openings, `--improved-nonroot` scored 0.090 and 0.190. Each cell comprised 100 games. At 16 simulations this amounted to one extra point for the alternative rule. PUCT remains the default.

## Equal-time Othello comparison

For the network, replay, and search-target comparison, give each configuration 60 minutes of self-play and optimization on the same M5. Use seed 0, board symmetries, constant learning rate 0.002, and 256 parallel games. Evaluate only before and after the timed work. Run one configuration at a time with the lid open on AC.

| Run | Residual blocks × channels | Replay capacity | Self-play simulations |
|---|---:|---:|---:|
| Control | 4 × 64 | 200k | 32 |
| Larger network | 6 × 96 | 200k | 32 |
| Larger replay | 4 × 64 | 500k | 32 |
| More search | 4 × 64 | 200k | 64 |
| More search | 4 × 64 | 200k | 128 |

For the control:

```sh
uv run python examples/train_othello.py --minutes 60 --symmetries --eval-every 100000 --checkpoint checkpoints/control.safetensors
uv run python benchmarks/edax_match.py --checkpoint checkpoints/control.safetensors --games 100 --levels 1 2 --simulations 32 128 512
```

Use a fresh checkpoint path for each run. Change only `--blocks 6 --channels 96`, `--buffer 500000`, or `--simulations 64` / `128` in training. For the larger network, also pass its shape to the match command. The runner's clock excludes evaluation and checkpoint I/O. Record actual elapsed time separately. Each final match uses the same 50 six-ply openings, once per color. Compare the level-1 score at **128 evaluation simulations** across configurations, retaining the control in a tie. Report the remaining budgets and level 2 alongside that comparison, then check the leading configuration on fresh openings before changing defaults.

### Results on the M5

On November 23, 2026, each configuration trained once from scratch at commit `5d22b64` on the same 24 GB M5 with MLX 0.32.4. All five used symmetry augmentation. The elapsed times include the initial and final evaluations and saving the checkpoint. The peak is the macOS footprint of the Python training process.

| Configuration | Training minutes | Elapsed (min:sec) | Self-play games | Peak (GiB) |
|---|---:|---:|---:|---:|
| Control | 60.02 | 62:26 | 38,927 | 1.693 |
| 6 × 96 network | 60.03 | 62:54 | 13,761 | 2.692 |
| 500k replay | 60.06 | 62:26 | 40,322 | 1.906 |
| 64 self-play simulations | 60.06 | 63:14 | 24,572 | 1.702 |
| 128 self-play simulations | 60.10 | 64:43 | 13,569 | 1.728 |

Each cell gives **Edax level 1 / level 2** scores on opening seed 0, with 100 games per level and half a point per draw. The column headers give the evaluation search budget for all five agents.

| Configuration | Policy only | 32 simulations | 128 simulations | 512 simulations |
|---|---:|---:|---:|---:|
| Control | 0.570 / 0.215 | 0.875 / 0.615 | 0.965 / 0.775 | 0.975 / 0.900 |
| 6 × 96 network | 0.490 / 0.115 | 0.850 / 0.540 | 0.940 / 0.700 | 0.990 / 0.865 |
| 500k replay | 0.480 / 0.185 | 0.880 / 0.510 | 0.970 / 0.740 | 0.995 / 0.960 |
| 64 self-play simulations | 0.500 / 0.110 | 0.905 / 0.515 | 0.925 / 0.825 | 0.985 / 0.930 |
| 128 self-play simulations | 0.335 / 0.025 | 0.765 / 0.470 | 0.895 / 0.660 | 0.970 / 0.850 |

At 128 evaluation simulations the 500k buffer led the control by half a point over 100 games against level 1 (97–0–3 versus 96–1–3, wins–draws–losses). On a fresh set of 50 paired openings (`--seed 1 --levels 1 --simulations 128 --games 100 --search-only`), the control scored **0.940** (94–0–6) and the larger buffer **0.905** (89–3–8). The opening seed changed between tests. Both used the same saved weights for each model.

We retain the Othello defaults of **4 blocks × 64 channels, 200k replay entries and 32 self-play simulations**. The larger buffer's narrow lead reversed on fresh openings and it used more memory. The larger network and deeper self-play searches also completed fewer games in the hour and scored lower on the primary comparison. This decision covers these three parameters at the one-hour budget with a single training seed.

## One night of Othello training

On November 30, 2026, one Othello agent trained for 480 training minutes on the same 24 GB M5 with MLX 0.32.4, at commit `0c4df0a` ([#37](https://github.com/natsu0529/mac-alpha-zero/issues/37)). The training code is unchanged since the two-hour runs at `5d22b64`, and so are the settings: seed 0, the eight board symmetries, a 4-block 64-channel ResNet, a 200k replay buffer, 256 parallel games, 32 Gumbel simulations with PUCT below the root and a constant learning rate of 0.002. Only the length and the evaluation changed: it evaluated every 200 iterations against Edax levels 1–5 instead of every 50 against levels 1–3. The Mac ran on AC power with the lid open under `caffeinate -is`.

```sh
uv run python examples/train_othello.py --minutes 480 --symmetries --seed 0 --save-eval-weights --edax-levels 1 2 3 4 5 --eval-every 200 --checkpoint checkpoints/night-8h.safetensors
uv run python benchmarks/edax_match.py --checkpoint checkpoints/night-8h.safetensors --games 100 --seed 0 --opening-plies 6 --levels 1 2 3 4 5 --simulations 32 128 512
```

| Training run | Self-play + updates | Wall time including evaluations and saves | Self-play games | Training process peak footprint |
|---|---:|---:|---:|---:|
| Symmetries, 2 hours (Nov 22) | 120.0 min | 148.6 min | 78,809 | 1,816,888,208 bytes (1.692 GiB) |
| Symmetries, 8 hours (Nov 30) | 480.0 min | 529.0 min | 313,084 | 1,833,665,616 bytes (1.708 GiB) |

Each cell gives the Edax 4.6 score over 100 games with opening seed 0 (50 six-ply openings, both colors), then wins-draws-losses. The two-hour agent is the v0.1.0 release, rerun here at levels 3–5 with the same openings; its level 1–2 scores are from November 22.

| Agent | Level 1 | Level 2 | Level 3 | Level 4 | Level 5 |
|---|---:|---:|---:|---:|---:|
| 2 h, policy only | 0.715 | 0.270 | 0.120 (12-0-88) | 0.025 (2-1-97) | 0.020 (2-0-98) |
| 8 h, policy only | 0.760 (75-2-23) | 0.365 (35-3-62) | 0.190 (18-2-80) | 0.125 (12-1-87) | 0.035 (3-1-96) |
| 2 h, search, 32 sims | 0.905 | 0.605 | 0.455 (43-5-52) | 0.175 (16-3-81) | 0.105 (9-3-88) |
| 8 h, search, 32 sims | 0.985 (98-1-1) | 0.780 (75-6-19) | 0.570 (55-4-41) | 0.300 (27-6-67) | 0.140 (13-2-85) |
| 2 h, search, 128 sims | 0.990 | 0.820 | 0.600 (57-6-37) | 0.500 (48-4-48) | 0.275 (25-5-70) |
| 8 h, search, 128 sims | 1.000 (100-0-0) | 0.920 (91-2-7) | 0.680 (65-6-29) | 0.485 (42-13-45) | 0.380 (37-2-61) |
| 2 h, search, 512 sims | 1.000 | 0.960 | 0.870 (87-0-13) | 0.625 (59-7-34) | 0.480 (44-8-48) |
| 8 h, search, 512 sims | 0.990 (99-0-1) | 0.985 (98-1-1) | 0.880 (87-2-11) | 0.735 (72-3-25) | 0.555 (55-1-44) |

On 50 fresh paired openings (`--seed 1 --search-only --levels 3 4 5`), the 8-hour agent scored:

| Search | Level 3 | Level 4 | Level 5 |
|---|---:|---:|---:|
| 32 sims | 0.525 (51-3-46) | 0.240 (21-6-73) | 0.195 (18-3-79) |
| 128 sims | 0.770 (76-2-22) | 0.570 (53-8-39) | 0.375 (35-5-60) |
| 512 sims | 0.900 (89-2-9) | 0.735 (72-3-25) | 0.590 (57-4-39) |

- **What one night buys.** At 512 simulations per move the 8-hour agent beats level 4 (0.735 on both opening sets) and scores just above even against level 5 (114.5 of 200 points over both sets, 0.573). At 32 simulations it beats level 3 on both sets (0.570 and 0.525). Against the two-hour agent on the same openings it scored higher in 18 of the 20 cells, by up to 0.175 (level 2 at 32 simulations: 0.605 → 0.780). The gains were largest at 32 simulations. At 128 simulations against level 4 the two agents were level (0.500 and 0.485), and at 512 against level 1 both were near 1.0.
- **Most of the gain comes early.** The fitted Elo (Edax level 1 fixed at 0, same method as above) reached +326 after 1.1 training hours and +383 after 3.2. From 4.9 hours on it stayed between +377 and +428 and ended at +404. The last three hours added nothing measurable with these settings. The loss kept falling (1.98 at 200 iterations, 1.42 at the end), so the plateau is in strength, not in fitting. These ratings use levels 1–5 and are not directly comparable to the two-hour ratings, which use levels 1–3.
- **Throughput.** Self-play ran at 16.4 games per second over the run. Two 200-iteration windows (1,000–1,200 and 3,200–3,400) took 27.9 and 27.0 training minutes instead of the usual 19.6–20.0. We did not record what else ran on the Mac at those times.
- **Strength against compute.** Edax at these levels searches only a few plies per move, while 512 Gumbel simulations per move are far more network work. The comparison is about playing strength reached by a single Mac, not search efficiency.

The [strength curve](docs/othello-sym-8h-strength.png) shows all 25 checks and the fitted Elo. The [evaluation log](benchmarks/data/othello/sym-8h.log.jsonl) is archived. SHA-256 of the final weights: `490a771beb54fc5f3e7aa832ce61a78863721e3b6baa00ef6434a680a37ef993`. They are the [v0.1.2](https://github.com/natsu0529/mac-alpha-zero/releases/tag/v0.1.2) release asset and the default for `mac-alpha-zero play othello`.

**Next.** More hours at the current settings are not worth another night. The next comparison should change what limits the plateau: a larger network or a decaying learning rate over the long budget, at equal training time.

## Milestones

Each milestone ends with a go/no-go check and something written up. Weeks are targets, not promises.

### M0 — Search core + Connect4 (weeks 1–2)

- Batched MCTS in MLX: PUCT selection and Gumbel root selection (sequential halving), expansion, backup.
- Connect4 environment, batched on the GPU.
- Correctness: compare search results against a Connect4 solver on a fixed position set.
- Profile, then write a fused Metal kernel for tree descent + backup (one thread per tree).
- Benchmark: simulations/sec vs mctx on CPU and vs our own pure-MLX Python-loop version.

Status (2026-11-19): search core, Connect4, PUCT, Gumbel root selection (PUCT below the root), fused descent/backup kernels, and the benchmark are done. The network, self-play, replay buffer, training step, and arena planned for M1 are also in place and train Connect4 end to end. The solver check is done (`benchmarks/solver_agreement.py`). The optional `--improved-nonroot` rule selects the legal move with the largest difference between its improved-policy probability and its current visit count divided by one plus total child visits. The default uses PUCT. Use the same switch with `benchmarks/edax_match.py` to evaluate it.

**Go/no-go:** the fused kernel gives a clear, reproducible speedup over both baselines. If it doesn't, rethink the architecture before building training on top.

**Result so far:** mixed. Clear win over pure MLX (2–4×) and over mctx on the CPU from batch 1,024 up, but far behind mctx at small batches. With a network (the case that matters for training) we were 3–5× faster than mctx on the CPU from batch 64 up, so the decision is **go**. Re-measured on 2026-11-27 on an idle Mac, the lead was 2.3–3.2× over mctx on the CPU and 3.6–4.4× over mctx on the Mac GPU through jax-metal. Tree search without a network at small batches remains much slower than mctx.

### M1 — Othello from scratch (weeks 3–6) → v0.1 release

- Bitboard Othello environment on the GPU, validated with perft and known positions.
- Configurable ResNet (board shape + action count), self-play loop, replay buffer, training loop, checkpointing.
- Arena evaluation and Elo tracking during training.
- Evaluation against Edax at fixed levels.
- Publish the curve: strength vs M5 GPU-hours.

Status (2026-11-22): the bitboard environment is done and matches the reference rules and perft to depth 9 on both CPU and GPU. The ResNet, self-play, replay buffer, training loop (`runner.py`) and checkpoint saving work for Othello. Matches against Edax at fixed levels work (`benchmarks/edax_match.py`). Runs resume from their saved state and log their scores against Edax as they train. Ratings are available from the evaluation log and optional checkpoint matches. The [two-hour comparison](#two-hour-othello-comparison) meets the playing-strength criterion for v0.1.

**Go/no-go:** an agent trained from zero on one Mac beats Edax at some non-trivial level, with the training run reproducible from a single command.

**GitHub release.** [v0.1.0](https://github.com/natsu0529/mac-alpha-zero/releases/tag/v0.1.0) distributes the code and the constant-rate Othello weights from the two-hour run, used in the README's first recorded game. [v0.1.2](https://github.com/natsu0529/mac-alpha-zero/releases/tag/v0.1.2) replaces them with the [8-hour weights](#one-night-of-othello-training) as the default for `play othello` and the README's recorded win against Edax level 5; v0.1.0 keeps the two-hour weights. [Download, play and reproduce the 100-game Edax matches](README.md#play-the-pretrained-othello-agent). The release itself was tracked in [#12](https://github.com/natsu0529/mac-alpha-zero/issues/12). Launch write-ups and posts are tracked in [#30](https://github.com/natsu0529/mac-alpha-zero/issues/30).

**Before the launch.** The launch waits for four pieces, in order: playing the released agent with one command, `uvx mac-alpha-zero play othello` ([#36](https://github.com/natsu0529/mac-alpha-zero/issues/36), v0.1.1); one night of Othello training measured against Edax levels 1–5 ([#37](https://github.com/natsu0529/mac-alpha-zero/issues/37)); a tutorial for adding your own game ([#38](https://github.com/natsu0529/mac-alpha-zero/issues/38)); and a README whose first screen shows how to try it and the headline result ([#39](https://github.com/natsu0529/mac-alpha-zero/issues/39)). Chess ([#40](https://github.com/natsu0529/mac-alpha-zero/issues/40)) is the second launch.

**Custom-game tutorial.** [docs/custom-game.md](docs/custom-game.md) adds tic-tac-toe in one file, [`examples/tictactoe.py`](examples/tictactoe.py) (77 lines of rules, 240 in all), and checks it against the exact solution. On December 1, 2026, a 3-minute run with `--symmetries` on the M5 (250,286 self-play games, 215 MiB peak footprint) drew every evaluation game against a perfect player without search from 0.1 training minutes on. After training, the raw policy picked a perfect move in 92.7% of the 4,520 reachable positions with a move to make, and 16-simulation search in 97.5%. Most misses were wins left unclaimed after an opponent's blunder. [Log](benchmarks/data/tictactoe/3m.log.jsonl).

### M2 — Chess (v0.2)

- Move generation validated by perft. Decide between a CPU implementation (Rust/C++, zero-copy into MLX) and a GPU one based on profiling.
- Supervised pretraining on public data: [ChessBench](https://github.com/google-deepmind/searchless_chess) (Stockfish 16 labels, CC BY 4.0) or the Lichess database (CC0). Lc0 training data is excluded (ODbL).
- Self-play fine-tuning with Gumbel search at low simulation counts, plus KataGo-style efficiency tricks (playout cap randomization, auxiliary targets).
- Evaluation against small Lc0 networks and Stockfish at limited strength.
- Report separately how much strength comes from pretraining and how much from self-play.

**Headline metric:** Elo gained per M5 GPU-hour, not absolute Elo.

Status (2026-11-27): the single-game reference rules are in `reference/chess.py`. They cover castling, en passant and underpromotion, and end the game by checkmate, stalemate, threefold repetition, the 50-move rule and insufficient material, applying claimable draws automatically. Actions use AlphaZero's 8×8×73 = 4,672 move types, seen from the player to move. Move generation matches the published perft counts for the starting position and positions 2–6 of the Chessprogramming wiki; the tests run depths up to 3 or 4 in a few seconds, and a one-off check matched Kiwipete to depth 4 (4,085,603).

Status (2026-12-02): the batched environment `games.Chess` runs on the GPU, as decided in [Chess rules on the GPU](#chess-rules-on-the-gpu). Its legal-move masks, terminal values and moves match the reference after every ply of random games from the starting position, the six perft positions and four endgames that reach the 50-move rule, threefold repetition and insufficient material, and they match the published perft counts to depth 3. Next: the tree's per-action arrays, which now take most of the search time (below), then supervised pretraining data.

Status (2026-12-03): the tree's per-action arrays are now updated in place ([Tree writes in place](#tree-writes-in-place)), so chess search with the uniform evaluator is 3–8× faster from batch 64 up and the network is the limit again. Search on chess matches `reference.run_mcts` bit for bit in float64, and the Metal kernels match pure MLX after a sqrt rounding fix. Next: supervised pretraining data, and inference speed for chess-sized networks.

Status (2026-12-06): pretraining data will come from the [Lichess database](https://database.lichess.org/), whose exports are released under CC0. The [Lc0 training data](https://lczero.org/blog/2021/06/the-importance-of-open-data) is under the Open Database License, whose share-alike and notice terms would follow derived data, so it is not used. `chess_data.py` replays PGN games with the reference rules (SAN moves via `reference.chess.san_to_action`) and keeps every position before a move with the move played and the result for the player to move. Games with an illegal or unreadable move are dropped, and a game that goes on past an unclaimed threefold repetition stops there, where the reference rules end it. `examples/prepare_chess_data.py` filters by rating and time control (default: both players 2000+, base + 40 × increment ≥ 180 s) and converts in parallel processes. `examples/pretrain_chess.py` trains on the result and reports held-out move-prediction accuracy and value error. Both ran only on a small synthetic PGN so far, where a 64×6 network trained at about 5,500 positions per second. Next: download a monthly file, convert it, pretrain, and record the numbers.

Status (2026-12-07): pretraining moves to DeepMind's [ChessBench](https://github.com/google-deepmind/searchless_chess) (Ruoss et al., NeurIPS 2024), released under CC BY 4.0: Lichess positions labelled by Stockfish 16 at 50 ms per move, a stronger teacher than the moves humans played, which is why it replaces the Lichess plan above. Weights trained on it must credit it wherever they are published. Its full-move action values (1.1 TB) cannot be used in part: the training shards are globally shuffled, so one shard holds one move of about 16.5 million different positions, and a position's moves are spread over all 2,148 shards. Instead `examples/prepare_chessbench.py` fetches, with HTTP range requests, the first 40 million records of `behavioral_cloning` (Stockfish's move) and of `state_value` (win probability), each a random sample of 530 million positions, about 5 GB in all. `chessbench.py` reads the bag files and decodes their Apache Beam records without a Beam dependency; on the three test files its states match `reference.from_fen` and its moves match `uci_to_action` for every position, at about 2.5 µs per record. Positions the reference rules count as drawn (insufficient material, 50-move rule) are dropped (6 of 62,561 test positions). Two differences from self-play states remain: repetition counts are unknown (set to 0), and FENs from python-chess list an en passant square only when a capture is legal, while the reference rules set it after every double step. `pretrain_chess.py` now takes several files, each filling an equal share of every batch and training the head it has targets for, so the move and value files train one network. Converting the 80 million records took about 4 minutes and gave 2.9 GB per file. A 3-minute run of `scripts/pretrain_chessbench.sh` on them trained a 64×6 network at about 3,450 positions per second (peak memory 4.4 GB) and reached 13% move accuracy and a value MSE of 0.10 on 16,384 test positions of each kind, so 8 hours covers each file about 1.2 times. Next: an overnight run (`scripts/pretrain_chessbench.sh`) and its held-out numbers.

Status (2026-12-07, overnight run): `scripts/pretrain_chessbench.sh 480` trained the 64×6 network for 8 hours on the 40 + 40 million positions above: 229,939 steps of 512, 117.7 million positions (4,090 per second, each file seen about 1.5 times). On 16,384 test positions of each kind (`checkpoints/chess-chessbench.log.jsonl`):

| Minutes | Move accuracy | Policy loss | Value MSE |
|---:|---:|---:|---:|
| 0 | 7.1% | 8.45 | 0.300 |
| 15 | 28.7% | 2.75 | 0.081 |
| 60 | 35.5% | 2.30 | 0.061 |
| 120 | 38.3% | 2.10 | 0.049 |
| 240 | 41.3% | 1.94 | 0.041 |
| 360 | 43.2% | 1.86 | 0.038 |
| 480 | 44.0% | 1.83 | 0.037 |

Move accuracy is the share of positions where the network's most likely legal move is Stockfish's move. It levelled off at about 44% in the last 80 minutes, while the learning rate went to zero; the value error kept falling slowly. 

#### How well the ChessBench weights play

On December 7, 2026, we measured `checkpoints/chess-chessbench.safetensors` (64 channels × 6 blocks, after the 480-minute run) in two ways on the M5.

Move quality (`benchmarks/chessbench_moves.py`): 4,096 random positions from ChessBench's `action_value` test file, which gives Stockfish 16's win probability after every legal move. Accuracy is the share of positions where the agent's move has the highest win probability, regret the mean win probability lost against the best move, and blunders the share of moves that lose at least 0.2.

| Agent | Accuracy | Regret | Blunders | Seconds |
|---|---:|---:|---:|---:|
| Policy only (most likely legal move) | 45.0% | 0.0369 | 4.3% | — |
| Gumbel search, 32 simulations | 50.3% | 0.0215 | 1.6% | 5.9 |
| Gumbel search, 128 simulations | 52.1% | 0.0178 | 1.0% | 26.6 |

Games against Stockfish 19 (`benchmarks/stockfish_match.py`, Homebrew build): `UCI_LimitStrength` at three `UCI_Elo` levels, 100 ms per move, one thread and 16 MB hash per process. Each cell is 100 games: 50 openings of 4 random plies, each played once with each colour. Stockfish gets the start position and every move since, so it knows the game's history. Score counts a draw as half a win; performance is `level + 400 log10(score / (1 - score))`.

| Agent | vs 1320 | vs 1600 | vs 2000 |
|---|---|---|---|
| Policy only | 0.360 (13-46-41), 1220 | 0.090 (2-14-84), 1198 | 0.045 (1-7-92), 1469 |
| Gumbel, 32 simulations | 0.685 (47-43-10), 1455 | 0.310 (10-42-48), 1461 | 0.150 (2-26-72), 1699 |
| Gumbel, 128 simulations | 0.770 (58-38-4), 1530 | 0.550 (29-52-19), 1635 | 0.330 (9-48-43), 1877 |

Search adds a lot: 128 simulations take the score against 1600 from 0.09 to 0.55. The performance ratings disagree across levels by up to about 350 points, so read them as a range, not a rating: Stockfish's `UCI_Elo` is calibrated at longer time controls, and 100 games give a standard error of about ±0.04 in score. A fair summary is that Gumbel with 128 simulations plays roughly even with Stockfish limited to 1600.

Many games are drawn although the network is ahead. Against 1320, Gumbel with 32 simulations drew 49 of 100 games by threefold repetition (46 wins by mate) in a check run made before Stockfish was given the move history; the draws come from the network repeating moves, not from Stockfish. The pretraining positions all have zero repetitions, so the network has never seen a repeated position and cannot tell that shuffling back and forth throws the win away. Self-play, which reaches repetitions, should fix this.

#### Self-play from the ChessBench weights

On December 9, 2026, chess self-play started from these weights. `examples/train_chess.py` calls the shared training loop with `--init-weights checkpoints/chess-chessbench.safetensors`. It uses 256 parallel games, 32 Gumbel simulations, a 100k-sample buffer and a constant learning rate of 5e-4. Each sample takes about 24 KB, most of it the 4,672-move policy target, so the buffer holds 2.4 GB. Every evaluation plays Stockfish 1600 (100 ms per move) and the starting weights with 32-simulation search, from paired random openings.

- **How self-play games end.** Played without training, 497 games from the starting weights averaged 156 plies (median 147). 195 ended in mate, 103 by threefold repetition, 96 by the 50-move rule and 103 by stalemate or insufficient material.
- **Waiting for a full buffer.** In a 3-minute trial, training began as soon as one batch of samples existed. Those first samples come from the shortest games. With search, the score fell from 0.38 to 0.00 against Stockfish and from 0.50 to 0.25 against the starting weights, on only 8 games each. Training now waits for 50,000 samples (`--min-buffer`).
- **A 30-minute trial.** With the 50,000-sample wait, 32 games per evaluation and 3,224 self-play games (2.6 games per second of self-play), the scores stayed level, within their noise of about ±0.08:

| Minutes | Policy vs SF 1600 | Search vs SF 1600 | Policy vs start + search | Search vs start + search |
|---:|---:|---:|---:|---:|
| 0 | 0.05 | 0.36 | 0.17 | 0.50 |
| 8.7 | 0.08 | 0.47 | 0.22 | 0.47 |
| 19.4 | 0.05 | 0.25 | 0.16 | 0.39 |
| 29.5 | 0.11 | 0.31 | 0.17 | 0.48 |

**The 8-hour run lost strength.** `examples/train_chess.py --minutes 480`, with 64 games per evaluation, played 50,169 self-play games in 421 training minutes. With search, its score fell from 0.32 to about 0.15 against Stockfish 1600, and from 0.50 to 0.29–0.40 against the starting weights. The run stopped at about 470 minutes, when a Stockfish process exited during an evaluation. It left no crash report and no message, so the cause is unknown. `Engine` now restarts a dead process once for that search and prints the position to stderr.

| Minutes | Policy vs SF 1600 | Search vs SF 1600 | Policy vs start + search | Search vs start + search |
|---:|---:|---:|---:|---:|
| 0 | 0.04 | 0.32 | 0.17 | 0.50 |
| 46 | 0.09 | 0.38 | 0.18 | 0.45 |
| 140 | 0.07 | 0.22 | 0.17 | 0.38 |
| 234 | 0.10 | 0.30 | 0.20 | 0.41 |
| 374 | 0.10 | 0.15 | 0.14 | 0.29 |
| 421 | 0.05 | 0.16 | 0.18 | 0.40 |

On 16,384 held-out ChessBench positions of each kind, the network drifted away from Stockfish:

- Move accuracy fell from 43.1% to 33.0%, and policy loss rose from 1.85 to 3.02.
- Value MSE rose from 0.038 to 0.097. The value's correlation with Stockfish's win probability fell from 0.94 to 0.82.

The self-play targets explain the drift:

- **Policy targets.** The 32-simulation improved policies are sharp: their largest probability averages 0.68. The trained network fitted them, cutting its cross-entropy to them from 2.25 to 1.24.
- **Value targets.** Game outcomes from this level of play are noisy, so the value head lost its link to Stockfish's evaluation.
- **The loop.** Worse values make worse search, and worse search makes worse policy targets.

**Anchoring to ChessBench.** `--anchor-fraction` takes a share of every training batch from supervised data instead of the replay buffer. `examples/train_chess.py` draws it in equal parts from the first 5 million ChessBench move records and the first 5 million value records. Move records train only the policy head, and value records only the value head, through per-sample loss weights in `train.loss_fn`.

We compared two 45-minute runs from the same weights, one with half of each batch from ChessBench and one without. After training, each network played 128 games against the starting weights, both sides searching with 32 simulations, from 64 random 4-ply openings played with both colours:

| Anchor | Self-play games | Move accuracy | Policy loss | Value MSE | Score vs start weights |
|---|---:|---:|---:|---:|---:|
| none (starting weights) | — | 43.1% | 1.85 | 0.038 | 0.500 |
| no anchor | 4,432 | 37.2% | 2.49 | 0.076 | 0.441 (27-59-42) |
| half of each batch | 5,121 | 41.5% | 1.96 | 0.052 | **0.605** (54-47-27) |

With the anchor, the network moves only slightly away from Stockfish's labels and beats its starting weights. 0.605 is about +74 Elo, and 128 games put the standard error near ±0.04. Without the anchor, both the test metrics and the score get worse within 45 minutes.

A 128-game match played in the same process right after the held-out evaluation failed with `[metal::malloc] Resource limit (499000) exceeded`. Clearing the cache did not help. The same match on its own, and the training loop's evaluations, ran fine. This was not investigated further.

**The anchored 8-hour run held its gain.** `examples/train_chess.py --anchor-fraction 0.5 --minutes 480` (`checkpoints/chess-anchor.safetensors`, weights kept at each evaluation) ran from December 9, 2026. It played 56,716 self-play games, 2.93 games per second of self-play. No Stockfish process exited. Each evaluation is 64 games, so each score has a standard error of about ±0.06:

| Minutes | Policy vs SF 1600 | Search vs SF 1600 | Policy vs start + search | Search vs start + search |
|---:|---:|---:|---:|---:|
| 0 | 0.12 | 0.32 | 0.17 | 0.50 |
| 50 | 0.11 | 0.38 | 0.30 | 0.62 |
| 101 | 0.12 | 0.49 | 0.18 | 0.68 |
| 148 | 0.14 | 0.37 | 0.22 | 0.62 |
| 201 | 0.09 | 0.42 | 0.20 | 0.57 |
| 247 | 0.10 | 0.43 | 0.19 | 0.53 |
| 293 | 0.09 | 0.34 | 0.19 | 0.61 |
| 338 | 0.12 | 0.51 | 0.20 | 0.54 |
| 383 | 0.10 | 0.49 | 0.26 | 0.55 |
| 427 | 0.12 | 0.43 | 0.13 | 0.63 |
| 468 | 0.10 | 0.48 | 0.19 | 0.62 |
| 480 | 0.07 | 0.51 | 0.22 | 0.52 |

Over the eight evaluations from minute 200 on, search scored 0.45 on average against Stockfish 1600 (0.32 at the start) and 0.57 against the starting weights. Most of the gain came in the first 100 minutes; after that the scores stayed level within their noise. The anchor removed the decline of the plain run, but more self-play time did not keep adding strength.

#### Chess rules on the GPU

On December 2, 2026, we timed the reference rules and two vectorized implementations on the M5 (24 GB, macOS 26.6.2, MLX 0.32.4, on AC power). Each game first played 20 random plies, then every game played its first legal action for 20 timed plies, best of 3 (`benchmarks/chess_rules_speed.py`). Positions per second, each with a legal-move mask, a terminal check and a move:

| Batch | Reference (Python, one core) | pgx 2.6.0 (JAX 0.12.1, CPU) | `games.Chess` (Metal, one thread per game) |
|---:|---:|---:|---:|
| 1 | 3,745 | 6,567 | 1,584 |
| 64 | 3,680 | 26,999 | 118,299 |
| 256 | — | 32,907 | 546,544 |
| 1,024 | — | 24,049 | 1,543,467 |
| 4,096 | — | 25,211 | 2,574,889 |

- **Decision: GPU.** One Metal thread per game runs the reference's algorithm (pseudo-legal moves, then a check that the own king is not attacked) on bitboards held in registers. It is 17× faster than pgx at batch 256 and 64× at 1,024. A native CPU generator would add a compiled extension to a package that has none, and the search would wait for it on every simulation step. The tests run in CI, whose runner exposes Metal.
- **Bitboards mattered.** A first kernel on the 64-square board, copying it for every move it checked, computed 70,110 legal-move masks per second at batch 256 and 284,855 at 1,024 (masks alone, on the same positions each repeat). Keeping the pieces in 64-bit registers made it 5× and 8× faster on the same measurement.
- **Batch 1 is slower than Python.** Each kernel call costs about 0.5 ms of dispatch and synchronization, so the reference is faster for single positions.

Within a search the rules are a small share. PUCT search (`mcts.search`) from the starting position with Metal kernels, 32 simulations, best of 3 (`benchmarks/search_speed.py --game chess`), in simulations per second:

| Batch | Uniform evaluator | Random 64×4 ResNet | Random 128×10 ResNet |
|---:|---:|---:|---:|
| 1 | 1,375 | 550 | — |
| 64 | 26,263 | 17,236 | 3,911 |
| 256 | 35,106 | 20,778 | 4,169 |
| 1,024 | 36,698 | 18,507 | 3,476 |

- With the uniform evaluator at batch 256 and a synchronization after each part, a simulation took 8.8 ms (7.3 ms without). Legal masks, terminal checks and gathering the leaf states took 0.8 ms of it, the descent kernel 0.9 ms, and the backup 0.2 ms. Adding the node (which includes the move) took 2.7 ms and storing priors and legal masks 4.3 ms. Both write into `(batch, nodes, 4,672)` arrays. We suspect MLX copies the whole array on each of these updates but have not confirmed it. For Connect4's 7 actions this cost was invisible.
- On its own, a 128×10 network evaluated 3,700–4,600 positions per second at these batches, so it caps search near 4,000 simulations per second. A 64×4 network evaluated 28,000–42,000.
- So the next speedups for chess come from the tree's per-action storage and from the network, not from the rules.

#### Tree writes in place

On December 3, 2026, we confirmed the copies (same machine and settings). In MLX, `x[i] = v` built a new array: writing one `(256, 4,672)` slice into a `(256, 33, 4,672)` float32 array took 2.2 ms, while `x = x.at[i].add(v)` took 0.3 ms because MLX reuses the buffer when nothing else holds it. `mcts.py` now:

- writes `prior`, `legal` and `children` with `.at[...].add`. Every slot it writes still holds its initial value (0, or -1 for children), so adding is the same as assigning;
- evaluates the descent kernel's output before those writes, since the pending kernel otherwise still holds the old arrays and blocks the in-place update. The end-of-simulation `mx.eval` became `mx.async_eval`, so there is still one wait per simulation;
- fuses the prior normalization's elementwise passes over `(batch, 4,672)` with `mx.compile`.

Chess search, same setup as the table above, in simulations per second:

| Batch | Uniform evaluator (before → after) | Random 64×4 ResNet | Random 128×10 ResNet |
|---:|---:|---:|---:|
| 1 | 1,375 → 1,493 | 550 → 888 | — |
| 64 | 26,368 → 73,695 | 17,236 → 29,128 | 3,911 → 4,679 |
| 256 | 35,625 → 187,053 | 20,778 → 42,264 | 4,169 → 5,077 |
| 1,024 | 37,404 → 298,071 | 18,507 → 40,966 | 3,476 → 4,528 |

Connect4 search, measured before and after back to back (64 simulations, best of 5; with the network best of 3):

| Batch | Pure MLX | MLX + Metal kernels | Kernels, random 64×4 ResNet |
|---:|---:|---:|---:|
| 1 | — | 2,459 → 3,144 | — |
| 64 | 46,281 → 47,697 | 185,192 → 201,218 | 52,879 → 53,673 |
| 1,024 | 685,189 → 795,067 | 2,320,081 → 2,642,714 | 82,205 → 83,003 |
| 4,096 | 1,969,831 → 2,541,521 | 4,320,464 → 6,112,696 | — |
| 16,384 | — | 5,093,698 → 7,421,605 | — |

- With the 64×4 network at batch 1,024, a chess simulation takes 25 ms, of which the tree and rules take about 3.4 ms. The network's trunk dominates; its 4,672-way policy layer is small next to the convolutions.
- A new chess test caught the descent kernel disagreeing with pure MLX on near-ties: Metal's default `sqrt` is not correctly rounded. With `metal::precise::sqrt` the two paths agree on 131 random positions at 100 and 200 simulations; with the fast one, 4–6 of them differed.

### M3 — 9×9 Go (v0.3)

- Batched Go rules: captures, ko / superko, scoring. [Pgx](https://github.com/sotetsuk/pgx) is the reference for vectorizing these rules.
- Evaluation against GNU Go and KataGo.

Do not start a new game until the previous one trains end to end.

## Validation and baselines per game

| Game | Rules validated by | Strength measured against |
|---|---|---|
| Connect4 (test env) | Solver | Perfect play |
| Othello | Perft, known positions | Edax levels |
| Chess | Perft | Small Lc0 networks, Stockfish (limited) |
| 9×9 Go | Position tests for captures and ko | GNU Go, KataGo |

## Numbers we intend to publish

- Simulations/sec (search only, and search + network) by batch size.
- Self-play games/hour.
- Elo vs M5 GPU-hours for each game.
- Peak memory during self-play and training.

## Risks

| Risk | Mitigation |
|---|---|
| Fused Metal kernel doesn't beat baselines | M0 go/no-go before any training work |
| Network inference, not search, dominates time | Profile early; tune batch size and network size before writing more kernels |
| Chess move generation is too branchy for the GPU | Measured: one Metal thread per game on bitboards is fast enough ([Chess rules on the GPU](#chess-rules-on-the-gpu)) |
| 24 GB limits batch × tree size | Measure peak memory in M0; offload heavy pretraining to Colab if needed |
| Scope creep across three games | Strictly sequential milestones |
