# Add your own game

This tutorial adds tic-tac-toe to mac-alpha-zero and trains an agent for it in about three minutes on an Apple Silicon Mac. Everything lives in one file, [`examples/tictactoe.py`](../examples/tictactoe.py), with its tests in [`tests/test_tictactoe_example.py`](../tests/test_tictactoe_example.py). Read them side by side with this page.

You need a clone of the repository and [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/natsu0529/mac-alpha-zero.git
cd mac-alpha-zero
uv run python examples/tictactoe.py --minutes 3 --symmetries
```

## Why tic-tac-toe

Tic-tac-toe can be solved exactly. It has 5,478 positions reachable from the start, and the file computes the perfect moves in every one of them in a fraction of a second. So the question "did it learn?" has an exact answer, which most games don't offer. A 9×9 five-in-a-row board would be more fun to watch, but there is no cheap ground truth to check it against. Once the steps below work for tic-tac-toe, the same steps carry over to a larger board.

## What the library needs from a game

Search, self-play, the replay buffer and training never look inside a game. They only call five things, defined by `BatchedGame` in [`src/mac_alpha_zero/games/base.py`](../src/mac_alpha_zero/games/base.py):

| Member | Returns |
|---|---|
| `num_actions`, `observation_shape` | the size of the action space, and `(height, width, planes)` of one network input |
| `init(batch_size)` | `batch_size` games at the start, as a *state*: a dict of MLX arrays with a leading batch dimension |
| `observe(state)` | the network input, `(B, height, width, planes)` float32, seen from the player to move |
| `legal_mask(state)` | `(B, num_actions)` bool, all false for finished games |
| `step(state, actions)` | the state after each game plays its action |
| `terminal(state)` | `(done, value)`, both `(B,)`. The value is +1 / 0 / −1 for the player to move, and 0 while the game goes on |

Two conventions matter everywhere:

- **Values are for the player to move.** After a winning move it is the loser's turn, so a won game has value −1.
- **`step` must not raise.** Search and self-play step every game in the batch at once, including games that are already over and, below the root, actions that are illegal there. They throw those results away, so `step` just has to return something.

## Step 1: write the rules for one game

Start with plain NumPy rules for one game at a time: `TicTacToe` in the example. They follow the `Game` protocol in [`src/mac_alpha_zero/reference/game.py`](../src/mac_alpha_zero/reference/game.py), with `initial_state`, `legal_mask`, `step` and `terminal_value`. This version can be slow; it only has to be obviously right, because it is the oracle the fast version is tested against.

```python
def step(self, state, action):
    if not self.legal_mask(state)[action]:
        raise ValueError(f"illegal action {action}")
    board = state.board.copy()
    board[action] = state.player
    won = any((board[line] == state.player).all() for line in LINES)
    return TicTacToeState(board, -state.player, state.player if won else 0)
```

The state records who just won (`winner`), so the terminal check is one comparison. Here, unlike in the batched version, raising on an illegal move is good: it catches bugs in tests.

## Step 2: write the same rules for a batch

`BatchedTicTacToe` holds the same three fields as the single-game state, with a batch dimension: `board (B, 9)`, `player (B,)` and `winner (B,)`, all int8. Each method works on all games at once with array operations and no Python loop over games:

```python
def step(self, state, actions):
    board, player = state["board"], state["player"]
    placed = (mx.arange(9)[None, :] == actions[:, None]) & (board == 0)
    board = mx.where(placed, player[:, None], board)
    lines = mx.take(board == player[:, None], mx.array(LINES), axis=1)  # (B, 8, 3)
    won = mx.any(mx.all(lines, axis=2), axis=1)
    return {
        "board": board,
        "player": -player,
        "winner": mx.where(won, player, mx.zeros_like(player)),
    }
```

Instead of checking whether a move is legal, `step` places a mark only where the square is empty (`& (board == 0)`). An illegal action then leaves the board as it was, and nothing raises.

Add a `from_reference(states)` method that stacks single-game states into a batch. It is not part of the protocol, but the tests and the perfect-play check use it.

## Step 3: test the batch against the single-game rules

`test_random_games_match_reference` plays 64 random games in both versions side by side. After every move it compares the board, the player to move, the winner, the legal moves and the terminal value. Finished games keep getting an action, as they do during self-play, to check that `step` tolerates it. Write this test before training anything. If the two versions disagree, training will still run and will quietly learn the wrong game.

```sh
uv run pytest tests/test_tictactoe_example.py
```

## Step 4: choose what the network sees, and the symmetries

`observe` returns two 3×3 planes: the player to move's marks, then the opponent's. Encoding the board from the mover's side means one network plays both X and O. Its value output is always "how good is this for me", which matches the value convention above.

The network is the library's ResNet. It reads `observation_shape` and `num_actions` from the game, so a new game needs no network code. Only its size is chosen per game: 2 blocks of 32 channels is plenty for tic-tac-toe.

`symmetries()` is optional. It lists the transformations that leave the rules unchanged. With `--symmetries`, every training sample is replaced by a random transformed copy, which gives the network up to 8 times as much varied data for free. A square board has 8: four rotations, each with and without a reflection.

```python
def symmetries(self):
    grid = np.arange(9).reshape(3, 3)
    views = [np.rot90(grid, k) for k in range(4)]
    views += [np.fliplr(v) for v in views]
    squares = np.stack([v.reshape(-1) for v in views])
    return squares, squares
```

Row `k` says where each square comes from: square `j` of the transformed board is square `squares[k, j]` of the original. The second array does the same for actions. In tic-tac-toe an action *is* a square, so the two arrays are the same; Othello appends its pass action, which every symmetry leaves in place. `test_symmetries_keep_values_and_map_perfect_moves` checks the permutation against the exact solution: every transformed position must have the same value, and its perfect moves must be the transformed perfect moves.

## Step 5: train

The training loop is `runner.run(game, args, opponents)`. The script passes its own defaults to `runner.add_arguments`, and every option can be overridden on the command line (`--help` lists them):

```python
runner.add_arguments(
    parser,
    checkpoint="checkpoints/tictactoe.safetensors",
    channels=32,
    blocks=2,
    simulations=16,
    buffer=50_000,
    eval_every=20,
)
```

`opponents` are the fixed players the network is measured against while it trains. Here they are a random player and a perfect player built from the exact solution, which picks a random move among the perfect ones.

```sh
uv run python examples/tictactoe.py --minutes 3 --symmetries
```

Every 20 iterations the script prints four scores: the network without search (`policy`) and with search, against the random player and against the perfect player. A score counts a win as 1 and a draw as 0.5. Weights, the replay buffer and the score log go to `checkpoints/tictactoe.*`. Add `--resume` to continue a run.

## Step 6: tell whether it learned

On a 24 GB M5 (MLX 0.32.4), the command above ([log](../benchmarks/data/tictactoe/3m.log.jsonl)) trained for 3.0 minutes of self-play and optimization, 3 min 8 s in all, and played 250,286 self-play games at 2,190 games per second. The process peaked at 225,723,184 bytes (215 MiB).

| Iteration | Training minutes | Policy vs random | Search vs random | Policy vs perfect | Search vs perfect |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.0 | 0.48 | 0.73 | 0.13 | 0.14 |
| 20 | 0.1 | 0.96 | 0.97 | 0.50 | 0.50 |
| 549 | 3.0 | 0.89 | 0.95 | 0.50 | 0.50 |

Read the scores against two reference points:

- **Against the perfect player, 0.50 is the maximum.** Perfect play from both sides is always a draw. The network without search reached 0.50 after 0.1 training minutes and stayed there at every later check: it never lost a game to perfect play. With 16 simulations, search lost a few games at two of the 29 checks (0.44 and 0.45). With so few simulations per move, search can miss an immediate threat that the policy alone gets right.
- **Against a random player, a perfect player scores 0.939** (2,000 games). From iteration 20 on, the network with search scored 0.91–0.98, about as well as perfect play over 128 games per check. Without search it scored 0.87–0.96.

After training, the script asks the network for a move in every reachable position where there is a move to make, 4,520 of them, and counts how often the move keeps the position's exact value:

```text
perfect moves over all 4520 reachable positions with a move to make:
  policy only: 0.927
  search, 16 sims: 0.975
```

Most of the misses are in positions the opponent has already lost, where the network picks a drawing move instead of a winning one. Only 34 of the policy's 332 misses give away a draw. Self-play between two good players rarely reaches positions after a blunder, so the network sees few of them. With `--simulations 64` and the same three minutes, search alone reached 0.993, but self-play ran a quarter as many games and the policy alone fell to 0.895.

So for your own game, look for three things in the log:

1. A score near the best possible against a strong fixed opponent. For tic-tac-toe that is the perfect player; for Othello in this repository it is Edax.
2. Search scoring at least as well as the raw policy.
3. Scores that stop changing while the loss keeps moving. That is the time to stop the run.

## How big is this

The rules take 77 lines without blank lines and comments: 27 for the single-game version and 50 for the batched one, docstrings included. With the exact solver, the perfect player and the training script, the whole file is 240 lines.

## What was hard

- **`step` on finished games and illegal actions.** Writing it so that it never raises took more care than the rules themselves. The trick is to make illegal moves do nothing, as `& (board == 0)` does above, rather than to check for them.
- **The direction of the symmetry permutation.** It is easy to write the inverse permutation by mistake, and rotations by 90 degrees are the ones that expose it. Check them against something exact, as the symmetry test does.
- **MLX indexing.** MLX cannot index an array with a NumPy array, so the line check uses `mx.take` with `mx.array(LINES)`.

Everything else (search, self-play, training, evaluation and checkpoints) came from the library unchanged.

## Your game next

- Copy `examples/tictactoe.py` and the test file, and rename the classes.
- Change `LINES`, the board size and `observation_shape` for a k-in-a-row game.
- For games where pieces move, keep more state in the dict (Connect4 and Othello in [`src/mac_alpha_zero/games/`](../src/mac_alpha_zero/games/) are larger examples).
- Keep the equivalence test against your single-game rules. It is the test that catches the bugs that training hides.
