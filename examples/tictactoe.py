"""Tic-tac-toe, added to mac-alpha-zero in one file. The tutorial is docs/custom-game.md.

    uv run python examples/tictactoe.py --minutes 3

The file has four parts:

1. `TicTacToe`: single-game rules in NumPy, the slow and obvious version.
2. `BatchedTicTacToe`: the same rules on MLX arrays for many games at once, which is
   what search, self-play and training use.
3. `solve_all` and `perfect_agent`: the exact game-theoretic value of every position,
   so we can check whether the trained network plays perfectly.
4. `main`: training, then the share of positions where the network picks a perfect move.
"""

import argparse
import functools
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mac_alpha_zero import arena, runner
from mac_alpha_zero.games import BatchedGame, State, Symmetries
from mac_alpha_zero.network import AlphaZeroNet, network_evaluator

# Squares are numbered 0-8, row by row. The eight lines that win:
LINES = np.array(
    [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]]
)


# 1. Single-game rules (the `reference.Game` protocol).


@dataclass(frozen=True, eq=False)
class TicTacToeState:
    board: np.ndarray  # (9,) int8: +1 for the first player (X), -1 for O, 0 empty
    player: int  # the player to move, +1 or -1
    winner: int = 0  # the player who just completed a line, or 0


class TicTacToe:
    num_actions = 9

    def initial_state(self) -> TicTacToeState:
        return TicTacToeState(np.zeros(9, dtype=np.int8), 1)

    def legal_mask(self, state: TicTacToeState) -> np.ndarray:
        if state.winner:
            return np.zeros(9, dtype=bool)
        return state.board == 0

    def step(self, state: TicTacToeState, action: int) -> TicTacToeState:
        if not self.legal_mask(state)[action]:
            raise ValueError(f"illegal action {action}")
        board = state.board.copy()
        board[action] = state.player
        won = any((board[line] == state.player).all() for line in LINES)
        return TicTacToeState(board, -state.player, state.player if won else 0)

    def terminal_value(self, state: TicTacToeState) -> float | None:
        """None while the game goes on, else the result for the player to move."""
        if state.winner:
            return -1.0  # only the player who just moved can have won
        if (state.board != 0).all():
            return 0.0
        return None


# 2. Batched rules (the `games.BatchedGame` protocol).


class BatchedTicTacToe:
    """`TicTacToe` for a batch of games. State keys match `TicTacToeState`, with a
    leading batch dimension: board (B, 9), player (B,), winner (B,), all int8."""

    num_actions = 9
    observation_shape = (3, 3, 2)  # (height, width, planes) of one network input

    def init(self, batch_size: int) -> State:
        return {
            "board": mx.zeros((batch_size, 9), dtype=mx.int8),
            "player": mx.ones((batch_size,), dtype=mx.int8),
            "winner": mx.zeros((batch_size,), dtype=mx.int8),
        }

    def observe(self, state: State) -> mx.array:
        """Two planes seen from the player to move: their own marks, then the opponent's."""
        relative = state["board"] * state["player"][:, None]
        planes = mx.stack([relative == 1, relative == -1], axis=-1)
        return planes.reshape(-1, 3, 3, 2).astype(mx.float32)

    def legal_mask(self, state: State) -> mx.array:
        return (state["board"] == 0) & (state["winner"] == 0)[:, None]

    def step(self, state: State, actions: mx.array) -> State:
        """Must not raise: callers discard results for illegal actions and finished games.
        Playing on an occupied square leaves the board unchanged."""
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

    def terminal(self, state: State) -> tuple[mx.array, mx.array]:
        won = state["winner"] != 0
        full = mx.all(state["board"] != 0, axis=1)
        return won | full, mx.where(won, -1.0, 0.0)

    def symmetries(self) -> Symmetries:
        """The 8 rotations and reflections of the board. Actions are squares, so the
        action permutation is the square permutation."""
        grid = np.arange(9).reshape(3, 3)
        views = [np.rot90(grid, k) for k in range(4)]
        views += [np.fliplr(v) for v in views]
        squares = np.stack([v.reshape(-1) for v in views])
        return squares, squares

    def from_reference(self, states) -> State:
        """Stack `TicTacToeState`s into a batched state."""
        return {
            "board": mx.array(np.stack([s.board for s in states]).astype(np.int8)),
            "player": mx.array(np.array([s.player for s in states], dtype=np.int8)),
            "winner": mx.array(np.array([s.winner for s in states], dtype=np.int8)),
        }


# 3. Perfect play, to check what the network learned.


def board_index(board) -> int:
    """A board as a base-3 number, the key of the tables below."""
    return int(sum((int(v) + 1) * 3**i for i, v in enumerate(board)))


def solve_all() -> dict[int, tuple[TicTacToeState, float, np.ndarray]]:
    """Every position reachable from the start, by board index: (state, value for the
    player to move, mask of the moves that keep that value)."""
    game = TicTacToe()
    table = {}

    @functools.cache
    def value(key: int) -> float:
        state = positions[key]
        result = game.terminal_value(state)
        if result is not None:
            table[key] = (state, result, np.zeros(9, dtype=bool))
            return result
        children = {}
        for action in np.flatnonzero(game.legal_mask(state)):
            child = game.step(state, int(action))
            positions.setdefault(board_index(child.board), child)
            children[int(action)] = -value(board_index(child.board))
        best = max(children.values())
        table[key] = (state, best, np.array([children.get(a) == best for a in range(9)]))
        return best

    start = game.initial_state()
    positions = {board_index(start.board): start}
    value(board_index(start.board))
    return table


def perfect_agent(table, seed: int = 0) -> arena.Agent:
    """Plays a uniformly random move among the perfect ones."""
    masks = np.zeros((3**9, 9), dtype=bool)
    for key, (_, _, mask) in table.items():
        masks[key] = mask
    masks = mx.array(masks)
    powers = mx.array(3 ** np.arange(9))
    key = mx.random.key(seed)

    def act(state: State) -> mx.array:
        nonlocal key
        key, subkey = mx.random.split(key)
        index = ((state["board"].astype(mx.int32) + 1) * powers).sum(axis=1)
        mask = masks[index]
        # Finished games have no perfect move; any action will be discarded.
        logits = mx.where(mask, 0.0, -mx.inf)
        logits = mx.where(mask.any(axis=1, keepdims=True), logits, 0.0)
        return mx.random.categorical(logits, key=subkey).astype(mx.int32)

    return act


def perfect_move_rate(game: BatchedGame, agent: arena.Agent, table) -> float:
    """Share of the non-final positions where `agent` picks a move that keeps the value."""
    positions = [(s, m) for s, _, m in table.values() if m.any()]
    actions = np.array(agent(game.from_reference([s for s, _ in positions])))
    return float(np.mean([m[a] for (_, m), a in zip(positions, actions, strict=True)]))


# 4. Training.


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # Per-game defaults: a small network and a short evaluation interval.
    runner.add_arguments(
        parser,
        checkpoint="checkpoints/tictactoe.safetensors",
        channels=32,
        blocks=2,
        simulations=16,
        buffer=50_000,
        eval_every=20,
    )
    args = parser.parse_args()

    game = BatchedTicTacToe()
    table = solve_all()
    opponents = {
        "random": (arena.random_agent(game, seed=args.seed + 1), None),
        "perfect": (perfect_agent(table, seed=args.seed + 2), None),
    }
    runner.run(game, args, opponents)

    net = AlphaZeroNet(game.observation_shape, game.num_actions, args.channels, args.blocks)
    net.load_weights(args.checkpoint)
    net.eval()

    def policy_agent(state):
        logits, _ = net(game.observe(state))
        masked = mx.where(game.legal_mask(state), logits, -mx.inf)
        return mx.argmax(masked, axis=-1).astype(mx.int32)

    search_agent = arena.gumbel_agent(game, network_evaluator(game, net), args.simulations)
    nonfinal = sum(m.any() for _, _, m in table.values())
    print(f"perfect moves over all {nonfinal} reachable positions with a move to make:")
    print(f"  policy only: {perfect_move_rate(game, policy_agent, table):.3f}")
    print(f"  search, {args.simulations} sims: {perfect_move_rate(game, search_agent, table):.3f}")


if __name__ == "__main__":
    main()
