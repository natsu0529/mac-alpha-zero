"""Tests for the tutorial game in examples/tictactoe.py (docs/custom-game.md)."""

import mlx.core as mx
import numpy as np
import pytest

from examples import tictactoe as ttt
from mac_alpha_zero import arena

ref = ttt.TicTacToe()
game = ttt.BatchedTicTacToe()


@pytest.fixture(scope="module")
def table():
    return ttt.solve_all()


def test_random_games_match_reference():
    rng = np.random.default_rng(0)
    batch = 64
    ref_states = [ref.initial_state() for _ in range(batch)]
    state = game.init(batch)
    for _ in range(10):
        done, value = game.terminal(state)
        legal = np.array(game.legal_mask(state))
        for i, s in enumerate(ref_states):
            expected = ref.terminal_value(s)
            assert bool(done[i]) == (expected is not None)
            assert float(value[i]) == (expected or 0.0)
            np.testing.assert_array_equal(legal[i], ref.legal_mask(s))
            np.testing.assert_array_equal(np.array(state["board"][i]), s.board)
            assert int(state["player"][i]) == s.player
            assert int(state["winner"][i]) == s.winner
        # Finished games get an arbitrary action, which the batched step must tolerate.
        actions = [int(rng.choice(np.flatnonzero(m))) if m.any() else 0 for m in legal]
        ref_states = [
            ref.step(s, a) if ref.terminal_value(s) is None else s
            for s, a in zip(ref_states, actions, strict=True)
        ]
        stepped = game.step(state, mx.array(actions, dtype=mx.int32))
        state = {
            k: mx.where(done.reshape(-1, *[1] * (v.ndim - 1)), state[k], v)
            for k, v in stepped.items()
        }


def test_observation_is_from_the_player_to_move():
    state = ref.step(ref.initial_state(), 4)  # X in the centre, O to move
    obs = np.array(game.observe(game.from_reference([state])))[0]
    assert obs.shape == game.observation_shape
    assert obs[1, 1, 0] == 0 and obs[1, 1, 1] == 1  # the centre is the opponent's
    assert obs.sum() == 1


def test_tic_tac_toe_is_a_draw_with_5478_positions(table):
    start = ttt.board_index(ref.initial_state().board)
    assert table[start][1] == 0.0
    assert len(table) == 5478
    assert sum(mask.any() for _, _, mask in table.values()) == 4520


def test_symmetries_keep_values_and_map_perfect_moves(table):
    squares, actions = game.symmetries()
    assert len(np.unique(squares, axis=0)) == 8
    np.testing.assert_array_equal(squares[0], np.arange(9))
    for state, value, mask in table.values():
        for k in range(8):
            _, other_value, other_mask = table[ttt.board_index(state.board[squares[k]])]
            assert other_value == value
            np.testing.assert_array_equal(other_mask, mask[actions[k]])


def test_perfect_agent_never_loses(table):
    perfect = ttt.perfect_agent(table)
    assert ttt.perfect_move_rate(game, perfect, table) == 1.0
    result = arena.evaluate(game, perfect, arena.random_agent(game, seed=1), 200)
    assert result.losses == 0 and result.wins > 150
    assert arena.evaluate(game, perfect, ttt.perfect_agent(table, seed=3), 50).draws == 50
    assert ttt.perfect_move_rate(game, arena.random_agent(game), table) < 0.8


def test_training_script_runs(tmp_path, monkeypatch, capsys):
    checkpoint = tmp_path / "t.safetensors"
    monkeypatch.setattr(
        "sys.argv",
        ["tictactoe.py", "--minutes", "0", "--games", "8", "--eval-games", "4"]
        + ["--channels", "4", "--blocks", "1", "--simulations", "2"]
        + ["--checkpoint", str(checkpoint)],
    )
    ttt.main()
    out = capsys.readouterr().out
    assert "policy vs perfect" in out and "policy only:" in out
    assert checkpoint.exists()
