import mlx.core as mx
import numpy as np
import pytest

from mac_alpha_zero import games, reference
from mac_alpha_zero.reference.chess import from_fen, uci_to_action

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal is not available")

ref = reference.Chess()
game = games.Chess() if mx.metal.is_available() else None

KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
POSITION_3 = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
POSITION_4 = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"
POSITION_4_MIRRORED = "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1"
POSITION_5 = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"
POSITION_6 = "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"

# Published perft counts (chessprogramming.org/Perft_Results), depth 1 first.
PERFT = {
    reference.chess.START_FEN: [20, 400, 8902],
    KIWIPETE: [48, 2039, 97862],
    POSITION_3: [14, 191, 2812, 43238],
    POSITION_4: [6, 264, 9467],
    POSITION_4_MIRRORED: [6, 264, 9467],
    POSITION_5: [44, 1486, 62379],
    POSITION_6: [46, 2079, 89890],
}


def assert_matches(state, ref_states):
    expected = game.from_reference(ref_states)
    for key, value in expected.items():
        np.testing.assert_array_equal(np.array(state[key]), np.array(value), err_msg=key)
    legal = np.array(game.legal_mask(state))
    done, value = game.terminal(state)
    for i, s in enumerate(ref_states):
        np.testing.assert_array_equal(legal[i], ref.legal_mask(s))
        result = ref.terminal_value(s)
        assert bool(done[i]) == (result is not None)
        assert float(value[i]) == (result or 0.0)
    return legal, np.array(done)


def play_random(ref_states, plies, seed):
    """Play random games with both implementations and compare after every ply."""
    rng = np.random.default_rng(seed)
    state = game.from_reference(ref_states)
    for _ in range(plies):
        legal, done = assert_matches(state, ref_states)
        if done.all():
            break
        actions = [int(rng.choice(np.flatnonzero(m))) if m.any() else 0 for m in legal]
        state = game.step(state, mx.array(actions, dtype=mx.int32))
        ref_states = [s if done[i] else ref.step(s, actions[i]) for i, s in enumerate(ref_states)]
        # Finished games may get any action; keep comparing them to the unchanged state.
        kept = game.from_reference(ref_states)
        state = {k: mx.where(_expand(mx.array(done), v.ndim), kept[k], v) for k, v in state.items()}


def _expand(mask, ndim):
    return mask.reshape(-1, *([1] * (ndim - 1)))


def test_random_games_match_reference():
    play_random([ref.initial_state() for _ in range(48)], plies=250, seed=0)


def test_random_games_from_perft_positions_match_reference():
    play_random([from_fen(fen) for fen in PERFT for _ in range(6)], plies=80, seed=1)


def test_random_endgames_match_reference():
    # Few pieces, so random play reaches the 50-move rule, threefold repetition,
    # insufficient material, promotions and mates within 300 plies.
    fens = [
        "8/8/4k3/8/8/2N5/4K3/4R3 w - - 0 1",
        "4k3/4p3/8/8/8/8/4P3/4K3 w - - 0 1",
        "r3k3/8/8/8/8/8/8/4K2R w Kq - 0 1",
        POSITION_3,
    ]
    play_random([from_fen(fen) for fen in fens for _ in range(8)], plies=300, seed=2)


def test_init_is_the_starting_position():
    state = game.init(3)
    assert_matches(state, [ref.initial_state()] * 3)


@pytest.mark.parametrize("fen", PERFT)
def test_perft(fen):
    state = game.from_reference([from_fen(fen)])
    for expected in PERFT[fen][:3]:
        mask = np.array(game.legal_mask(state))
        rows, actions = np.nonzero(mask)
        state = game.step({k: v[mx.array(rows)] for k, v in state.items()}, mx.array(actions))
        assert len(actions) == expected


def test_threefold_repetition_ends_the_game():
    moves = ["g1f3", "g8f6", "f3g1", "f6g8"] * 2
    s = ref.initial_state()
    state = game.init(1)
    for move in moves:
        action = uci_to_action(s, move)
        s = ref.step(s, action)
        state = game.step(state, mx.array([action]))
    assert int(state["repetitions"][0]) == 2
    done, value = game.terminal(state)
    assert bool(done[0]) and float(value[0]) == 0.0
    assert not np.array(game.legal_mask(state)).any()
    assert ref.terminal_value(s) == 0.0


@pytest.mark.parametrize(
    "fen, expected",
    [
        ("7k/8/6K1/8/8/8/8/5Q2 b - - 0 1", None),  # Black to move, not mated.
        ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", -1.0),  # Mate.
        ("7k/5Q2/5K2/8/8/8/8/8 b - - 0 1", 0.0),  # Stalemate.
        ("8/8/4k3/8/8/2B5/4K3/8 w - - 0 1", 0.0),  # King and bishop against king.
        ("8/8/4k3/8/8/2B5/4K3/3B4 w - - 0 1", None),  # Bishops on both colours.
        ("8/8/4k3/8/8/2B5/4K3/4B3 w - - 0 1", 0.0),  # Bishops on one colour.
        ("8/8/4k3/8/8/8/4K3/4R3 w - - 99 80", None),
        ("8/8/4k3/8/8/8/4K3/4R3 w - - 100 80", 0.0),  # 50-move rule.
    ],
)
def test_terminal_positions(fen, expected):
    s = from_fen(fen)
    assert ref.terminal_value(s) == expected
    done, value = game.terminal(game.from_reference([s]))
    assert bool(done[0]) == (expected is not None)
    assert float(value[0]) == (expected or 0.0)


def test_en_passant_counts_in_the_key_only_when_capturable():
    # After e2e4 no black pawn can capture on e3, so the key ignores the square.
    s = ref.step(ref.initial_state(), uci_to_action(ref.initial_state(), "e2e4"))
    state = game.step(game.init(1), mx.array([uci_to_action(ref.initial_state(), "e2e4")]))
    assert int(state["en_passant"][0]) == 20
    np.testing.assert_array_equal(np.array(state["key"]), np.array(game.from_reference([s])["key"]))


def test_observation():
    s = from_fen(KIWIPETE.replace(" w ", " b "))
    obs = np.array(game.observe(game.from_reference([s])))[0]
    assert obs.shape == game.observation_shape
    # Black to move: its pieces come first, with ranks mirrored (rank 8 at row 0).
    board = s.board[::-1] * -1
    for kind in range(1, 7):
        np.testing.assert_array_equal(obs[:, :, kind - 1], board == kind)
        np.testing.assert_array_equal(obs[:, :, 5 + kind], board == -kind)
    np.testing.assert_array_equal(obs[0, 0, 13:17], [1, 1, 1, 1])
    assert obs[..., 19].sum() == 0  # Not White to move.
