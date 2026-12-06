import numpy as np
import pytest

from mac_alpha_zero import chessbench, reference
from mac_alpha_zero.reference import chess as rules
from mac_alpha_zero.reference.chess import from_fen, uci_to_action

ref = reference.Chess()

# The first record of each ChessBench test file, byte for byte.
REAL = {
    "behavioral_cloning": (
        "35382f70706b3272322f3270317032702f34707062312f382f325034502f505032525050312f3352"
        "324b312062202d202d203520323965356534",
        ("8/ppk2r2/2p1p2p/4ppb1/8/2P4P/PP2RPP1/3R2K1 b - - 5 29", "e5e4"),
    ),
    "state_value": (
        "25382f3670312f382f344b3162312f3450332f382f336b342f37522062202d202d20302037353fc8"
        "f70124864d9c",
        ("8/6p1/8/4K1b1/4P3/8/3k4/7R b - - 0 75", 0.19503797801426692),
    ),
    "action_value": (
        "2d35726b312f327234702f335132706e2f382f3350342f382f505071352f4b325233522062202d20"
        "2d203020323904633263313fb28324fc6cb8dc",
        ("5rk1/2r4p/3Q2pn/8/3P4/8/PPq5/K2R3R b - - 0 29", "c2c1", 0.0723136059066038),
    ),
}


@pytest.mark.parametrize("kind", list(REAL))
def test_decode_and_encode_real_records(kind):
    record, values = bytes.fromhex(REAL[kind][0]), REAL[kind][1]
    assert chessbench.decode(record, kind) == values
    assert chessbench.encode(values, kind) == record


def test_decode_rejects_leftover_bytes():
    record = bytes.fromhex(REAL["state_value"][0])
    with pytest.raises(ValueError):
        chessbench.decode(record + b"x", "state_value")


def test_long_strings_use_multibyte_lengths():
    values = ("x" * 300, "e2e4", 0.5)
    record = chessbench.encode(values, "action_value")
    assert record[:2] == bytes([300 & 0x7F | 0x80, 300 >> 7])
    assert chessbench.decode(record, "action_value") == values


def test_bag_round_trip_and_slices():
    items = [bytes([i]) * (i + 1) for i in range(5)]
    data = chessbench.write_bag(items)
    assert int.from_bytes(data[-8:], "little") == sum(len(r) for r in items)
    assert list(chessbench.limits(data)) == [1, 3, 6, 10, 15]
    assert list(chessbench.records(data)) == items
    assert list(chessbench.records(data, 2, 4)) == items[2:4]
    with pytest.raises(ValueError):
        chessbench.limits(data[:-1])


FENS = [
    rules.START_FEN,
    "r3k2r/pppq1ppp/2n2n2/3pp3/1b1PP1b1/2N2N2/PPPQ1PPP/R3KB1R b Kq - 3 9",
    "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 41",
    "8/8/8/8/3pP3/8/8/4K2k b - e3 0 1",
    "3r3k/4P3/8/8/8/8/8/K7 w - - 17 80",
]


@pytest.mark.parametrize("fen", FENS)
def test_fen_state_matches_the_reference(fen):
    state = from_fen(fen)
    board, player, castling, en_passant, halfmove = chessbench.fen_state(fen)
    np.testing.assert_array_equal(np.frombuffer(board, dtype=np.int8), state.board.ravel())
    assert player == state.player
    assert castling == sum(1 << i for i, ok in enumerate(state.castling) if ok)
    assert en_passant == (-1 if state.en_passant is None else state.en_passant)
    assert halfmove == state.halfmove_clock


def test_move_action_matches_every_legal_move():
    rng = np.random.default_rng(0)
    for fen in FENS:
        state = from_fen(fen)
        for _ in range(30):
            legal = np.flatnonzero(ref.legal_mask(state))
            if len(legal) == 0:
                break
            for action in legal:
                uci = rules.action_to_uci(state, int(action))
                assert chessbench.move_action(uci, state.player) == action
            state = ref.step(state, int(rng.choice(legal)))


def test_convert():
    drawn = [
        ("8/3k4/8/8/5K2/8/8/8 w - - 0 52", "f4g5"),  # Kings only.
        ("8/2b5/3k4/8/8/8/5B2/K7 w - - 0 70", "f2e3"),  # Bishops on one colour.
        ("8/8/3k4/8/8/2Q5/8/K7 w - - 100 90", "c3c4"),  # 50-move rule.
    ]
    moves = [(FENS[1], "e8c8"), (FENS[2], "d5e6"), (FENS[4], "e7d8n")]
    items = [chessbench.encode(m, "behavioral_cloning") for m in moves[:1] + drawn + moves[1:]]
    out = chessbench.convert(chessbench.write_bag(items), "behavioral_cloning")
    assert len(out["action"]) == len(moves)
    for i, (fen, uci) in enumerate(moves):
        state = from_fen(fen)
        assert out["action"][i] == uci_to_action(state, uci)
        np.testing.assert_array_equal(out["board"][i], state.board.ravel())
    assert not out["repetitions"].any()

    values = [(FENS[0], 0.5), (FENS[1], 0.9), (drawn[0][0], 0.5), (FENS[2], 0.0)]
    items = [chessbench.encode(v, "state_value") for v in values]
    out = chessbench.convert(chessbench.write_bag(items), "state_value", 1)
    np.testing.assert_allclose(out["value"], [0.8, -1.0])
    assert list(out["player"]) == [-1, 1]
    assert set(out) == set(chessbench.STATE_FIELDS) | {"value"}
