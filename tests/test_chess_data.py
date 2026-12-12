import mlx.core as mx
import numpy as np
import pytest

from mac_alpha_zero import chess_data, games, reference
from mac_alpha_zero.reference import chess as rules
from mac_alpha_zero.reference.chess import from_fen, san_to_action, uci_to_action

ref = reference.Chess()


def to_san(state, action):
    """SAN with the minimal disambiguation, written independently of san_to_action."""
    moves = rules._actions(state)
    start, end, promotion = moves[action]
    board = state.board.ravel()
    piece = abs(int(board[start]))
    if piece == rules.KING and abs(end - start) == 2:
        return "O-O" if end > start else "O-O-O"
    name = rules._square_name
    capture = board[end] != 0 or (piece == rules.PAWN and start % 8 != end % 8)
    if piece == rules.PAWN:
        text = (name(start)[0] + "x" if capture else "") + name(end)
        return text + ("=" + "NBRQ"[promotion - 2] if promotion else "")
    rivals = [s for s, e, _ in moves.values() if e == end and s != start and abs(board[s]) == piece]
    if not rivals:
        hint = ""
    elif all(s % 8 != start % 8 for s in rivals):
        hint = name(start)[0]
    elif all(s // 8 != start // 8 for s in rivals):
        hint = name(start)[1]
    else:
        hint = name(start)
    return "NBRQK"[piece - 2] + hint + ("x" if capture else "") + name(end)


def test_san_round_trips_every_legal_move_in_random_games():
    rng = np.random.default_rng(0)
    for _ in range(6):
        state = ref.initial_state()
        for _ in range(100):
            legal = np.flatnonzero(ref.legal_mask(state))
            if len(legal) == 0:
                break
            for action in legal:
                assert san_to_action(state, to_san(state, int(action))) == action
            state = ref.step(state, int(rng.choice(legal)))


@pytest.mark.parametrize(
    "fen, san, uci",
    [
        (rules.START_FEN, "e4", "e2e4"),
        (rules.START_FEN, "Nf3!?", "g1f3"),
        ("4k3/8/8/8/8/8/8/1N3N1K w - - 0 1", "Nbd2", "b1d2"),
        ("4k3/8/8/R7/8/8/8/R6K w - - 0 1", "R1a3", "a1a3"),
        ("4k3/8/8/R7/8/8/8/R6K w - - 0 1", "R5a3+", "a5a3"),
        ("3r3k/4P3/8/8/8/8/8/K7 w - - 0 1", "exd8=N", "e7d8n"),
        ("3r3k/4P3/8/8/8/8/8/K7 w - - 0 1", "e8Q+", "e7e8q"),
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "O-O", "e1g1"),
        ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "O-O-O", "e8c8"),
        ("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1", "dxe6", "d5e6"),
        # The c3 knight is pinned, so Ne2 needs no disambiguation.
        ("4k3/8/8/b7/8/2N5/8/4KN2 w - - 0 1", "Ne3", "f1e3"),
        ("4k3/8/8/b7/8/2N5/8/4K1N1 w - - 0 1", "Ne2#", "g1e2"),
    ],
)
def test_san_to_action(fen, san, uci):
    state = from_fen(fen)
    assert san_to_action(state, san) == uci_to_action(state, uci)


@pytest.mark.parametrize(
    "fen, san",
    [
        ("4k3/8/8/8/8/8/8/1N3N1K w - - 0 1", "Nd2"),  # Ambiguous.
        (rules.START_FEN, "e5"),  # Illegal.
        (rules.START_FEN, "O-O"),
        (rules.START_FEN, "hello"),
    ],
)
def test_san_to_action_rejects(fen, san):
    with pytest.raises(ValueError):
        san_to_action(from_fen(fen), san)


PGN = """[Event "Rated Blitz game"]
[Result "1-0"]
[WhiteElo "2105"]
[BlackElo "1987"]
[TimeControl "300+0"]
[Termination "Normal"]

1. e4 { [%clk 0:05:00] } 1... e5 { [%clk 0:05:00] } 2. Bc4 Nc6 3. Qh5 Nf6?? (3... g6 4. Qf3)
4. Qxf7# 1-0

[Event "Rated Bullet game"]
[Result "1/2-1/2"]
[WhiteElo "2300"]
[BlackElo "2250"]
[TimeControl "60+0"]

1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 5. Nf3 Nf6 6. Ng1 1/2-1/2
"""


def test_read_pgn_and_san_moves():
    first, second = chess_data.read_pgn(PGN.splitlines())
    assert first[0]["Result"] == "1-0" and second[0]["TimeControl"] == "60+0"
    assert chess_data.san_moves(first[1]) == ["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6??", "Qxf7#"]


def test_accept():
    first, second = (h for h, _ in chess_data.read_pgn(PGN.splitlines()))
    assert chess_data.accept(first, min_elo=1900, min_seconds=180)
    assert not chess_data.accept(first, min_elo=2000)
    assert not chess_data.accept(second, min_seconds=180)
    assert chess_data.accept(second, min_elo=2200, min_seconds=60)
    assert not chess_data.accept({**first, "Result": "*"})
    assert not chess_data.accept({**first, "FEN": rules.START_FEN})
    assert not chess_data.accept({**first, "Termination": "Abandoned"})


def test_game_records_follow_the_game():
    (_, movetext), _ = chess_data.read_pgn(PGN.splitlines())
    records = chess_data.game_records(movetext, "1-0")
    moves = ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"]
    state = ref.initial_state()
    for i, uci in enumerate(moves):
        assert records["action"][i] == uci_to_action(state, uci)
        np.testing.assert_array_equal(records["board"][i], state.board.ravel())
        assert records["player"][i] == state.player
        assert records["result"][i] == state.player  # White won.
        state = ref.step(state, uci_to_action(state, uci))
    assert len(records["action"]) == len(moves)
    assert ref.terminal_value(state) == -1.0


def test_game_records_stop_at_an_unclaimed_threefold_repetition():
    _, (_, movetext) = chess_data.read_pgn(PGN.splitlines())
    records = chess_data.game_records(movetext, "1/2-1/2")
    # The starting position occurs for the third time after 8 plies.
    assert len(records["action"]) == 8
    assert list(records["repetitions"]) == [0, 0, 0, 0, 1, 1, 1, 1]
    assert not records["result"].any()


def test_game_records_reject_illegal_games():
    assert chess_data.game_records("1. e4 e5 2. Ke3", "1-0") is None
    assert chess_data.game_records("1. f3 e5 2. g4 Qh4# 3. a3", "0-1") is None


def test_concatenate_numbers_games():
    a = chess_data.game_records("1. e4 e5", "1-0")
    b = chess_data.game_records("1. d4", "0-1")
    data = chess_data.concatenate([a, b])
    assert list(data["game"]) == [0, 0, 1]
    assert list(data["result"]) == [1, -1, -1]


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal is not available")
def test_batch_state_observes_like_the_environment():
    (_, movetext), _ = chess_data.read_pgn(PGN.splitlines())
    data = chess_data.concatenate([chess_data.game_records(movetext, "1-0")])
    game = games.Chess()
    states, state = [], ref.initial_state()
    for action in data["action"]:
        states.append(state)
        state = ref.step(state, int(action))
    index = np.arange(len(states))
    np.testing.assert_array_equal(
        np.array(game.observe(chess_data.batch_state(data, index))),
        np.array(game.observe(game.from_reference(states))),
    )
