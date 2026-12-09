import shutil

import mlx.core as mx
import numpy as np
import pytest

from mac_alpha_zero import reference
from mac_alpha_zero.reference.chess import START_FEN, action_to_uci, from_fen, to_fen, uci_to_action
from mac_alpha_zero.stockfish import apply_uci, infer_move, state_fens

ref = reference.Chess()


def batched(states):
    return {
        "board": mx.array(np.stack([s.board.ravel() for s in states])),
        "player": mx.array(np.array([s.player for s in states], dtype=np.int8)),
        "castling": mx.array(
            np.array([sum(1 << i for i, ok in enumerate(s.castling) if ok) for s in states])
        ),
        "en_passant": mx.array(
            np.array([-1 if s.en_passant is None else s.en_passant for s in states])
        ),
        "halfmove": mx.array(np.array([s.halfmove_clock for s in states])),
    }


def test_state_fens_match_the_reference():
    rng = np.random.default_rng(0)
    states, state = [], ref.initial_state()
    for _ in range(80):
        legal = np.flatnonzero(ref.legal_mask(state))
        if len(legal) == 0:
            break
        states.append(state)
        state = ref.step(state, int(rng.choice(legal)))
    states.append(from_fen("r3k2r/8/8/3pP3/8/8/8/R3K2R w Kq d6 12 40"))
    expected = [" ".join(to_fen(s).split()[:5] + ["1"]) for s in states]
    assert state_fens(batched(states)) == expected


@pytest.mark.skipif(shutil.which("stockfish") is None, reason="Stockfish is not installed")
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal is not available")
def test_stockfish_agent_finds_mate_and_plays_legal_moves():
    from mac_alpha_zero import games
    from mac_alpha_zero.stockfish import stockfish_agent

    game = games.Chess()
    mate = from_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    state = game.from_reference([mate, from_fen(START_FEN), mate])
    actions = np.array(stockfish_agent(movetime_ms=50, processes=2)(state))
    assert actions[0] == actions[2] == uci_to_action(mate, "a1a8")
    weak = np.array(stockfish_agent(elo=1320, movetime_ms=20, processes=2)(state))
    assert np.array(game.legal_mask(state))[np.arange(3), weak].all()


MOVE_FENS = [
    "r3k2r/pppq1ppp/2n2n2/3pp3/1b1PP1b1/2N2N2/PPPQ1PPP/R3K2R w KQkq - 3 9",
    "r3k2r/pppq1ppp/2n2n2/3pp3/1b1PP1b1/2N2N2/PPPQ1PPP/R3K2R b KQkq - 3 9",
    "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 41",
    "8/8/8/8/3pP3/8/8/4K2k b - e3 0 1",
    "1n1r3k/2P1P3/8/8/8/8/3p1p2/K1N5 w - - 0 1",
    "1n1r3k/2P1P3/8/8/8/8/3p1p2/K1N5 b - - 0 1",
]


def test_apply_and_infer_every_legal_move():
    rng = np.random.default_rng(1)
    starts = [from_fen(f) for f in MOVE_FENS] + [ref.initial_state()] * 3
    for state in starts:
        for _ in range(60):
            legal = np.flatnonzero(ref.legal_mask(state))
            if len(legal) == 0:
                break
            before = state.board.ravel()
            for action in legal:
                uci = action_to_uci(state, int(action))
                after = ref.step(state, int(action)).board.ravel()
                np.testing.assert_array_equal(apply_uci(before, uci), after)
                assert infer_move(before, after, state.player) == uci
            state = ref.step(state, int(rng.choice(legal)))
    board = from_fen(START_FEN).board.ravel()
    assert infer_move(board, board, 1) is None


@pytest.mark.skipif(shutil.which("stockfish") is None, reason="Stockfish is not installed")
def test_engine_restarts_after_a_crash(capsys):
    from mac_alpha_zero.stockfish import Engine

    engine = Engine(shutil.which("stockfish"))
    engine.process.kill()
    engine.process.wait()
    move = engine.best_move(START_FEN, ["e2e4"], 10)
    engine.close()
    state = ref.step(from_fen(START_FEN), uci_to_action(from_fen(START_FEN), "e2e4"))
    assert ref.legal_mask(state)[uci_to_action(state, move)]
    assert "restarting" in capsys.readouterr().err
