"""Supervised chess positions from PGN game records, such as the Lichess database (CC0).

Every position before a move becomes one record: the state fields `games.Chess.observe`
reads, the move played as an action index, and the game result for the player to move.
The moves are replayed with the reference rules, so a game the rules cannot follow is
rejected whole.
"""

import re
from collections.abc import Iterable, Iterator

import mlx.core as mx
import numpy as np

from mac_alpha_zero import reference
from mac_alpha_zero.reference import chess as rules

FIELDS = {
    "board": (np.int8, (64,)),
    "player": (np.int8, ()),
    "castling": (np.uint8, ()),
    "en_passant": (np.int8, ()),
    "halfmove": (np.int32, ()),
    "repetitions": (np.int32, ()),
    "action": (np.int16, ()),
    "result": (np.int8, ()),
}

RESULTS = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}

_game = reference.Chess()
_HEADER = re.compile(r'\[(\w+)\s+"(.*)"\]')
# Comments, variations, numeric annotation glyphs, move numbers and results.
_NOISE = re.compile(r"\{[^}]*\}|\([^()]*\)|\$\d+|\d+\.(\.\.)?|1-0|0-1|1/2-1/2|\*")


def read_pgn(lines: Iterable[str]) -> Iterator[tuple[dict[str, str], str]]:
    """(headers, movetext) for every game in a PGN stream."""
    headers: dict[str, str] = {}
    moves: list[str] = []
    for line in lines:
        line = line.strip()
        if line.startswith("["):
            if moves:
                yield headers, " ".join(moves)
                headers, moves = {}, []
            match = _HEADER.match(line)
            if match:
                headers[match.group(1)] = match.group(2)
        elif line:
            moves.append(line)
    if headers or moves:
        yield headers, " ".join(moves)


def san_moves(movetext: str) -> list[str]:
    """The moves of a movetext, without numbers, comments, variations or the result."""
    text = movetext
    while True:  # Variations may nest.
        stripped = _NOISE.sub(" ", text)
        if stripped == text:
            return text.split()
        text = stripped


def accept(headers: dict[str, str], min_elo: int = 0, min_seconds: int = 0) -> bool:
    """Standard games from the initial position with a decisive or drawn result, both
    players rated at least `min_elo`, and an estimated duration (base + 40 increments,
    Lichess's definition) of at least `min_seconds`."""
    if headers.get("Result") not in RESULTS or "FEN" in headers:
        return False
    if headers.get("Variant", "Standard") != "Standard":
        return False
    if headers.get("Termination") in ("Abandoned", "Rules infraction"):
        return False
    try:
        elo = min(int(headers["WhiteElo"]), int(headers["BlackElo"]))
        base, increment = headers["TimeControl"].split("+")
        seconds = int(base) + 40 * int(increment)
    except (KeyError, ValueError):
        return min_elo <= 0 and min_seconds <= 0
    return elo >= min_elo and seconds >= min_seconds


def game_records(movetext: str, result: str) -> dict[str, np.ndarray] | None:
    """One record per position before a move. None if a move is illegal or unreadable.

    Lichess lets games go on past a threefold repetition nobody claimed; the reference
    rules end the game there, so the records stop at that position.
    """
    white_result = RESULTS[result]
    state = _game.initial_state()
    rows = []
    for san in san_moves(movetext):
        try:
            action = rules.san_to_action(state, san)
        except ValueError:
            # A finished game has no legal moves. Stop at a draw by rule; anything else
            # (an unreadable move, moves after a mate) rejects the game.
            if rules._drawn_by_rule(state):
                break
            return None
        rows.append(_record(state, action, white_result))
        state = _game.step(state, action)
    if not rows:
        return None
    return {key: np.array([row[key] for row in rows], dtype=FIELDS[key][0]) for key in FIELDS}


def _record(state: rules.ChessState, action: int, white_result: int) -> dict:
    return {
        "board": state.board.ravel(),
        "player": state.player,
        "castling": sum(1 << i for i, ok in enumerate(state.castling) if ok),
        "en_passant": -1 if state.en_passant is None else state.en_passant,
        "halfmove": state.halfmove_clock,
        "repetitions": state.history.count(rules._position_key(state)),
        "action": action,
        "result": white_result * state.player,
    }


def concatenate(records: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Join per-game records and add `game`, the index of each record's game."""
    joined = {key: np.concatenate([r[key] for r in records]) for key in FIELDS}
    joined["game"] = np.repeat(
        np.arange(len(records), dtype=np.int32), [len(r["action"]) for r in records]
    )
    return joined


def batch_state(data: dict[str, np.ndarray], index: np.ndarray) -> dict[str, mx.array]:
    """The state fields of records `index`, enough for `games.Chess.observe`."""
    return {key: mx.array(data[key][index]) for key in FIELDS if key not in ("action", "result")}
