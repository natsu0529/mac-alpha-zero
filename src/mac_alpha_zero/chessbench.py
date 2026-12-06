"""DeepMind's ChessBench: Lichess positions annotated by Stockfish 16.

Ruoss et al., "Amortized Planning with Large-Scale Transformers: A Case Study on Chess"
(NeurIPS 2024), https://github.com/google-deepmind/searchless_chess. The data is released
under CC BY 4.0, so anything trained on it must credit that source.

Files are "bag" files: the records back to back, then one little-endian uint64 per record
giving the offset where that record ends. The last of these offsets, the file's last 8
bytes, is also where the offsets start. Each record is an Apache Beam tuple encoding:
every string except a final one is prefixed by its UTF-8 length as a varint, a final
string runs to the end of the record, and a float is an 8-byte big-endian double.

The kinds used here:

- `behavioral_cloning`: (fen, Stockfish's move in UCI).
- `state_value`: (fen, win probability for the player to move).
- `action_value`: (fen, move, win probability after the move for the player making it).

The training files are shuffled, so the first records of a file are a random sample of
it. `action_value` lists one move of a position per record; the moves of a position are
spread over all 2,148 training shards.
"""

import struct
from collections.abc import Iterator, Sequence

import numpy as np

from mac_alpha_zero.chess_data import FIELDS as RECORD_FIELDS
from mac_alpha_zero.reference.chess import BISHOP, KING, QUEEN, _insufficient_material, encode_move

URL = "https://storage.googleapis.com/searchless_chess/data/"

KINDS = {
    "behavioral_cloning": ("fen", "move"),
    "state_value": ("fen", "win_prob"),
    "action_value": ("fen", "move", "win_prob"),
}

STATE_FIELDS = tuple(k for k in RECORD_FIELDS if k not in ("action", "result"))

# FEN piece letters as int8 codes (Black negative, two's complement); "." is empty.
_PIECES = bytes.maketrans(b".PNBRQKpnbrqk", bytes([0, 1, 2, 3, 4, 5, 6, *range(255, 249, -1)]))
_EMPTY = {str(n): "." * n for n in range(1, 9)}
_PROMOTIONS = {"n": 2, "b": 3, "r": 4, "q": QUEEN}


def limits(data: bytes) -> np.ndarray:
    """The end offset of every record of a bag file's bytes."""
    (start,) = struct.unpack_from("<Q", data, len(data) - 8)
    if start > len(data) - 8 or (len(data) - start) % 8:
        raise ValueError("not a bag file")
    ends = np.frombuffer(data, dtype="<u8", offset=start)
    if ends[-1] != start or np.any(np.diff(ends.astype(np.int64)) <= 0):
        raise ValueError("not a bag file")
    return ends


def write_bag(records: Sequence[bytes]) -> bytes:
    """A bag file holding `records`."""
    ends = np.cumsum([len(r) for r in records], dtype="<u8")
    return b"".join(records) + ends.tobytes()


def records(data: bytes, start: int = 0, stop: int | None = None) -> Iterator[bytes]:
    """Records `start` to `stop` of a bag file's bytes."""
    ends = limits(data)
    begin = int(ends[start - 1]) if start > 0 else 0
    for end in ends[start:stop].tolist():
        yield data[begin:end]
        begin = end


def _varint(data: bytes, i: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[i]
        i += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return value, i


def decode(record: bytes, kind: str) -> tuple:
    """The fields of one record of `kind`."""
    names = KINDS[kind]
    values, i = [], 0
    for k, name in enumerate(names):
        if name == "win_prob":
            values.append(struct.unpack_from(">d", record, i)[0])
            i += 8
        elif k == len(names) - 1:
            values.append(record[i:].decode())
            i = len(record)
        else:
            n, i = _varint(record, i)
            values.append(record[i : i + n].decode())
            i += n
    if i != len(record):
        raise ValueError(f"{len(record) - i} bytes left over in a {kind} record")
    return tuple(values)


def encode(values: Sequence, kind: str) -> bytes:
    """The record holding `values`; the inverse of `decode`."""
    names = KINDS[kind]
    parts = []
    for k, (name, value) in enumerate(zip(names, values, strict=True)):
        if name == "win_prob":
            parts.append(struct.pack(">d", value))
        else:
            text = value.encode()
            if k < len(names) - 1:
                n, prefix = len(text), bytearray()
                while n >= 0x80:
                    prefix.append(n & 0x7F | 0x80)
                    n >>= 7
                parts.append(bytes(prefix) + bytes([n]))
            parts.append(text)
    return b"".join(parts)


def fen_state(fen: str) -> tuple[bytes, int, int, int, int]:
    """(board as 64 int8 bytes, player, castling bits, en passant square or -1, halfmove
    clock) in the layout of `chess_data` records. Faster than `reference.from_fen`."""
    fields = fen.split()
    rows = fields[0].split("/")
    rows.reverse()  # Square 0 is a1.
    placement = "".join(rows)
    for digit, empty in _EMPTY.items():
        placement = placement.replace(digit, empty)
    if len(placement) != 64:
        raise ValueError(f"bad placement in {fen!r}")
    board = placement.encode().translate(_PIECES)
    player = 1 if fields[1] == "w" else -1
    castling = sum(1 << i for i, right in enumerate("KQkq") if right in fields[2])
    ep = fields[3]
    en_passant = -1 if ep == "-" else (int(ep[1]) - 1) * 8 + "abcdefgh".index(ep[0])
    halfmove = int(fields[4]) if len(fields) > 4 else 0
    return board, player, castling, en_passant, halfmove


def move_action(uci: str, player: int) -> int:
    """The action index of a UCI move, from its geometry alone (no legality check)."""
    start = (int(uci[1]) - 1) * 8 + "abcdefgh".index(uci[0])
    end = (int(uci[3]) - 1) * 8 + "abcdefgh".index(uci[2])
    return encode_move((start, end, _PROMOTIONS[uci[4]] if len(uci) == 5 else 0), player)


def convert(data: bytes, kind: str, start: int = 0, stop: int | None = None) -> dict:
    """Training records from records `start` to `stop` of a `behavioral_cloning` or
    `state_value` bag: the state fields `games.Chess.observe` reads, plus `action`
    (Stockfish's move) or `value` (2 * win probability - 1, for the player to move).
    Repetition counts are unknown and set to 0. Positions the reference rules count as
    drawn (insufficient material, 50-move rule) have no legal actions and are dropped."""
    if kind not in ("behavioral_cloning", "state_value"):
        raise ValueError(f"cannot convert {kind}")
    boards = bytearray()
    scalars, targets = [], []
    actions: dict[tuple[str, int], int] = {}
    for record in records(data, start, stop):
        fen, target = decode(record, kind)
        board, player, castling, en_passant, halfmove = fen_state(fen)
        boards += board
        scalars.append((player, castling, en_passant, halfmove))
        if kind == "behavioral_cloning":
            key = (target, player)
            if key not in actions:
                actions[key] = move_action(target, player)
            targets.append(actions[key])
        else:
            targets.append(2 * target - 1)
    n = len(scalars)
    columns = np.array(scalars, dtype=np.int32).reshape(n, 4)
    out = {
        "board": np.frombuffer(bytes(boards), dtype=np.int8).reshape(n, 64),
        "player": columns[:, 0].astype(np.int8),
        "castling": columns[:, 1].astype(np.uint8),
        "en_passant": columns[:, 2].astype(np.int8),
        "halfmove": columns[:, 3].astype(np.int32),
        "repetitions": np.zeros(n, dtype=np.int32),
    }
    if kind == "behavioral_cloning":
        out["action"] = np.array(targets, dtype=np.int16)
    else:
        out["value"] = np.array(targets, dtype=np.float32)
    keep = ~_drawn(out["board"], out["halfmove"])
    return {key: value[keep] for key, value in out.items()}


def _drawn(boards: np.ndarray, halfmove: np.ndarray) -> np.ndarray:
    drawn = halfmove >= 100
    pieces = np.abs(boards)
    # Only boards with at most one piece besides kings and bishops can lack material.
    few = ((pieces != 0) & (pieces != KING) & (pieces != BISHOP)).sum(axis=1) <= 1
    for i in np.flatnonzero(few & ~drawn):
        drawn[i] = _insufficient_material(boards[i].reshape(8, 8))
    return drawn
