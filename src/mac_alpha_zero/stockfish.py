"""Play chess against Stockfish (https://stockfishchess.org) at a set strength.

Stockfish is a separate GPL-3.0 program and is not part of this package. Install it
(`brew install stockfish`); it is only ever run as a subprocess, over UCI.

Stockfish is told each game as a FEN and the moves played since. The agent only sees
positions, so it works out the opponent's move from how the board changed since its own
last move; a position that does not follow from the last one starts a new game. Without
the moves, Stockfish would not know which positions had occurred before and would walk
into threefold repetitions.
"""

import atexit
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np

from mac_alpha_zero.arena import Agent
from mac_alpha_zero.chessbench import move_action
from mac_alpha_zero.games.base import State
from mac_alpha_zero.games.chess import Chess
from mac_alpha_zero.reference.chess import KING, PAWN, ChessState, to_fen

_FILES = "abcdefgh"
_PROMOTION_LETTERS = {2: "n", 3: "b", 4: "r", 5: "q"}


def _square(name: str) -> int:
    return (int(name[1]) - 1) * 8 + _FILES.index(name[0])


def _name(square: int) -> str:
    return _FILES[square % 8] + str(square // 8 + 1)


def apply_uci(board: np.ndarray, uci: str) -> np.ndarray:
    """The 64-square board after a legal UCI move (castling, en passant, promotion)."""
    board = board.copy()
    start, end = _square(uci[:2]), _square(uci[2:4])
    piece = int(board[start])
    if abs(piece) == PAWN and start % 8 != end % 8 and board[end] == 0:
        board[start // 8 * 8 + end % 8] = 0  # En passant.
    if abs(piece) == KING and abs(end - start) == 2:
        rook_from, rook_to = (start + 3, start + 1) if end > start else (start - 4, start - 1)
        board[rook_to], board[rook_from] = board[rook_from], 0
    if len(uci) == 5:
        piece = {"n": 2, "b": 3, "r": 4, "q": 5}[uci[4]] * (1 if piece > 0 else -1)
    board[start], board[end] = 0, piece
    return board


def infer_move(before: np.ndarray, after: np.ndarray, player: int) -> str | None:
    """The UCI move `player` made to turn `before` into `after`, or None if no single move
    explains the change."""
    left = [i for i in range(64) if before[i] * player > 0 and after[i] != before[i]]
    if not left:
        return None
    kings = [i for i in left if abs(int(before[i])) == KING]
    start = kings[0] if kings else left[0]
    piece = int(before[start])
    for end in range(64):
        if end == start or after[end] * player <= 0 or after[end] == before[end]:
            continue
        if abs(piece) == KING and abs(int(after[end])) != KING:
            continue
        uci = _name(start) + _name(end)
        if abs(piece) == PAWN and end // 8 in (0, 7):
            uci += _PROMOTION_LETTERS.get(abs(int(after[end])), "")
        if np.array_equal(apply_uci(before, uci), after):
            return uci
    return None


def state_fens(state: State) -> list[str]:
    """The FEN of every position of a batched chess state (move number 1)."""
    board = np.array(state["board"]).reshape(-1, 8, 8)
    player = np.array(state["player"])
    castling = np.array(state["castling"])
    en_passant = np.array(state["en_passant"])
    halfmove = np.array(state["halfmove"])
    return [
        to_fen(
            ChessState(
                board=board[i],
                player=int(player[i]),
                castling=tuple(bool(castling[i] >> k & 1) for k in range(4)),
                en_passant=None if en_passant[i] < 0 else int(en_passant[i]),
                halfmove_clock=int(halfmove[i]),
                fullmove=1,
            )
        )
        for i in range(len(player))
    ]


class Engine:
    """One Stockfish process. `elo` limits its strength (1320-3190); None plays at full
    strength. If the process dies during a search, it is restarted once for that search,
    and the position is reported on stderr."""

    def __init__(self, path: str = "stockfish", elo: int | None = None, hash_mb: int = 16):
        self.path, self.elo, self.hash_mb = path, elo, hash_mb
        self._start()

    def best_move(self, fen: str, moves: list[str], movetime_ms: int) -> str:
        try:
            return self._search(fen, moves, movetime_ms)
        except EngineExited as error:
            print(f"{error}; restarting it. Position: {_position(fen, moves)}", file=sys.stderr)
            for pipe in (self.process.stdin, self.process.stdout):
                try:
                    pipe.close()
                except BrokenPipeError:
                    pass  # Unsent input of the dead process.
            self._start()
            return self._search(fen, moves, movetime_ms)

    def close(self) -> None:
        if self.process.poll() is None:
            self._send("quit")
            self.process.wait()

    def _start(self) -> None:
        self.process = subprocess.Popen(
            [self.path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._wait("uciok")
        self._send("setoption name Threads value 1")
        self._send(f"setoption name Hash value {self.hash_mb}")
        if self.elo is not None:
            self._send("setoption name UCI_LimitStrength value true")
            self._send(f"setoption name UCI_Elo value {self.elo}")
        self._send("isready")
        self._wait("readyok")

    def _search(self, fen: str, moves: list[str], movetime_ms: int) -> str:
        self._send(_position(fen, moves))
        self._send(f"go movetime {movetime_ms}")
        return self._wait("bestmove").split()[1]

    def _send(self, line: str) -> None:
        try:
            self.process.stdin.write(line + "\n")
        except BrokenPipeError:
            raise EngineExited(self.process.wait()) from None

    def _wait(self, prefix: str) -> str:
        for line in self.process.stdout:
            if line.startswith(prefix):
                return line
        raise EngineExited(self.process.wait())


class EngineExited(RuntimeError):
    def __init__(self, returncode: int):
        super().__init__(f"Stockfish exited with code {returncode}")


def _position(fen: str, moves: list[str]) -> str:
    return f"position fen {fen}" + (" moves " + " ".join(moves) if moves else "")


def stockfish_agent(
    elo: int | None = None, movetime_ms: int = 100, processes: int = 8, path: str = "stockfish"
) -> Agent:
    """Agent that plays Stockfish's move, searching each position for `movetime_ms`.

    The positions of a batch are spread over `processes` single-threaded Stockfish
    processes. With a limited `elo`, Stockfish picks weaker moves at random, so games
    from the same start differ.
    """
    found = shutil.which(path)
    if found is None:
        raise FileNotFoundError(f"{path} not found; install Stockfish (brew install stockfish)")
    engines = [Engine(found, elo) for _ in range(processes)]
    pool = ThreadPoolExecutor(processes)

    def close():
        pool.shutdown()
        for engine in engines:
            engine.close()

    atexit.register(close)
    game = Chess()
    # Per batch slot: the game's first FEN, the moves since, and the board after them.
    games: dict[int, tuple[str, list[str], np.ndarray]] = {}

    def act(state: State) -> mx.array:
        fens = state_fens(state)
        players = np.array(state["player"])
        boards = np.array(state["board"])
        for i, fen in enumerate(fens):
            known = games.get(i)
            move = None if known is None else infer_move(known[2], boards[i], -int(players[i]))
            if move is None:
                games[i] = (fen, [], boards[i])
            else:
                games[i] = (known[0], known[1] + [move], boards[i])

        def work(k: int) -> list[tuple[int, str]]:
            return [
                (i, engines[k].best_move(games[i][0], games[i][1], movetime_ms))
                for i in range(k, len(fens), processes)
            ]

        actions = np.zeros(len(fens), dtype=np.int32)
        for part in pool.map(work, range(processes)):
            for i, move in part:
                actions[i] = move_action(move, int(players[i]))
                start, moves, board = games[i]
                games[i] = (start, moves + [move], apply_uci(board, move))
        legal = np.array(game.legal_mask(state))
        illegal = np.flatnonzero(~legal[np.arange(len(fens)), actions])
        if len(illegal):
            raise ValueError(f"Stockfish move not legal here: {fens[illegal[0]]}")
        return mx.array(actions)

    return act
