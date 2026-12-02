"""Batched chess with the same rules and action encoding as `reference.chess`.

Move generation, terminal checks and moves run as Metal kernels with one GPU thread per
game: chess rules branch too much for array operations (see ROADMAP.md, M2). Move
generation follows the reference (pseudo-legal moves, then a check that the own king is
not attacked after each one) on bitboards held in registers. The state keeps the
reference's 64-square board, which `step` updates directly.

Repetitions are tracked with 64-bit Zobrist keys of the reference's repetition key
(pieces, player to move, castling rights, and an en passant square only if a capture onto
it is legal).
"""

import mlx.core as mx
import numpy as np

from mac_alpha_zero.games.base import State
from mac_alpha_zero.reference import chess as reference

NUM_ACTIONS = 64 * reference.NUM_PLANES
# Earlier positions remembered for repetitions. A game ends by the 50-move rule once 100
# plies pass without a capture or pawn move, so a game in progress never needs more.
HISTORY = 100

# Zobrist keys: 13 per square (piece + 6), black to move, 16 castling-right sets and 64
# en passant squares.
_KEY_BLACK = 64 * 13
_KEY_CASTLING = _KEY_BLACK + 1
_KEY_EN_PASSANT = _KEY_CASTLING + 16
_ZOBRIST_NP = np.frombuffer(
    np.random.default_rng(20261202).bytes(8 * (_KEY_EN_PASSANT + 64)), dtype=np.uint64
).copy()

_HEADER = """
constant int Q_DIRS[8][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
constant int KNIGHT_STEPS[8][2] = {
    {2, 1}, {1, 2}, {-1, 2}, {-2, 1}, {-2, -1}, {-1, -2}, {1, -2}, {2, -1}};
// King from, king to, rook from, rook to: White O-O, White O-O-O, Black O-O, Black O-O-O.
constant int CASTLES[4][4] = {{4, 6, 7, 5}, {4, 2, 0, 3}, {60, 62, 63, 61}, {60, 58, 56, 59}};
constant int NUM_PLANES = 73;
constant int KEY_BLACK = 832;
constant int KEY_CASTLING = 833;
constant int KEY_EN_PASSANT = 849;

inline bool on_board(int r, int f) { return r >= 0 && r < 8 && f >= 0 && f < 8; }

// Mailbox helpers on a 64-square board, as in the reference. `step` and the en passant
// check of the repetition key use them; move generation uses the bitboards below.

// Whether any piece of player `by` attacks `square`.
bool attacked(thread const char* bd, int square, int by) {
    int r = square >> 3, f = square & 7;
    int pr = r - by;  // Pawns attack diagonally forward from one rank behind.
    if (pr >= 0 && pr < 8) {
        if (f > 0 && bd[pr * 8 + f - 1] == by) return true;
        if (f < 7 && bd[pr * 8 + f + 1] == by) return true;
    }
    for (int i = 0; i < 8; i++) {
        int nr = r + KNIGHT_STEPS[i][0], nf = f + KNIGHT_STEPS[i][1];
        if (on_board(nr, nf) && bd[nr * 8 + nf] == by * 2) return true;
        nr = r + Q_DIRS[i][0];
        nf = f + Q_DIRS[i][1];
        if (on_board(nr, nf) && bd[nr * 8 + nf] == by * 6) return true;
    }
    for (int i = 0; i < 8; i++) {
        int slider = (i & 1) ? 3 : 4;  // Diagonals: bishop, lines: rook.
        int nr = r + Q_DIRS[i][0], nf = f + Q_DIRS[i][1];
        while (on_board(nr, nf)) {
            int p = bd[nr * 8 + nf];
            if (p) {
                if (p == by * slider || p == by * 5) return true;
                break;
            }
            nr += Q_DIRS[i][0];
            nf += Q_DIRS[i][1];
        }
    }
    return false;
}

// The board after a move, without checking that it is legal.
void make_move(thread char* bd, int s, int e, int promotion, int player) {
    int piece = bd[s];
    int kind = abs(piece);
    if (kind == 1 && (e - s) % 8 != 0 && bd[e] == 0) {
        int passed = e - 8 * player;  // En passant: remove the pawn that was passed.
        if (passed >= 0 && passed < 64) bd[passed] = 0;
    }
    if (kind == 6 && abs(e - s) == 2) {
        for (int i = 0; i < 4; i++) {
            if (CASTLES[i][0] == s && CASTLES[i][1] == e) {
                bd[CASTLES[i][3]] = bd[CASTLES[i][2]];
                bd[CASTLES[i][2]] = 0;
            }
        }
    }
    bd[s] = 0;
    bd[e] = promotion ? promotion * player : piece;
}

int find_king(thread const char* bd, int player) {
    for (int i = 0; i < 64; i++) {
        if (bd[i] == player * 6) return i;
    }
    return 0;
}

bool leaves_king_safe(thread const char* bd, int s, int e, int promotion, int player) {
    char after[64];
    for (int i = 0; i < 64; i++) after[i] = bd[i];
    make_move(after, s, e, promotion, player);
    return !attacked(after, find_king(after, player), -player);
}

int encode(int s, int e, int promotion, int player) {
    int rs = player == 1 ? s : (s ^ 56);
    int re = player == 1 ? e : (e ^ 56);
    int dr = (re >> 3) - (rs >> 3), df = (re & 7) - (rs & 7);
    if (promotion >= 2 && promotion <= 4) {
        return rs * NUM_PLANES + 64 + 3 * (df + 1) + promotion - 2;
    }
    for (int i = 0; i < 8; i++) {
        if (KNIGHT_STEPS[i][0] == dr && KNIGHT_STEPS[i][1] == df) return rs * NUM_PLANES + 56 + i;
    }
    int dist = max(abs(dr), abs(df));
    for (int i = 0; i < 8; i++) {
        if (Q_DIRS[i][0] * dist == dr && Q_DIRS[i][1] * dist == df) {
            return rs * NUM_PLANES + 7 * i + dist - 1;
        }
    }
    return 0;
}

// Bitboards of one side's pieces, bit `rank * 8 + file`. Move generation works on these
// so that everything stays in registers.
struct Side {
    uint64_t p, n, b, r, q, k;
};

inline uint64_t bit(int s) { return uint64_t(1) << s; }

inline uint64_t occupied(Side side) { return side.p | side.n | side.b | side.r | side.q | side.k; }

inline int lowest(uint64_t bits) { return int(ctz(bits)); }

uint64_t step_attacks(int s, constant int (*steps)[2]) {
    uint64_t attacks = 0;
    int r = s >> 3, f = s & 7;
    for (int i = 0; i < 8; i++) {
        int nr = r + steps[i][0], nf = f + steps[i][1];
        if (on_board(nr, nf)) attacks |= bit(nr * 8 + nf);
    }
    return attacks;
}

// Squares a slider on `s` reaches along directions first, first + 2, ... (0: lines, 1:
// diagonals), up to and including the first occupied square.
uint64_t slider_attacks(int s, uint64_t occ, int first) {
    uint64_t attacks = 0;
    int r = s >> 3, f = s & 7;
    for (int i = first; i < 8; i += 2) {
        int nr = r + Q_DIRS[i][0], nf = f + Q_DIRS[i][1];
        while (on_board(nr, nf)) {
            uint64_t target = bit(nr * 8 + nf);
            attacks |= target;
            if (occ & target) break;
            nr += Q_DIRS[i][0];
            nf += Q_DIRS[i][1];
        }
    }
    return attacks;
}

// Whether `side`, whose pawns move towards rank + `by`, attacks square `s`.
bool attacked_by(int s, uint64_t occ, Side side, int by) {
    int r = s >> 3, f = s & 7;
    int pr = r - by;  // Pawns attack diagonally forward from one rank behind.
    if (pr >= 0 && pr < 8) {
        if (f > 0 && (side.p & bit(pr * 8 + f - 1))) return true;
        if (f < 7 && (side.p & bit(pr * 8 + f + 1))) return true;
    }
    if (step_attacks(s, KNIGHT_STEPS) & side.n) return true;
    if (step_attacks(s, Q_DIRS) & side.k) return true;
    if (slider_attacks(s, occ, 0) & (side.r | side.q)) return true;
    return (slider_attacks(s, occ, 1) & (side.b | side.q)) != 0;
}

// Whether the mover's king is safe after moving a piece of `kind` from `s` to `e`.
// `captured` is the square of the captured piece (or `e`), `rook` the rook's from and to
// squares when castling (or 0).
bool safe_after(Side me, Side op, uint64_t occ, int s, int e, int kind, int captured,
                uint64_t rook, int player) {
    uint64_t gone = ~bit(captured);
    op.p &= gone; op.n &= gone; op.b &= gone; op.r &= gone; op.q &= gone; op.k &= gone;
    occ = ((occ & ~bit(s) & gone) | bit(e)) ^ rook;
    int king = kind == 6 ? e : (me.k ? lowest(me.k) : 0);
    return !attacked_by(king, occ, op, -player);
}

// Counts legal moves and, if `out` is given, marks their actions. Stops at the first
// legal move when `out` is null.
int generate(Side me, Side op, int player, int rights, int ep, device bool* out) {
    uint64_t own = occupied(me);
    uint64_t occ = own | occupied(op);
    int count = 0;
    int promotions[4] = {5, 2, 3, 4};

    for (uint64_t pawns = me.p; pawns; pawns &= pawns - 1) {
        int s = lowest(pawns);
        int r = s >> 3, f = s & 7;
        int ahead = r + player;
        if (ahead < 0 || ahead > 7) continue;
        int targets[4];
        int n = 0;
        if (!(occ & bit(ahead * 8 + f))) {
            targets[n++] = ahead * 8 + f;
            int start_rank = player == 1 ? 1 : 6;
            if (r == start_rank && !(occ & bit((ahead + player) * 8 + f))) {
                targets[n++] = (ahead + player) * 8 + f;
            }
        }
        for (int side = f - 1; side <= f + 1; side += 2) {
            int t = ahead * 8 + side;
            if (side >= 0 && side < 8 && ((occupied(op) & bit(t)) || t == ep)) targets[n++] = t;
        }
        for (int i = 0; i < n; i++) {
            int t = targets[i];
            int captured = (t == ep && !(occ & bit(t))) ? t - 8 * player : t;
            if (!safe_after(me, op, occ, s, t, 1, captured, 0, player)) continue;
            bool promotes = (t >> 3) == 0 || (t >> 3) == 7;
            for (int k = 0; k < (promotes ? 4 : 1); k++) {
                count++;
                if (!out) return count;
                out[encode(s, t, promotes ? promotions[k] : 0, player)] = true;
            }
        }
    }

    for (int kind = 2; kind <= 6; kind++) {
        uint64_t pieces = kind == 2 ? me.n : kind == 3 ? me.b : kind == 4 ? me.r
                        : kind == 5 ? me.q : me.k;
        for (; pieces; pieces &= pieces - 1) {
            int s = lowest(pieces);
            uint64_t targets = kind == 2 ? step_attacks(s, KNIGHT_STEPS)
                             : kind == 6 ? step_attacks(s, Q_DIRS)
                             : kind == 3 ? slider_attacks(s, occ, 1)
                             : kind == 4 ? slider_attacks(s, occ, 0)
                             : slider_attacks(s, occ, 0) | slider_attacks(s, occ, 1);
            for (targets &= ~own; targets; targets &= targets - 1) {
                int t = lowest(targets);
                if (!safe_after(me, op, occ, s, t, kind, t, 0, player)) continue;
                count++;
                if (!out) return count;
                out[encode(s, t, 0, player)] = true;
            }
        }
    }

    for (int side = 0; side < 2; side++) {
        int c = player == 1 ? side : side + 2;
        if (!((rights >> c) & 1)) continue;
        int kf = CASTLES[c][0], kt = CASTLES[c][1], rf = CASTLES[c][2], rt = CASTLES[c][3];
        if (!(me.k & bit(kf)) || !(me.r & bit(rf))) continue;
        bool ok = true;
        for (int t = min(kf, rf) + 1; t < max(kf, rf); t++) ok = ok && !(occ & bit(t));
        int dir = kt > kf ? 1 : -1;
        for (int t = kf; ok; t += dir) {
            ok = !attacked_by(t, occ, op, -player);
            if (t == kt) break;
        }
        if (ok && safe_after(me, op, occ, kf, kt, 6, kt, bit(rf) | bit(rt), player)) {
            count++;
            if (!out) return count;
            out[encode(kf, kt, 0, player)] = true;
        }
    }
    return count;
}

uint64_t position_key(thread const char* bd, int player, int rights, int ep,
                      const device uint64_t* zobrist) {
    uint64_t key = zobrist[KEY_CASTLING + rights];
    for (int s = 0; s < 64; s++) {
        if (bd[s]) key ^= zobrist[s * 13 + bd[s] + 6];
    }
    if (player == -1) key ^= zobrist[KEY_BLACK];
    if (ep >= 0) {
        int r = ep >> 3, f = ep & 7;
        bool capturable = false;
        for (int side = f - 1; side <= f + 1; side += 2) {
            int s = (r - player) * 8 + side;
            if (side >= 0 && side < 8 && s >= 0 && s < 64 && bd[s] == player &&
                leaves_king_safe(bd, s, ep, 0, player)) {
                capturable = true;
            }
        }
        if (capturable) key ^= zobrist[KEY_EN_PASSANT + ep];
    }
    return key;
}
"""

_ANALYZE_SOURCE = """
    uint b = thread_position_in_grid.x;
    int p = player[b];
    Side me = {0, 0, 0, 0, 0, 0};
    Side op = {0, 0, 0, 0, 0, 0};
    int pieces = 0, others = 0, knights = 0, light = 0, dark = 0;
    for (int s = 0; s < 64; s++) {
        int v = board[b * 64 + s] * p;
        if (!v) continue;
        thread Side& side = v > 0 ? me : op;
        int kind = abs(v);
        if (kind == 1) side.p |= bit(s);
        else if (kind == 2) side.n |= bit(s);
        else if (kind == 3) side.b |= bit(s);
        else if (kind == 4) side.r |= bit(s);
        else if (kind == 5) side.q |= bit(s);
        else side.k |= bit(s);
        // Insufficient material: kings alone, a king and one minor piece against a king,
        // or kings and bishops that all stand on squares of one colour.
        if (kind == 6) continue;
        pieces++;
        if (kind == 3) {
            if (((s >> 3) + (s & 7)) & 1) light++; else dark++;
        } else if (kind == 2) {
            knights++;
        } else {
            others++;
        }
    }
    bool insufficient = pieces == 0 || (pieces == 1 && others == 0) ||
                        (others == 0 && knights == 0 && (light == 0 || dark == 0));
    bool drawn = halfmove[b] >= 100 || repetitions[b] >= 2 || insufficient;
    device bool* out = (WRITE_MASK && !drawn) ? legal + b * 4672 : nullptr;
    int count = generate(me, op, p, castling[b], en_passant[b], out);
    int king = me.k ? lowest(me.k) : 0;
    bool in_check = attacked_by(king, occupied(me) | occupied(op), op, -p);
    done[b] = count == 0 || drawn;
    value[b] = (count == 0 && in_check) ? -1.0f : 0.0f;
"""

_STEP_SOURCE = """
    uint b = thread_position_in_grid.x;
    char bd[64];
    for (int i = 0; i < 64; i++) bd[i] = board[b * 64 + i];
    int p = player[b];
    int rights = castling[b];
    int a = actions[b];
    if (a < 0 || a >= 4672) a = 0;

    int rel_from = a / NUM_PLANES, plane = a % NUM_PLANES;
    int s = p == 1 ? rel_from : (rel_from ^ 56);
    int dr, df, promotion = 0;
    if (plane < 56) {
        int dist = plane % 7 + 1;
        dr = Q_DIRS[plane / 7][0] * dist;
        df = Q_DIRS[plane / 7][1] * dist;
    } else if (plane < 64) {
        dr = KNIGHT_STEPS[plane - 56][0];
        df = KNIGHT_STEPS[plane - 56][1];
    } else {
        dr = 1;
        df = (plane - 64) / 3 - 1;
        promotion = 2 + (plane - 64) % 3;
    }
    dr *= p;  // Black's actions are seen with the ranks mirrored.
    int er = (s >> 3) + dr, ef = (s & 7) + df;
    int e = on_board(er, ef) ? er * 8 + ef : s;

    int kind = abs(bd[s]);
    if (kind == 1 && ((e >> 3) == 0 || (e >> 3) == 7) && promotion == 0) promotion = 5;
    bool irreversible = kind == 1 || bd[e] != 0;
    make_move(bd, s, e, promotion, p);

    for (int i = 0; i < 4; i++) {
        int kf = CASTLES[i][0], rf = CASTLES[i][2];
        if (s == kf || s == rf || e == kf || e == rf) rights &= ~(1 << i);
    }
    int ep = (kind == 1 && abs(e - s) == 16) ? (s + e) / 2 : -1;

    int length = irreversible ? 0 : min(history_length[b] + 1, HISTORY);
    for (int i = 0; i < HISTORY; i++) {
        uint64_t k = 0;
        if (i < length) k = i < history_length[b] ? history[b * HISTORY + i] : key[b];
        history_out[b * HISTORY + i] = k;
    }
    uint64_t new_key = position_key(bd, -p, rights, ep, zobrist);
    int repeats = 0;
    for (int i = 0; i < length; i++) repeats += history_out[b * HISTORY + i] == new_key;

    for (int i = 0; i < 64; i++) board_out[b * 64 + i] = bd[i];
    player_out[b] = -p;
    castling_out[b] = rights;
    en_passant_out[b] = ep;
    halfmove_out[b] = irreversible ? 0 : halfmove[b] + 1;
    history_length_out[b] = length;
    key_out[b] = new_key;
    repetitions_out[b] = repeats;
"""

_kernels: dict = {}


def _kernel(name: str, inputs: list[str], outputs: list[str], source: str):
    if name not in _kernels:
        _kernels[name] = mx.fast.metal_kernel(
            name=name, input_names=inputs, output_names=outputs, source=source, header=_HEADER
        )
    return _kernels[name]


class Chess:
    """Batched chess on the GPU. Needs Metal, whatever the default device.

    State keys, one row per game:
    - board (B, 64) int8: square `rank * 8 + file`, positive for White as in the reference.
    - player (B,) int8: +1 if White is to move, -1 otherwise.
    - castling (B,) uint8: bits 0-3 for White O-O, White O-O-O, Black O-O, Black O-O-O.
    - en_passant (B,) int8: the square a pawn just skipped, or -1.
    - halfmove (B,) int32: plies since the last capture or pawn move.
    - history (B, HISTORY) uint64: keys of the earlier positions since then, oldest first;
      history_length (B,) int32 of them are used.
    - key (B,) uint64: this position's key; repetitions (B,) int32: how often it occurred
      before.
    """

    num_actions = NUM_ACTIONS
    # 6 own and 6 opponent piece planes, then: repeated position, own and opponent
    # castling rights (king side, queen side), en passant square, plies since the last
    # capture or pawn move / 100, and White to move.
    observation_shape = (8, 8, 20)

    def __init__(self):
        self._zobrist = mx.array(_ZOBRIST_NP)
        self._initial = self.from_reference([reference.from_fen(reference.START_FEN)])

    def init(self, batch_size: int) -> State:
        return {k: mx.broadcast_to(v, (batch_size, *v.shape[1:])) for k, v in self._initial.items()}

    def observe(self, state: State) -> mx.array:
        """(B, 8, 8, 20) float32 from the player to move's view: Black's ranks mirrored."""
        player = state["player"].astype(mx.int32)
        black = (player == -1)[:, None, None]
        board = state["board"].astype(mx.int32).reshape(-1, 8, 8) * player[:, None, None]
        board = mx.where(black, board[:, ::-1, :], board)
        kinds = mx.arange(1, 7)
        pieces = [board[..., None] == kinds, board[..., None] == -kinds]

        rights = state["castling"].astype(mx.int32)
        own = mx.where(player == 1, rights & 3, (rights >> 2) & 3)
        opp = mx.where(player == 1, (rights >> 2) & 3, rights & 3)
        ep = state["en_passant"].astype(mx.int32)
        relative_ep = mx.where((ep >= 0) & (player == -1), ep ^ 56, ep)
        ep_plane = (mx.arange(64)[None] == relative_ep[:, None]).reshape(-1, 8, 8, 1)
        scalars = mx.stack(
            [
                state["repetitions"] > 0,
                own & 1,
                own >> 1,
                opp & 1,
                opp >> 1,
            ],
            axis=-1,
        ).astype(mx.float32)
        extra = mx.stack(
            [state["halfmove"].astype(mx.float32) / 100, (player == 1).astype(mx.float32)],
            axis=-1,
        )
        flat = mx.concatenate([scalars, extra], axis=-1)
        planes = mx.broadcast_to(flat[:, None, None, :], (flat.shape[0], 8, 8, flat.shape[1]))
        return mx.concatenate(
            [
                *(p.astype(mx.float32) for p in pieces),
                planes[..., :5],
                ep_plane.astype(mx.float32),
                planes[..., 5:],
            ],
            axis=-1,
        )

    def legal_mask(self, state: State) -> mx.array:
        """(B, 4672) bool. Empty for finished games."""
        return self._analyze(state, write_mask=True)[0]

    def terminal(self, state: State) -> tuple[mx.array, mx.array]:
        _, done, value = self._analyze(state, write_mask=False)
        return done, value

    def step(self, state: State, actions: mx.array) -> State:
        """Play `actions` (B,) in every game. An illegal action gives a meaningless state."""
        batch = state["player"].shape[0]
        names = [
            "board",
            "player",
            "castling",
            "en_passant",
            "halfmove",
            "history",
            "history_length",
            "key",
        ]
        kernel = _kernel(
            "chess_step",
            [*names, "actions", "zobrist"],
            [f"{n}_out" for n in names if n != "key"] + ["key_out", "repetitions_out"],
            _STEP_SOURCE,
        )
        outputs = kernel(
            inputs=[*(state[n] for n in names), actions.astype(mx.int32), self._zobrist],
            template=[("HISTORY", HISTORY)],
            grid=(batch, 1, 1),
            threadgroup=(min(batch, 64), 1, 1),
            output_shapes=[
                (batch, 64),
                (batch,),
                (batch,),
                (batch,),
                (batch,),
                (batch, HISTORY),
                (batch,),
                (batch,),
                (batch,),
            ],
            output_dtypes=[
                mx.int8,
                mx.int8,
                mx.uint8,
                mx.int8,
                mx.int32,
                mx.uint64,
                mx.int32,
                mx.uint64,
                mx.int32,
            ],
            stream=mx.gpu,
        )
        keys = [n for n in names if n != "key"] + ["key", "repetitions"]
        return dict(zip(keys, outputs, strict=True))

    def from_reference(self, states: list[reference.ChessState]) -> State:
        """Stack reference states into a batched state."""
        history_length = [len(s.history) for s in states]
        if max(history_length) > HISTORY:
            raise ValueError(f"more than {HISTORY} earlier positions")
        history = np.zeros((len(states), HISTORY), dtype=np.uint64)
        for i, s in enumerate(states):
            history[i, : len(s.history)] = [_zobrist_key(k) for k in s.history]
        key = [reference._position_key(s) for s in states]
        return {
            "board": mx.array(np.stack([s.board.ravel() for s in states]).astype(np.int8)),
            "player": mx.array(np.array([s.player for s in states], dtype=np.int8)),
            "castling": mx.array(
                np.array(
                    [sum(1 << i for i, ok in enumerate(s.castling) if ok) for s in states],
                    dtype=np.uint8,
                )
            ),
            "en_passant": mx.array(
                np.array(
                    [-1 if s.en_passant is None else s.en_passant for s in states], dtype=np.int8
                )
            ),
            "halfmove": mx.array(np.array([s.halfmove_clock for s in states], dtype=np.int32)),
            "history": mx.array(history),
            "history_length": mx.array(np.array(history_length, dtype=np.int32)),
            "key": mx.array(np.array([_zobrist_key(k) for k in key], dtype=np.uint64)),
            "repetitions": mx.array(
                np.array(
                    [s.history.count(k) for s, k in zip(states, key, strict=True)], dtype=np.int32
                )
            ),
        }

    def _analyze(self, state: State, write_mask: bool) -> tuple[mx.array, mx.array, mx.array]:
        batch = state["player"].shape[0]
        inputs = ["board", "player", "castling", "en_passant", "halfmove", "repetitions"]
        kernel = _kernel(
            "chess_analyze_mask" if write_mask else "chess_analyze",
            inputs,
            ["legal", "done", "value"],
            _ANALYZE_SOURCE,
        )
        return kernel(
            inputs=[state[n] for n in inputs],
            template=[("WRITE_MASK", write_mask)],
            grid=(batch, 1, 1),
            threadgroup=(min(batch, 64), 1, 1),
            output_shapes=[(batch, NUM_ACTIONS) if write_mask else (batch,), (batch,), (batch,)],
            output_dtypes=[mx.bool_, mx.bool_, mx.float32],
            init_value=0,
            stream=mx.gpu,
        )


def _zobrist_key(position_key: tuple) -> np.uint64:
    """The Zobrist key of a `reference.chess._position_key` tuple."""
    board_bytes, player, castling, en_passant = position_key
    board = np.frombuffer(board_bytes, dtype=np.int8).astype(np.int64)
    rights = sum(1 << i for i, ok in enumerate(castling) if ok)
    key = _ZOBRIST_NP[_KEY_CASTLING + rights]
    for square in np.flatnonzero(board):
        key ^= _ZOBRIST_NP[square * 13 + board[square] + 6]
    if player == reference.BLACK:
        key ^= _ZOBRIST_NP[_KEY_BLACK]
    if en_passant is not None:
        key ^= _ZOBRIST_NP[_KEY_EN_PASSANT + en_passant]
    return key
