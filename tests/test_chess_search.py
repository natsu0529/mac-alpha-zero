import mlx.core as mx
import numpy as np
import pytest

from mac_alpha_zero import games, kernels, reference
from mac_alpha_zero.mcts import search
from mac_alpha_zero.reference.chess import from_fen

from .test_batched_mcts import cpu  # noqa: F401

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal is not available")

ref = reference.Chess()
game = games.Chess() if mx.metal.is_available() else None

# Multiples of a power of two, so sums over the legal actions are exact in any order.
PRIORS = (1 + np.arange(ref.num_actions) % 5) / 256


def ref_evaluator(state):
    # Piece count difference for the player to move.
    value = float(np.clip(np.sign(state.board).sum() * state.player / 16, -0.9, 0.9))
    return PRIORS, value


def batched_evaluator(state):
    count = mx.sign(state["board"].astype(mx.float64)).sum(axis=-1)
    value = mx.clip(count * state["player"].astype(mx.float64) / 16, -0.9, 0.9)
    priors = mx.broadcast_to(mx.array(PRIORS, dtype=mx.float64), (count.shape[0], ref.num_actions))
    return priors, value


def random_positions(count, seed, max_moves=60):
    rng = np.random.default_rng(seed)
    positions = []
    while len(positions) < count:
        state = ref.initial_state()
        for _ in range(rng.integers(0, max_moves + 1)):
            if ref.terminal_value(state) is not None:
                break
            state = ref.step(state, int(rng.choice(np.flatnonzero(ref.legal_mask(state)))))
        if ref.terminal_value(state) is None:
            positions.append(state)
    return positions


# Trees from these reach mates, stalemates and insufficient material within a few plies.
ENDGAMES = [
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",  # Back-rank mate in one.
    "7k/8/5K2/8/8/8/8/6Q1 w - - 0 1",  # Queen mates or stalemates.
    "7n/8/4k3/8/8/2B5/4K3/8 w - - 0 1",  # Bxh8 leaves insufficient material.
]


@pytest.mark.parametrize("num_simulations", [1, 10, 64])
def test_search_matches_reference_exactly_in_float64(cpu, num_simulations):  # noqa: F811
    positions = [ref.initial_state()] + random_positions(5, seed=num_simulations)
    positions += [from_fen(fen) for fen in ENDGAMES]
    result = search(
        game, game.from_reference(positions), batched_evaluator, num_simulations, dtype=mx.float64
    )
    for i, state in enumerate(positions):
        expected = reference.run_mcts(ref, state, ref_evaluator, num_simulations)
        np.testing.assert_array_equal(np.array(result.visit_counts[i]), expected.visit_counts)
        assert float(result.root_value[i]) == expected.root_value


@pytest.mark.skipif(not kernels.is_available(), reason="needs the Metal GPU")
def test_kernels_match_pure_mlx():
    def evaluator(state):
        count = mx.sign(state["board"].astype(mx.float32)).sum(axis=-1)
        value = mx.clip(count * state["player"].astype(mx.float32) / 16, -0.9, 0.9)
        priors = mx.array(PRIORS.astype(np.float32))
        return mx.broadcast_to(priors, (count.shape[0], ref.num_actions)), value

    positions = random_positions(16, seed=7) + [from_fen(fen) for fen in ENDGAMES]
    root = game.from_reference(positions)
    plain = search(game, root, evaluator, 64)
    fused = search(game, root, evaluator, 64, use_kernels=True)
    np.testing.assert_array_equal(np.array(fused.visit_counts), np.array(plain.visit_counts))
