"""Chess rules speed: positions per second for one legal-move mask, terminal check and move.

    uv run python benchmarks/chess_rules_speed.py --backend reference
    uv run python benchmarks/chess_rules_speed.py --backend metal
    JAX_PLATFORMS=cpu uv run --group bench python benchmarks/chess_rules_speed.py --backend pgx

Every game first plays `--warmup` random plies, so the batch holds different middlegame
positions. The timed loop then plays the first legal action in every game. `metal` is
`games.Chess` (one GPU thread per game); `pgx` is pgx's chess vectorized with JAX, whose
`step` also computes the next legal-action mask.
"""

import argparse
import time

import numpy as np


def reference_runner(batch: int, warmup: int, plies: int):
    from mac_alpha_zero import reference

    game = reference.Chess()
    rng = np.random.default_rng(0)
    states = []
    for _ in range(batch):
        state = game.initial_state()
        for _ in range(warmup):
            state = game.step(state, int(rng.choice(np.flatnonzero(game.legal_mask(state)))))
        states.append(state)

    def run():
        current = list(states)
        for _ in range(plies):
            for i, state in enumerate(current):
                legal = game.legal_mask(state)
                if game.terminal_value(state) is None:
                    current[i] = game.step(state, int(np.argmax(legal)))

    return run


def metal_runner(batch: int, warmup: int, plies: int):
    import mlx.core as mx

    from mac_alpha_zero import games

    game = games.Chess()
    state = game.init(batch)
    key = mx.random.key(0)
    for _ in range(warmup):
        key, sample = mx.random.split(key)
        logits = mx.where(game.legal_mask(state), 0.0, -mx.inf)
        state = game.step(state, mx.random.categorical(logits, key=sample))
    mx.eval(state)

    def run():
        current = state
        for _ in range(plies):
            legal = game.legal_mask(current)
            done, _ = game.terminal(current)
            current = game.step(current, mx.argmax(legal, axis=-1))
            mx.eval(current, done)

    return run


def pgx_runner(batch: int, warmup: int, plies: int):
    import jax
    import jax.numpy as jnp
    import pgx

    env = pgx.make("chess")
    step = jax.jit(jax.vmap(env.step))
    state = jax.jit(jax.vmap(env.init))(jax.random.split(jax.random.PRNGKey(0), batch))

    @jax.jit
    def random_actions(key, mask):
        return jax.random.categorical(key, jnp.where(mask, 0.0, -jnp.inf))

    key = jax.random.PRNGKey(1)
    for _ in range(warmup):
        key, sample = jax.random.split(key)
        state = step(state, random_actions(sample, state.legal_action_mask))
    first_legal = jax.jit(lambda mask: jnp.argmax(mask, axis=-1))
    jax.block_until_ready(state)

    def run():
        current = state
        for _ in range(plies):
            current = step(current, first_legal(current.legal_action_mask))
        jax.block_until_ready(current)

    return run


RUNNERS = {"reference": reference_runner, "metal": metal_runner, "pgx": pgx_runner}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend", choices=RUNNERS, default="metal")
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 64, 256, 1024, 4096])
    parser.add_argument("--warmup", type=int, default=20, help="random plies before timing")
    parser.add_argument("--plies", type=int, default=20, help="timed plies per repeat")
    parser.add_argument("--repeats", type=int, default=3, help="report the best repeat")
    args = parser.parse_args()

    print(f"backend={args.backend} warmup={args.warmup} plies={args.plies}")
    for batch in args.batch:
        run = RUNNERS[args.backend](batch, args.warmup, args.plies)
        run()  # Compile.
        best = float("inf")
        for _ in range(args.repeats):
            start = time.perf_counter()
            run()
            best = min(best, time.perf_counter() - start)
        print(f"batch {batch:6d}: {batch * args.plies / best:13,.0f} positions/s", flush=True)


if __name__ == "__main__":
    main()
