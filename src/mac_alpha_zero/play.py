"""Play Othello against a trained network in the terminal."""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from mac_alpha_zero import arena, games, reference
from mac_alpha_zero.network import AlphaZeroNet, network_evaluator
from mac_alpha_zero.reference.othello import PASS


def square_name(action) -> str:
    row, column = divmod(int(action), 8)
    return f"{'abcdefgh'[column]}{row + 1}"


def othello_agent(
    checkpoint: Path,
    *,
    simulations: int = 32,
    channels: int = 64,
    blocks: int = 4,
    improved_nonroot: bool = False,
) -> Callable:
    """Returns a function from a reference Othello state to the agent's action."""
    game = games.Othello()
    net = AlphaZeroNet(game.observation_shape, game.num_actions, channels, blocks)
    net.load_weights(str(checkpoint))
    net.eval()
    agent = arena.gumbel_agent(
        game, network_evaluator(game, net), simulations, improved_nonroot=improved_nonroot
    )
    return lambda state: agent(game.from_reference([state])).item()


def play(agent_move: Callable, human: int, read: Callable[[str], str] | None = None) -> None:
    """Plays one game; `human` is 1 for black (X) and -1 for white (O).

    `read` asks for the human's move and defaults to `input`.
    """
    read = read or input
    game = reference.Othello()
    state = game.initial_state()
    while True:
        print("  a b c d e f g h")
        for row, cells in enumerate(state.board, 1):
            print(row, " ".join({1: "X", -1: "O", 0: "."}[disc] for disc in cells))
        result = game.terminal_value(state)
        if result is not None:
            black, white = (np.count_nonzero(state.board == color) for color in (1, -1))
            outcome = (
                "Draw"
                if result == 0
                else ("You win" if result * state.player == human else "Agent wins")
            )
            print(f"{outcome}. Black {black}, white {white}.")
            return
        legal = np.flatnonzero(game.legal_mask(state))
        side = "Black" if state.player == 1 else "White"
        if legal[0] == PASS:
            action = PASS
            print(f"{side} passes.")
        elif state.player == human:
            choices = {square_name(action): action for action in legal}
            while True:
                try:
                    move = (
                        read(f"{side} to play ({', '.join(choices)}), or q to quit: ")
                        .strip()
                        .lower()
                    )
                except (EOFError, KeyboardInterrupt):
                    print()
                    return
                if move in ("q", "quit"):
                    return
                if move in choices:
                    action = choices[move]
                    break
                print("Choose one of the listed squares.")
        else:
            action = agent_move(state)
            print(f"{side} plays {square_name(action)}.")
        state = game.step(state, action)
