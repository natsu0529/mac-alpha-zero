import hashlib
import io
from importlib.metadata import entry_points

import pytest

from mac_alpha_zero import cli, games, pretrained, reference
from mac_alpha_zero.network import AlphaZeroNet
from mac_alpha_zero.play import play


@pytest.mark.parametrize("human", [1, -1])
def test_terminal_game_accepts_coordinates_and_handles_passing(human, capsys):
    game = reference.Othello()

    def first_legal(state):
        return game.legal_mask(state).nonzero()[0][0]

    def first_listed(prompt):
        return prompt.split("(")[1].split(")")[0].split(",")[0].upper()

    play(first_legal, human, first_listed)
    output = capsys.readouterr().out
    assert "passes." in output
    assert "Black 19, white 45." in output
    assert ("Agent wins." if human == 1 else "You win.") in output


def test_illegal_move_retries_and_quit_stops_before_agent_turn(capsys):
    answers = iter(["a1", "q"])
    play(lambda state: pytest.fail("unexpected agent turn"), 1, lambda _: next(answers))
    assert "Choose one of the listed squares." in capsys.readouterr().out


def test_console_script_points_at_cli():
    (script,) = entry_points(group="console_scripts", name="mac-alpha-zero")
    assert script.value == "mac_alpha_zero.cli:main"


class FakeRelease:
    def __init__(self):
        self.body = b"weights"
        self.weights = pretrained.Weights(
            "w.safetensors",
            "https://example.invalid/w",
            hashlib.sha256(self.body).hexdigest(),
            "7 B",
        )
        self.downloads = []

    def urlopen(self, url, timeout):
        self.downloads.append(url)
        return io.BytesIO(self.body)


@pytest.fixture
def release(tmp_path, monkeypatch):
    """Points the cache at tmp_path and serves the released weights from memory."""
    fake = FakeRelease()
    monkeypatch.setenv("MAC_ALPHA_ZERO_CACHE", str(tmp_path))
    monkeypatch.setattr(pretrained.urllib.request, "urlopen", fake.urlopen)
    return fake


def test_fetch_downloads_once_then_uses_the_cache(release, tmp_path):
    path = pretrained.fetch(release.weights)
    assert path == tmp_path / "w.safetensors" and path.read_bytes() == b"weights"
    assert pretrained.fetch(release.weights) == path
    assert release.downloads == [release.weights.url]
    assert list(tmp_path.iterdir()) == [path]


def test_fetch_replaces_a_corrupted_cache(release, tmp_path):
    (tmp_path / "w.safetensors").write_bytes(b"truncated")
    assert pretrained.fetch(release.weights).read_bytes() == b"weights"
    assert len(release.downloads) == 1


def test_fetch_rejects_a_download_with_the_wrong_hash(release, tmp_path):
    release.body = b"tampered"
    with pytest.raises(RuntimeError, match="SHA-256"):
        pretrained.fetch(release.weights)
    assert list(tmp_path.iterdir()) == []


def test_released_weights_are_pinned():
    assert pretrained.OTHELLO.url.endswith("/v0.1.0/othello.safetensors")
    assert pretrained.OTHELLO.sha256.startswith("7f9d0a67")


def test_cli_plays_a_full_game_with_local_weights(tmp_path, monkeypatch, capsys):
    game = games.Othello()
    checkpoint = tmp_path / "tiny.safetensors"
    AlphaZeroNet(game.observation_shape, game.num_actions, 8, 1).save_weights(str(checkpoint))
    monkeypatch.setattr(pretrained, "fetch", lambda *_: pytest.fail("unexpected download"))
    monkeypatch.setattr(
        "builtins.input", lambda prompt: prompt.split("(")[1].split(")")[0].split(",")[0]
    )
    cli.main(
        ["play", "othello", str(checkpoint), "--channels", "8", "--blocks", "1"]
        + ["--simulations", "2"]
    )
    output = capsys.readouterr().out
    assert "White plays" in output
    assert any(f"{result}. Black" in output for result in ("You win", "Agent wins", "Draw"))


def test_cli_rejects_a_missing_checkpoint(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["play", "othello", "--checkpoint", str(tmp_path / "missing.safetensors")])
    assert "checkpoint not found" in capsys.readouterr().err
