"""The ``.data_root`` fallback in pipeline/_paths.py and its precedence.

No data root is needed: every test points DATA_ROOT_FILE at a temporary file and
clears both environment variables first.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import _paths  # noqa: E402


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    """No env vars, a private .data_root, and two candidate roots of each layout."""
    monkeypatch.delenv("STABLEBOUND_INDIA_DATA", raising=False)
    monkeypatch.delenv("STABLEBOUND_DATA_ROOT", raising=False)
    monkeypatch.setattr(_paths, "DATA_ROOT_FILE", tmp_path / ".data_root")
    deposit = tmp_path / "deposit"
    (deposit / "intermediates").mkdir(parents=True)
    crops = tmp_path / "Crops"
    crops.mkdir()
    return tmp_path, deposit, crops


def test_no_source_at_all_names_the_make_target(sandbox):
    with pytest.raises(_paths.DataRootError) as excinfo:
        _paths.resolve_root()
    message = str(excinfo.value)
    assert "make data-root" in message
    assert ".data_root" in message


def test_file_is_used_when_no_env_var_is_set(sandbox):
    _, deposit, _ = sandbox
    _paths.write_data_root_file(deposit)
    root, layout = _paths.resolve_root()
    assert root == deposit.resolve()
    assert layout == "deposit"


def test_layout_is_sniffed_from_the_recorded_root(sandbox):
    _, _, crops = sandbox
    _paths.write_data_root_file(crops)
    _, layout = _paths.resolve_root()
    assert layout == "crops"


def test_env_var_beats_the_file(sandbox, monkeypatch):
    _, deposit, crops = sandbox
    _paths.write_data_root_file(deposit)
    monkeypatch.setenv("STABLEBOUND_DATA_ROOT", str(crops))
    root, layout = _paths.resolve_root()
    assert root == crops.resolve()
    assert layout == "crops"


def test_cli_value_beats_env_var_and_file(sandbox, monkeypatch):
    _, deposit, crops = sandbox
    _paths.write_data_root_file(deposit)
    monkeypatch.setenv("STABLEBOUND_INDIA_DATA", str(deposit))
    root, _ = _paths.resolve_root(str(crops))
    assert root == crops.resolve()


def test_comments_and_blank_lines_are_ignored(sandbox):
    tmp, deposit, _ = sandbox
    (tmp / ".data_root").write_text(f"# a comment\n\n   {deposit}   \n")
    assert _paths.read_data_root_file() == str(deposit)


def test_blank_file_is_the_same_as_no_file(sandbox):
    tmp, _, _ = sandbox
    (tmp / ".data_root").write_text("# only a comment\n")
    assert _paths.read_data_root_file() is None
    with pytest.raises(_paths.DataRootError):
        _paths.resolve_root()


def test_write_refuses_a_missing_directory(sandbox):
    tmp, _, _ = sandbox
    with pytest.raises(_paths.DataRootError):
        _paths.write_data_root_file(tmp / "does-not-exist")
    assert not (tmp / ".data_root").exists()


def test_cli_set_then_show_round_trips(sandbox, capsys):
    tmp, deposit, _ = sandbox
    assert _paths._main(["--set", str(deposit)]) == 0
    assert _paths.read_data_root_file() == str(deposit.resolve())
    assert _paths._main([]) == 0
    out = capsys.readouterr().out
    assert str(deposit.resolve()) in out and "deposit" in out
    assert _paths._main(["--clear"]) == 0
    assert not (tmp / ".data_root").exists()
    assert _paths._main([]) == 1
