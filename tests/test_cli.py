from __future__ import annotations

from pathlib import Path

from golf_action.cli import _discover_batch, _output_stems, build_parser


def test_single_command_contract() -> None:
    args = build_parser().parse_args(
        ["single", "--input", "input.mp4", "--output", "result.json"]
    )
    assert args.mode == "single"
    assert args.input == Path("input.mp4")
    assert args.output == Path("result.json")
    assert args.device == "cuda:0"


def test_batch_command_contract() -> None:
    args = build_parser().parse_args(["batch", "--input-dir", "videos", "--recursive"])
    assert args.mode == "batch"
    assert args.input_dir == Path("videos")
    assert args.recursive is True
    assert args.pattern == "*"
    assert args.fail_fast is False


def test_batch_discovery_respects_recursive_flag(tmp_path: Path) -> None:
    (tmp_path / "a.mp4").touch()
    (tmp_path / "ignore.txt").touch()
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "b.mov").touch()

    assert [path.name for path in _discover_batch(tmp_path, recursive=False)] == ["a.mp4"]
    assert [path.name for path in _discover_batch(tmp_path, recursive=True)] == [
        "a.mp4",
        "b.mov",
    ]
    assert [
        path.name for path in _discover_batch(tmp_path, recursive=True, pattern="a*.mp4")
    ] == ["a.mp4"]


def test_duplicate_stems_get_unique_output_names(tmp_path: Path) -> None:
    first = (tmp_path / "a" / "chunk.mp4").resolve()
    second = (tmp_path / "b" / "chunk.mp4").resolve()
    stems = _output_stems([first, second])
    assert stems[first].startswith("chunk_")
    assert stems[second].startswith("chunk_")
    assert stems[first] != stems[second]
