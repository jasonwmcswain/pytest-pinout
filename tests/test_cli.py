"""Tests for the standalone `pinout` CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from pytest_pinout import __version__
from pytest_pinout.cli import build_parser, main


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_build_parser_returns_argument_parser() -> None:
    parser = build_parser()
    assert parser.prog == "pinout"


def test_version_flag_prints_version_and_exits_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["--version"])
    captured = capsys.readouterr()
    assert code == 0
    assert f"pytest-pinout {__version__}" in captured.out


def test_installed_console_script_version() -> None:
    proc = subprocess.run(
        ["pinout", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == f"pytest-pinout {__version__}"


def test_missing_subcommand_and_bad_usage_exit_two(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([]) == 2
    assert main(["nonexistent"]) == 2
    captured = capsys.readouterr()
    assert captured.err


def test_check_clean_project_exits_zero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n@pytest.fixture\ndef token() -> str:\n    return 'abc'\n",
    )
    _write(
        tmp_path / "test_ok.py",
        "def test_uses_token(token: str) -> None:\n    assert token == 'abc'\n",
    )

    code = main(["check", "--root", str(tmp_path), "--fast"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Found 0 errors, 0 warnings" in out
    assert "fast-ast" in out


def test_check_errors_exit_one_in_text_json_and_sarif(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n@pytest.fixture\ndef count() -> int:\n    return 1\n",
    )
    _write(
        tmp_path / "test_bad.py",
        "def test_mismatch(count: str) -> None:\n    assert count\n",
    )

    code_text = main(["check", "--root", str(tmp_path), "--type-checker", "fast-ast"])
    text_out = capsys.readouterr().out
    assert code_text == 1
    assert "PIN001" in text_out

    code_json = main(["check", "--root", str(tmp_path), "--fast", "--format", "json"])
    json_out = capsys.readouterr().out
    assert code_json == 1
    payload = json.loads(json_out)
    assert payload["schema_version"] == 1
    assert payload["summary"]["errors"] >= 1
    assert any(v["code"] == "PIN001" for v in payload["violations"])

    code_sarif = main(["check", "--root", str(tmp_path), "--fast", "--format", "sarif"])
    sarif_out = capsys.readouterr().out
    assert code_sarif == 1
    sarif = json.loads(sarif_out)
    assert sarif["version"] == "2.1.0"
    assert any(r["ruleId"] == "PIN001" for r in sarif["runs"][0]["results"])


def test_check_warnings_exit_zero_unless_fail_on_warnings(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n@pytest.fixture\ndef untyped():\n    return 1\n",
    )
    _write(
        tmp_path / "test_warn.py",
        "def test_uses(untyped) -> None:\n    assert untyped == 1\n",
    )

    assert main(["check", "--root", str(tmp_path), "--fast"]) == 0
    out_ok = capsys.readouterr().out
    assert "PIN007" in out_ok
    assert "0 errors, 1 warning" in out_ok

    assert main(["check", "--root", str(tmp_path), "--fast", "--fail-on-warnings"]) == 1
    out_fail = capsys.readouterr().out
    assert "PIN007" in out_fail


def test_check_output_file_and_parent_creation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n@pytest.fixture\ndef val() -> int:\n    return 42\n",
    )
    _write(
        tmp_path / "test_ok.py",
        "def test_val(val: int) -> None:\n    assert val == 42\n",
    )
    out_file = tmp_path / "reports" / "nested" / "pinout.json"

    code = main(
        [
            "check",
            "--root",
            str(tmp_path),
            "--fast",
            "--format",
            "json",
            "--output",
            str(out_file),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == ""
    assert out_file.is_file()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["summary"]["errors"] == 0

    out_short = tmp_path / "out.sarif"
    assert (
        main(
            [
                "check",
                "--root",
                str(tmp_path),
                "--fast",
                "--format",
                "sarif",
                "-o",
                str(out_short),
            ]
        )
        == 0
    )
    assert json.loads(out_short.read_text(encoding="utf-8"))["version"] == "2.1.0"


def test_check_fast_overrides_type_checker_flag(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n@pytest.fixture\ndef x() -> int:\n    return 1\n",
    )
    _write(
        tmp_path / "test_x.py",
        "def test_x(x: int) -> None:\n    assert x == 1\n",
    )

    code = main(
        [
            "check",
            "--root",
            str(tmp_path),
            "--fast",
            "--type-checker",
            "mypy",
            "--format",
            "json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["backend_used"] == "fast-ast"


@pytest.mark.parametrize("backend", ["mypy", "pyright", "fast-ast"])
def test_check_type_checker_backends(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n@pytest.fixture\ndef port() -> int:\n    return 8080\n",
    )
    _write(
        tmp_path / "test_port.py",
        "def test_port(port: str) -> None:\n    assert port\n",
    )

    code = main(
        [
            "check",
            "--root",
            str(tmp_path),
            "--type-checker",
            backend,
            "--format",
            "json",
        ]
    )
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["backend_used"] == backend
    assert any(v["code"] == "PIN001" for v in payload["violations"])


def test_check_config_override_and_missing_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n@pytest.fixture\ndef untyped():\n    return 1\n",
    )
    _write(
        tmp_path / "test_u.py",
        "def test_u(untyped) -> None:\n    assert untyped == 1\n",
    )
    custom_cfg = _write(
        tmp_path / "custom.toml",
        "[tool.pinout]\nrequire_fixture_annotations = 'error'\n",
    )

    code = main(
        [
            "check",
            "--root",
            str(tmp_path),
            "--config",
            str(custom_cfg),
            "--fast",
        ]
    )
    assert code == 1
    assert "PIN007 [error]" in capsys.readouterr().out

    missing_cfg = tmp_path / "does-not-exist.toml"
    code_missing = main(
        [
            "check",
            "--root",
            str(tmp_path),
            "--config",
            str(missing_cfg),
            "--fast",
        ]
    )
    assert code_missing == 2
    assert "config" in capsys.readouterr().err.lower()


def test_check_invalid_toml_and_missing_root_exit_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_cfg = _write(tmp_path / "bad.toml", "[tool.pinout\nnot valid toml")
    assert main(["check", "--root", str(tmp_path), "--config", str(bad_cfg)]) == 2
    assert capsys.readouterr().err

    assert main(["check", "--root", str(tmp_path / "nope")]) == 2
    assert capsys.readouterr().err


def test_check_positional_paths_scope_audit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(
        tmp_path / "good" / "test_good.py",
        "import pytest\n\n@pytest.fixture\ndef a() -> int:\n    return 1\n\n"
        "def test_a(a: int) -> None:\n    assert a == 1\n",
    )
    _write(
        tmp_path / "bad" / "test_bad.py",
        "import pytest\n\n@pytest.fixture\ndef b() -> int:\n    return 1\n\n"
        "def test_b(b: str) -> None:\n    assert b\n",
    )

    assert main(["check", "--root", str(tmp_path), "--fast", "good"]) == 0
    capsys.readouterr()
    assert main(["check", "--root", str(tmp_path), "--fast", "bad"]) == 1
    assert "PIN001" in capsys.readouterr().out


def test_graph_text_and_json_formats(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n@pytest.fixture\ndef api_url() -> str:\n    return 'https://example.test'\n",
    )
    _write(
        tmp_path / "test_api.py",
        "def test_fetch(api_url: str) -> None:\n    assert api_url\n\n"
        "def test_other(api_url: str) -> None:\n    assert 'http' in api_url\n",
    )

    code_text = main(["graph", "test_api.py::test_fetch", "--root", str(tmp_path)])
    text_out = capsys.readouterr().out
    assert code_text == 0
    assert "test_api.py::test_fetch" in text_out
    assert "api_url" in text_out
    assert "test_other" not in text_out

    code_json = main(
        ["graph", "test_api.py::test_fetch", "--root", str(tmp_path), "--format", "json"]
    )
    json_out = capsys.readouterr().out
    assert code_json == 0
    payload = json.loads(json_out)
    assert payload["schema_version"] == 1
    assert payload["target"] == "test_api.py::test_fetch"
    assert [c["nodeid"] for c in payload["consumers"]] == ["test_api.py::test_fetch"]

    code_all = main(["graph", "--root", str(tmp_path), "--format", "json"])
    assert code_all == 0
    all_payload = json.loads(capsys.readouterr().out)
    assert len(all_payload["consumers"]) == 2


def test_graph_missing_config_and_root_exit_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["graph", "--root", str(tmp_path / "missing")]) == 2
    assert capsys.readouterr().err

    assert main(["graph", "--root", str(tmp_path), "--config", str(tmp_path / "nope.toml")]) == 2
    assert capsys.readouterr().err


def test_init_manifests_writes_default_and_custom_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["init-manifests", "--root", str(tmp_path)])
    out = capsys.readouterr().out
    default_path = tmp_path / ".pinout_cache" / "plugin_manifests.json"
    assert code == 0
    assert default_path.is_file()
    assert str(default_path) in out
    data = json.loads(default_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert isinstance(data["fixtures"], dict)

    custom_out = tmp_path / "custom" / "manifests.json"
    code_custom = main(["init-manifests", "--root", str(tmp_path), "--output", str(custom_out)])
    assert code_custom == 0
    assert custom_out.is_file()

    assert main(["init-manifests", "--root", str(tmp_path / "missing")]) == 2
    assert capsys.readouterr().err


def test_check_audit_runtime_error_exits_two(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("mypy crashed")

    monkeypatch.setattr("pytest_pinout.cli.audit_project", _boom)

    code = main(["check", "--root", str(tmp_path)])
    err = capsys.readouterr().err
    assert code == 2
    assert "mypy crashed" in err
