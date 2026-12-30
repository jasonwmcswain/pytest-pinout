"""Tests for the pytest-pinout runtime pytest plugin."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pytest_pinout import plugin
from pytest_pinout.plugin import RUNTIME_VALIDATOR_KEY
from pytest_pinout.runtime import RuntimeValidator

pytest_plugins = ["pytester"]


def test_bare_pinout_strict_fails_provider_mismatch(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        from collections.abc import Iterator
        import pytest

        @pytest.fixture
        def bad_provider() -> Iterator[int]:
            yield None  # type: ignore[misc]

        def test_uses_bad(bad_provider):
            assert bad_provider is None
        """
    )
    result = pytester.runpytest("--pinout")
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*PinoutContractError*bad_provider*"])


def test_bare_pinout_strict_fails_consumer_mismatch(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        import pytest

        @pytest.fixture
        def raw_val():
            return "bad"

        def test_consumer(raw_val: int) -> None:
            assert raw_val == "bad"
        """
    )
    result = pytester.runpytest("--pinout")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*PinoutContractError*raw_val*"])


def test_pinout_warn_passes_and_prints_summary(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        import pytest

        @pytest.fixture
        def raw_val():
            return "bad"

        def test_consumer(raw_val: int) -> None:
            assert raw_val == "bad"
        """
    )
    result = pytester.runpytest("--pinout=warn")
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(
        [
            "*pytest-pinout runtime summary*",
            "*mode=warn*dynamic_edges=0*violations=1*",
            "*PIN001 [[]warning[]]*raw_val*",
        ]
    )


def test_pinout_off_performs_zero_checks(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        import pytest

        @pytest.fixture
        def bad_provider() -> int:
            return "nope"  # type: ignore[return-value]

        def test_consumer(bad_provider: float) -> None:
            assert bad_provider == "nope"
        """
    )
    result = pytester.runpytest("--pinout=off")
    result.assert_outcomes(passed=1)
    assert "pytest-pinout runtime summary" not in result.stdout.str()


def test_ini_options_respected_and_cli_overrides(pytester: pytest.Pytester) -> None:
    pytester.makeini(
        """
        [pytest]
        pinout_runtime_mode = warn
        pinout_runtime_sample_size = 2
        pinout_use_beartype = true
        """
    )
    pytester.makepyfile(
        """
        import pytest
        from pytest_pinout.plugin import RUNTIME_VALIDATOR_KEY

        @pytest.fixture
        def big_list() -> list[int]:
            return [1, 2, 3, "bad_mid", 5, 6]  # type: ignore[list-item]

        def test_validator_config(request: pytest.FixtureRequest, big_list: list[int]) -> None:
            validator = request.config.stash[RUNTIME_VALIDATOR_KEY]
            assert validator.mode == "warn"
            assert validator.sample_size == 2
            assert validator.use_beartype is True
        """
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*mode=warn*"])

    # CLI --pinout=off overrides INI pinout_runtime_mode=warn.
    override_result = pytester.runpytest("--pinout=off")
    override_result.assert_outcomes(failed=1)


def test_invalid_ini_mode_raises_usage_error(pytester: pytest.Pytester) -> None:
    pytester.makeini(
        """
        [pytest]
        pinout_runtime_mode = bogus
        """
    )
    pytester.makepyfile("def test_ok(): pass")
    result = pytester.runpytest()
    assert result.ret == pytest.ExitCode.USAGE_ERROR


def test_dynamic_getfixturevalue_persisted_and_restored(pytester: pytest.Pytester) -> None:
    original_fn = pytest.FixtureRequest.getfixturevalue
    pytester.makepyfile(
        """
        import pytest

        @pytest.fixture
        def dyn() -> int:
            return 42

        def test_dynamic(request: pytest.FixtureRequest) -> None:
            assert request.getfixturevalue("dyn") == 42
        """
    )
    result = pytester.runpytest("--pinout=warn")
    result.assert_outcomes(passed=1)
    assert pytest.FixtureRequest.getfixturevalue is original_fn

    cache_file = pytester.path / ".pinout_cache" / "dynamic_edges.json"
    assert cache_file.is_file()
    data = json.loads(cache_file.read_text(encoding="utf-8"))
    assert data == {"test_dynamic_getfixturevalue_persisted_and_restored.py::test_dynamic": ["dyn"]}


def test_json_and_sarif_reports_emitted(pytester: pytest.Pytester) -> None:
    json_path = pytester.path / "reports" / "pinout.json"
    sarif_path = pytester.path / "reports" / "pinout.sarif"
    pytester.makepyfile(
        """
        import pytest

        @pytest.fixture
        def val():
            return "oops"

        def test_mismatch(val: int) -> None:
            assert val == "oops"
        """
    )
    result = pytester.runpytest(
        "--pinout=warn",
        f"--pinout-json={json_path}",
        f"--pinout-sarif={sarif_path}",
    )
    result.assert_outcomes(passed=1)

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["version"] == "1.0.1"
    assert report["summary"]["warnings"] == 1
    assert report["violations"][0]["code"] == "PIN001"

    sarif = json.loads(sarif_path.read_text(encoding="utf-8"))
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["results"][0]["ruleId"] == "PIN001"


def test_type_checking_annotation_defers_without_crashing(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        from __future__ import annotations
        from typing import TYPE_CHECKING
        import pytest

        if TYPE_CHECKING:
            from nonexistent_mod import GhostType

        @pytest.fixture
        def ghost_fix() -> GhostType:
            return object()  # type: ignore[return-value]

        @pytest.fixture
        def real_fix() -> int:
            return 7

        def test_deferred(ghost_fix: GhostType, real_fix: int) -> None:
            assert real_fix == 7
        """
    )
    result = pytester.runpytest("--pinout=strict")
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*deferred_to_static=2*"])


def test_simulated_testnodedown_merges_worker_payload() -> None:
    controller_validator = RuntimeValidator(mode="warn")
    fake_config = SimpleNamespace(stash={RUNTIME_VALIDATOR_KEY: controller_validator})

    worker_validator = RuntimeValidator(mode="warn")
    worker_validator.check_consumer_value("tests/test_a.py::test_x", "num", int, "bad")
    worker_validator.deferred_to_static = 3
    worker_validator.record_dynamic_edge("tests/test_a.py::test_x", "dyn_fix")

    fake_node = SimpleNamespace(
        config=fake_config,
        workeroutput={"pinout": worker_validator.to_dict()},
    )
    plugin.pytest_testnodedown(fake_node, error=None)

    assert controller_validator.checked_consumers == 1
    assert controller_validator.deferred_to_static == 3
    assert len(controller_validator.violations) == 1
    assert controller_validator.dynamic_edges == {"tests/test_a.py::test_x": {"dyn_fix"}}


def test_sessionfinish_writes_workeroutput_when_xdist_worker(tmp_path: Path) -> None:
    validator = RuntimeValidator(mode="warn")
    validator.record_dynamic_edge("tests/test_w.py::test_one", "dyn")
    workeroutput: dict[str, object] = {}
    fake_config = SimpleNamespace(
        stash={RUNTIME_VALIDATOR_KEY: validator},
        workeroutput=workeroutput,
        rootpath=tmp_path,
    )
    fake_session = SimpleNamespace(config=fake_config)
    plugin.pytest_sessionfinish(fake_session)  # type: ignore[arg-type]

    assert "pinout" in workeroutput
    assert not (tmp_path / ".pinout_cache" / "dynamic_edges.json").exists()


def test_subprocess_entrypoint_smoke(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        import pytest

        @pytest.fixture
        def answer() -> int:
            return 42

        def test_ok(answer: int) -> None:
            assert answer == 42

        def test_bad(answer: str) -> None:
            assert answer == 42
        """
    )
    result = pytester.runpytest_subprocess("--pinout=strict")
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*PinoutContractError*answer*"])
