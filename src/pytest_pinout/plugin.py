"""pytest11 plugin integrating runtime fixture contract verification."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, cast

import pytest

from pytest_pinout.auditor import AuditResult
from pytest_pinout.model import RuntimeMode
from pytest_pinout.reporters import _rel_path_str, format_json, format_sarif
from pytest_pinout.runtime import (
    RuntimeValidator,
    safe_get_type_hints_with_deferred,
    unwrap_fixture_return_type,
)

RUNTIME_VALIDATOR_KEY = pytest.StashKey[RuntimeValidator]()
_PATCHED_KEY = pytest.StashKey[bool]()
_VALID_MODES: frozenset[str] = frozenset({"off", "warn", "strict"})

_PATCH_LOCK = threading.Lock()
_PATCH_DEPTH = 0
_ORIG_GETFIXTUREVALUE: Callable[[pytest.FixtureRequest, str], Any] | None = None


def _is_internal_caller() -> bool:
    """Return True when ``getfixturevalue`` is called by pytest/pluggy internals."""
    try:
        caller_name = sys._getframe(2).f_globals.get("__name__", "")
    except (AttributeError, ValueError):
        return False
    if not isinstance(caller_name, str):
        return False
    return caller_name.startswith(("_pytest.", "pluggy."))


def _install_getfixturevalue_wrapper(config: pytest.Config) -> None:
    global _PATCH_DEPTH, _ORIG_GETFIXTUREVALUE
    with _PATCH_LOCK:
        if config.stash.get(_PATCHED_KEY, False):
            return
        if _PATCH_DEPTH == 0:
            orig = pytest.FixtureRequest.getfixturevalue
            _ORIG_GETFIXTUREVALUE = orig

            def _pinout_getfixturevalue(self: pytest.FixtureRequest, argname: str) -> Any:
                is_internal = _is_internal_caller()
                value = orig(self, argname)
                if not is_internal:
                    node = getattr(self, "node", None)
                    active_config = getattr(node, "config", None) or getattr(self, "config", None)
                    if active_config is not None:
                        validator = active_config.stash.get(RUNTIME_VALIDATOR_KEY, None)
                        if validator is not None and validator.enabled:
                            raw_nodeid = getattr(node, "nodeid", None)
                            if isinstance(raw_nodeid, str) and raw_nodeid:
                                nodeid = raw_nodeid
                            else:
                                fixturename = getattr(self, "fixturename", None)
                                nodeid = f"<session:{fixturename}>" if fixturename else "<session>"
                            validator.record_dynamic_edge(nodeid, argname)
                return value

            setattr(pytest.FixtureRequest, "getfixturevalue", _pinout_getfixturevalue)  # noqa: B010
        _PATCH_DEPTH += 1
        config.stash[_PATCHED_KEY] = True


def _restore_getfixturevalue_wrapper(config: pytest.Config) -> None:
    global _PATCH_DEPTH, _ORIG_GETFIXTUREVALUE
    with _PATCH_LOCK:
        if not config.stash.get(_PATCHED_KEY, False):
            return
        config.stash[_PATCHED_KEY] = False
        _PATCH_DEPTH = max(_PATCH_DEPTH - 1, 0)
        if _PATCH_DEPTH == 0 and _ORIG_GETFIXTUREVALUE is not None:
            setattr(pytest.FixtureRequest, "getfixturevalue", _ORIG_GETFIXTUREVALUE)  # noqa: B010
            _ORIG_GETFIXTUREVALUE = None


def _resolve_runtime_mode(config: pytest.Config) -> RuntimeMode:
    cli_mode = config.getoption("pinout", default=None)
    if cli_mode is not None:
        raw_mode = str(cli_mode).strip().lower()
    else:
        ini_val = config.getini("pinout_runtime_mode")
        raw_mode = str(ini_val if ini_val is not None else "off").strip().lower() or "off"
    if raw_mode not in _VALID_MODES:
        raise pytest.UsageError(
            f"Invalid pinout runtime mode {raw_mode!r}; expected one of 'off', 'warn', 'strict'."
        )
    return cast(RuntimeMode, raw_mode)


def _resolve_sample_size(config: pytest.Config) -> int:
    cli_sample = config.getoption("pinout_sample_size", default=None)
    if cli_sample is not None:
        sample_size = int(cli_sample)
    else:
        raw_ini = config.getini("pinout_runtime_sample_size")
        raw_str = str(raw_ini if raw_ini is not None else "5").strip() or "5"
        try:
            sample_size = int(raw_str)
        except ValueError as exc:
            raise pytest.UsageError(
                f"Invalid pinout_runtime_sample_size {raw_ini!r}; expected a non-negative integer."
            ) from exc
    if sample_size < 0:
        raise pytest.UsageError(
            f"Invalid pinout sample size {sample_size}; expected a non-negative integer."
        )
    return sample_size


def _runtime_audit_result(validator: RuntimeValidator) -> AuditResult:
    return AuditResult(
        violations=list(validator.violations),
        indexed_conftests=0,
        indexed_fixtures=validator.checked_providers,
        indexed_tests=validator.checked_consumers,
        backend_used="runtime-beartype" if validator.use_beartype else "runtime",
        typecheck_seconds=0.0,
        total_seconds=0.0,
    )


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register pytest-pinout CLI options and INI settings."""
    group = parser.getgroup("pinout", "pytest-pinout fixture contract verification")
    group.addoption(
        "--pinout",
        action="store",
        nargs="?",
        const="strict",
        default=None,
        choices=["off", "warn", "strict"],
        help="Enable runtime fixture contract verification (bare --pinout uses 'strict').",
    )
    group.addoption(
        "--pinout-sample-size",
        action="store",
        type=int,
        default=None,
        help="Number of container elements to sample per runtime check (O(1) bounded).",
    )
    group.addoption(
        "--pinout-beartype",
        action="store_true",
        default=False,
        help="Delegate runtime type checks to beartype when installed.",
    )
    group.addoption(
        "--pinout-json",
        action="store",
        default=None,
        help="Write runtime contract diagnostics to a versioned JSON file.",
    )
    group.addoption(
        "--pinout-sarif",
        action="store",
        default=None,
        help="Write runtime contract diagnostics to a SARIF v2.1.0 file.",
    )

    parser.addini(
        "pinout_runtime_mode",
        help="Default runtime verification mode: off, warn, or strict.",
        default="off",
    )
    parser.addini(
        "pinout_runtime_sample_size",
        help="Default O(1) container sample size for runtime contract checks.",
        default="5",
    )
    parser.addini(
        "pinout_use_beartype",
        help="Delegate runtime checks to beartype when installed.",
        type="bool",
        default=False,
    )


def pytest_configure(config: pytest.Config) -> None:
    """Initialize the per-session :class:`RuntimeValidator` and dynamic edge hook."""
    mode = _resolve_runtime_mode(config)
    sample_size = _resolve_sample_size(config)
    use_beartype = bool(config.getoption("pinout_beartype", default=False)) or bool(
        config.getini("pinout_use_beartype")
    )
    validator = RuntimeValidator(
        mode=mode,
        sample_size=sample_size,
        use_beartype=use_beartype,
    )
    config.stash[RUNTIME_VALIDATOR_KEY] = validator
    if validator.enabled:
        _install_getfixturevalue_wrapper(config)


def pytest_unconfigure(config: pytest.Config) -> None:
    """Restore ``FixtureRequest.getfixturevalue`` when this config installed the wrapper."""
    _restore_getfixturevalue_wrapper(config)


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(
    fixturedef: pytest.FixtureDef[Any],
    request: pytest.FixtureRequest,
) -> Generator[None, object, object]:
    """Validate produced fixture values against their declared return annotations."""
    result = yield
    validator = request.node.config.stash.get(RUNTIME_VALIDATOR_KEY, None)
    if validator is None or not validator.enabled:
        return result

    func = fixturedef.func
    hints, deferred = safe_get_type_hints_with_deferred(func)
    validator.deferred_to_static += deferred
    if "return" in hints:
        expected_type = unwrap_fixture_return_type(hints["return"])
        raw_nodeid = getattr(request.node, "nodeid", "")
        nodeid = raw_nodeid if raw_nodeid else f"<fixture:{fixturedef.argname}>"
        validator.check_provider_value(
            fixturedef.argname,
            func,
            expected_type,
            result,
            nodeid,
        )
    return result


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> Generator[None, object, object]:
    """Validate injected fixture values against test parameter annotations."""
    validator = pyfuncitem.config.stash.get(RUNTIME_VALIDATOR_KEY, None)
    if validator is not None and validator.enabled:
        func = pyfuncitem.obj
        hints, deferred = safe_get_type_hints_with_deferred(func)
        validator.deferred_to_static += deferred
        for param_name, injected_value in pyfuncitem.funcargs.items():
            if param_name in hints:
                validator.check_consumer_value(
                    pyfuncitem.nodeid,
                    param_name,
                    hints[param_name],
                    injected_value,
                    consumer_func=func,
                )
    return (yield)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: Any, error: Any) -> None:
    """Merge runtime stats, violations, and dynamic edges from an xdist worker."""
    del error
    workeroutput = getattr(node, "workeroutput", None)
    if not isinstance(workeroutput, dict):
        return
    payload = workeroutput.get("pinout")
    if not isinstance(payload, dict):
        return
    config = getattr(node, "config", None)
    if config is None:
        gateway = getattr(node, "gateway", None)
        config = getattr(gateway, "config", None)
    if config is None:
        return
    validator = config.stash.get(RUNTIME_VALIDATOR_KEY, None)
    if validator is None or not validator.enabled:
        return
    validator.merge_worker_data(payload)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Serialize xdist worker payloads or persist dynamic edges and write reports."""
    config = session.config
    validator = config.stash.get(RUNTIME_VALIDATOR_KEY, None)
    if validator is None or not validator.enabled:
        return

    if hasattr(config, "workeroutput"):
        config.workeroutput["pinout"] = validator.to_dict()
        return

    if validator.dynamic_edges:
        validator.persist_dynamic_edges(config.rootpath)

    json_out = config.getoption("pinout_json", default=None)
    if json_out:
        out_path = Path(str(json_out))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            format_json(_runtime_audit_result(validator), config.rootpath),
            encoding="utf-8",
        )

    sarif_out = config.getoption("pinout_sarif", default=None)
    if sarif_out:
        out_path = Path(str(sarif_out))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            format_sarif(validator.violations, config.rootpath),
            encoding="utf-8",
        )


def pytest_terminal_summary(
    terminalreporter: Any,
    exitstatus: Any,
    config: pytest.Config,
) -> None:
    """Print a concise summary of runtime contract verification results."""
    del exitstatus
    if hasattr(config, "workeroutput"):
        return
    validator = config.stash.get(RUNTIME_VALIDATOR_KEY, None)
    if validator is None or not validator.enabled:
        return

    dynamic_count = sum(len(names) for names in validator.dynamic_edges.values())
    terminalreporter.section("pytest-pinout runtime summary")
    terminalreporter.write_line(
        f"mode={validator.mode} "
        f"checked_providers={validator.checked_providers} "
        f"checked_consumers={validator.checked_consumers} "
        f"deferred_to_static={validator.deferred_to_static} "
        f"dynamic_edges={dynamic_count} "
        f"violations={len(validator.violations)}"
    )
    for v in validator.violations:
        rel_file = _rel_path_str(v.file, config.rootpath)
        terminalreporter.write_line(f"  {v.code} [{v.severity}] {rel_file}:{v.lineno}: {v.message}")


__all__ = [
    "RUNTIME_VALIDATOR_KEY",
    "pytest_addoption",
    "pytest_configure",
    "pytest_fixture_setup",
    "pytest_pyfunc_call",
    "pytest_sessionfinish",
    "pytest_terminal_summary",
    "pytest_testnodedown",
    "pytest_unconfigure",
]
