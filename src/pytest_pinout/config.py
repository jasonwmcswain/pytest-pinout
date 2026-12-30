"""Configuration loader and boundary policy matcher for pytest-pinout."""

from __future__ import annotations

import fnmatch
import sys
from pathlib import Path
from typing import Any, cast

from pytest_pinout.model import (
    BoundaryPolicy,
    PinoutConfig,
    PolicyLevel,
    RuntimeMode,
    TypeChecker,
    Visibility,
)

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # ty: ignore[import-not-found]

_TYPE_CHECKERS: tuple[TypeChecker, ...] = ("auto", "pyright", "mypy", "fast-ast")
_POLICY_LEVELS: tuple[PolicyLevel, ...] = ("off", "warn", "error")
_RUNTIME_MODES: tuple[RuntimeMode, ...] = ("off", "warn", "strict")
_VISIBILITIES: tuple[Visibility, ...] = ("public", "subtree", "local", "deprecated")
_GLOB_CHARS = frozenset("*?[")


def _validate_choice(value: Any, allowed: tuple[str, ...], field_name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"Invalid value {value!r} for {field_name}; expected one of {allowed}")
    return value


def _validate_bool(value: Any, default: bool, field_name: str) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"Invalid value {value!r} for {field_name}; expected bool")
    return value


def _parse_str_tuple(value: Any, default: tuple[str, ...], field_name: str) -> tuple[str, ...]:
    if value is None:
        return default
    if isinstance(value, str):
        return tuple(value.split())
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return tuple(value)
    raise ValueError(f"Invalid value {value!r} for {field_name}; expected string or list of str")


def _parse_boundaries(raw_boundaries: Any) -> tuple[BoundaryPolicy, ...]:
    if raw_boundaries is None:
        return ()
    if not isinstance(raw_boundaries, list):
        raise ValueError("Invalid [tool.pinout.boundaries]; expected a list of tables")
    policies: list[BoundaryPolicy] = []
    for entry in raw_boundaries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError("Each [[tool.pinout.boundaries]] entry must define a string 'path'")
        raw_path = entry["path"]
        normalized_path = raw_path.strip().replace("\\", "/")
        if not normalized_path or normalized_path.strip("/") == "":
            raise ValueError(
                "Each [[tool.pinout.boundaries]] 'path' must be a non-empty relative path"
            )
        raw_vis = entry.get("default_visibility")
        vis = (
            cast(Visibility, _validate_choice(raw_vis, _VISIBILITIES, "default_visibility"))
            if raw_vis is not None
            else None
        )
        raw_req = entry.get("require_fixture_annotations")
        req = (
            cast(
                PolicyLevel,
                _validate_choice(raw_req, _POLICY_LEVELS, "require_fixture_annotations"),
            )
            if raw_req is not None
            else None
        )
        policies.append(
            BoundaryPolicy(
                path=entry["path"],
                default_visibility=vis,
                require_fixture_annotations=req,
            )
        )
    return tuple(policies)


def load_config(root: Path, pyproject_path: Path | None = None) -> PinoutConfig:
    """Load pinout configuration from ``pyproject.toml``, falling back to defaults."""
    path = pyproject_path if pyproject_path is not None else root / "pyproject.toml"
    if not path.is_file():
        return PinoutConfig()

    with path.open("rb") as handle:
        data = tomllib.load(handle)

    tool = data.get("tool", {})
    if not isinstance(tool, dict):
        return PinoutConfig()
    pinout_cfg = tool.get("pinout", {})
    if not isinstance(pinout_cfg, dict):
        pinout_cfg = {}
    pytest_cfg = tool.get("pytest", {})
    ini_cfg = pytest_cfg.get("ini_options", {}) if isinstance(pytest_cfg, dict) else {}
    if not isinstance(ini_cfg, dict):
        ini_cfg = {}

    type_checker = cast(
        TypeChecker,
        _validate_choice(pinout_cfg.get("type_checker", "auto"), _TYPE_CHECKERS, "type_checker"),
    )
    require_fixture_annotations = cast(
        PolicyLevel,
        _validate_choice(
            pinout_cfg.get("require_fixture_annotations", "warn"),
            _POLICY_LEVELS,
            "require_fixture_annotations",
        ),
    )
    require_test_param_annotations = cast(
        PolicyLevel,
        _validate_choice(
            pinout_cfg.get("require_test_param_annotations", "off"),
            _POLICY_LEVELS,
            "require_test_param_annotations",
        ),
    )
    runtime_mode = cast(
        RuntimeMode,
        _validate_choice(
            ini_cfg.get("pinout_runtime_mode", "off"),
            _RUNTIME_MODES,
            "pinout_runtime_mode",
        ),
    )
    runtime_sample_size = ini_cfg.get("pinout_runtime_sample_size", 5)
    if isinstance(runtime_sample_size, bool) or not isinstance(runtime_sample_size, int):
        raise ValueError(
            f"Invalid value {runtime_sample_size!r} for pinout_runtime_sample_size; expected int"
        )
    if runtime_sample_size < 1:
        raise ValueError(
            f"Invalid value {runtime_sample_size!r} for pinout_runtime_sample_size; expected >= 1"
        )

    return PinoutConfig(
        type_checker=type_checker,
        strict_shadowing=_validate_bool(
            pinout_cfg.get("strict_shadowing"), True, "strict_shadowing"
        ),
        enforce_liskov_overrides=_validate_bool(
            pinout_cfg.get("enforce_liskov_overrides"), True, "enforce_liskov_overrides"
        ),
        require_fixture_annotations=require_fixture_annotations,
        require_test_param_annotations=require_test_param_annotations,
        fail_on_unused=_validate_bool(pinout_cfg.get("fail_on_unused"), False, "fail_on_unused"),
        runtime_mode=runtime_mode,
        runtime_sample_size=runtime_sample_size,
        use_beartype=_validate_bool(
            ini_cfg.get("pinout_use_beartype"), False, "pinout_use_beartype"
        ),
        testpaths=_parse_str_tuple(ini_cfg.get("testpaths"), (), "testpaths"),
        python_files=_parse_str_tuple(
            ini_cfg.get("python_files"), ("test_*.py", "*_test.py"), "python_files"
        ),
        boundaries=_parse_boundaries(pinout_cfg.get("boundaries")),
    )


def match_boundary(file_path: Path, root: Path, config: PinoutConfig) -> BoundaryPolicy | None:
    """Return the first matching ``BoundaryPolicy`` for ``file_path``, or ``None``."""
    root_resolved = root.resolve()
    candidate = file_path.resolve() if file_path.is_absolute() else (root_resolved / file_path)
    candidate = candidate.resolve()
    try:
        rel = candidate.relative_to(root_resolved).as_posix()
    except ValueError:
        return None

    for policy in config.boundaries:
        pattern = policy.path.replace("\\", "/")
        if pattern.startswith("./") and len(pattern) > 2:
            pattern = pattern[2:]
        if any(ch in pattern for ch in _GLOB_CHARS):
            if fnmatch.fnmatchcase(rel, pattern):
                return policy
            if "/**/" in pattern and fnmatch.fnmatchcase(rel, pattern.replace("/**/", "/")):
                return policy
            continue

        is_dir_only = pattern.endswith("/")
        prefix = pattern.rstrip("/")
        if prefix == ".":
            return policy
        if not prefix:
            continue
        if (not is_dir_only and rel == prefix) or rel.startswith(prefix + "/"):
            return policy

    return None


__all__ = ["load_config", "match_boundary"]
