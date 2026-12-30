"""Runtime fixture contract validator with O(1) container sampling."""

from __future__ import annotations

import contextlib
import inspect
import itertools
import json
import os
import sys
import tempfile
import types
import typing
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Coroutine,
    Generator,
    Iterator,
    Mapping,
    MutableMapping,
    MutableSequence,
    MutableSet,
    Sequence,
)
from collections.abc import (
    Set as AbstractSet,
)
from pathlib import Path
from typing import Any, ClassVar, Final, Literal, get_args, get_origin, is_typeddict

from pytest_pinout.model import ContractViolation, RuntimeMode

_VALID_MODES: frozenset[str] = frozenset({"off", "warn", "strict"})
_MAX_DEPTH = 16

_YIELD_ORIGINS: frozenset[Any] = frozenset(
    {
        Generator,
        Iterator,
        AsyncGenerator,
        AsyncIterator,
    }
)
_SEQUENCE_ORIGINS: tuple[type[Any], ...] = (Sequence, MutableSequence)
_SET_ORIGINS: tuple[type[Any], ...] = (set, frozenset, AbstractSet, MutableSet)
_MAPPING_ORIGINS: tuple[type[Any], ...] = (dict, Mapping, MutableMapping)


class PinoutContractError(AssertionError):
    """Raised in strict runtime mode when a fixture contract check fails."""

    def __init__(self, message: str, violation: ContractViolation | None = None) -> None:
        super().__init__(message)
        self.violation = violation


def _template_fn() -> None:
    return None


def _format_type(annotation: Any) -> str:
    if annotation is None or annotation is types.NoneType:
        return "None"
    if isinstance(annotation, type):
        return annotation.__qualname__
    if hasattr(annotation, "__name__") and not get_args(annotation):
        return str(annotation.__name__)
    return str(annotation)


def _format_value_type(value: Any) -> str:
    return type(value).__qualname__


def _mismatch(expected_type: Any, value: Any) -> str:
    return f"Expected {_format_type(expected_type)}, got {_format_value_type(value)}"


def _unwrap_callable(func: Any) -> Any:
    """Peel pytest fixture wrappers, bound methods, and `functools.wraps` layers."""
    target = func
    seen: set[int] = set()
    while id(target) not in seen:
        seen.add(id(target))
        if inspect.ismethod(target):
            target = target.__func__
            continue
        get_wrapped = getattr(target, "_get_wrapped_function", None)
        if callable(get_wrapped) and (
            type(target).__name__ == "FixtureFunctionDefinition"
            or hasattr(target, "_fixture_function")
        ):
            try:
                inner = get_wrapped()
            except Exception:
                inner = target
            if inner is not target:
                target = inner
                continue
        fixture_fn = getattr(target, "_fixture_function", None)
        if callable(fixture_fn) and fixture_fn is not target:
            target = fixture_fn
            continue
        unwrapped = inspect.unwrap(target)
        if unwrapped is not target:
            target = unwrapped
            continue
        break
    return target


def unwrap_fixture_return_type(annotation: Any) -> Any:
    """Unwrap generator, iterator, coroutine, and `Annotated` fixture return annotations."""
    current = annotation
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        origin = get_origin(current)
        args = get_args(current)
        if origin is typing.Annotated:
            if not args:
                return Any
            current = args[0]
            continue
        if origin in _YIELD_ORIGINS:
            if not args:
                return Any
            current = args[0]
            continue
        if origin is Coroutine:
            if len(args) >= 3:
                current = args[2]
                continue
            return Any
        if current in _YIELD_ORIGINS or current is Coroutine:
            return Any
        break
    return current


def _resolve_globalns(target: Any) -> dict[str, Any]:
    globalns = getattr(target, "__globals__", None)
    if isinstance(globalns, dict):
        return globalns
    module_name = getattr(target, "__module__", None)
    if isinstance(module_name, str) and module_name in sys.modules:
        return vars(sys.modules[module_name])
    return {}


def _resolve_single_annotation(
    param_name: str,
    raw_annotation: Any,
    globalns: dict[str, Any],
) -> tuple[bool, Any]:
    # Construct a throwaway single-annotation function sharing `target.__globals__`
    # so `typing.get_type_hints` resolves individual annotations without `eval()`.
    probe = types.FunctionType(_template_fn.__code__, globalns, f"_pinout_probe_{param_name}")
    probe.__annotations__ = {param_name: raw_annotation}
    try:
        resolved = typing.get_type_hints(probe, include_extras=True)
    except (NameError, TypeError, AttributeError, ValueError):
        return False, None
    if param_name in resolved:
        return True, resolved[param_name]
    return False, None


def safe_get_type_hints_with_deferred(func: Any) -> tuple[dict[str, Any], int]:
    """Resolve runtime type hints safely, counting annotations deferred to static analysis."""
    target = _unwrap_callable(func)
    if target is None:
        return {}, 0
    try:
        hints = typing.get_type_hints(target, include_extras=True)
    except (NameError, TypeError, AttributeError, ValueError):
        raw_annotations = getattr(target, "__annotations__", None)
        if not isinstance(raw_annotations, Mapping) or not raw_annotations:
            return {}, 0
        globalns = _resolve_globalns(target)
        resolved_hints: dict[str, Any] = {}
        deferred = 0
        for name, raw_ann in raw_annotations.items():
            ok, resolved = _resolve_single_annotation(str(name), raw_ann, globalns)
            if ok:
                resolved_hints[str(name)] = resolved
            else:
                deferred += 1
        return resolved_hints, deferred
    return hints, 0


def safe_get_type_hints(func: Any) -> dict[str, Any]:
    """Return resolved runtime type hints, omitting unresolvable forward references."""
    hints, _ = safe_get_type_hints_with_deferred(func)
    return hints


def _check_with_beartype(value: Any, expected_type: Any) -> tuple[bool, str | None]:
    """Delegate to `beartype.door.is_bearable`, returning `(handled, error)`."""
    try:
        from beartype import door, roar
    except ImportError:
        return False, None
    try:
        ok = door.is_bearable(value, expected_type)
    except (roar.BeartypeException, TypeError):
        return False, None
    if ok:
        return True, None
    return True, _mismatch(expected_type, value)


def _check_sequence_elements(
    value: Sequence[Any],
    item_type: Any,
    sample_size: int,
    label: str,
    depth: int,
) -> str | None:
    length = len(value)
    if length == 0 or sample_size <= 0:
        return None
    limit = min(sample_size, length)
    for idx in range(limit):
        err = _check_value(value[idx], item_type, sample_size, depth)
        if err is not None:
            return f"{label}[{idx}]: {err}"
    if length > limit:
        err = _check_value(value[length - 1], item_type, sample_size, depth)
        if err is not None:
            return f"{label}[-1]: {err}"
    return None


def _check_type_object(value: Any, target: Any, depth: int) -> str | None:
    if not isinstance(value, type):
        return _mismatch(type[target], value)
    if target is Any or target is object or depth > _MAX_DEPTH:
        return None
    origin = get_origin(target)
    args = get_args(target)
    if origin is typing.Annotated and args:
        return _check_type_object(value, args[0], depth + 1)
    if origin in (typing.Union, types.UnionType):
        if any(_check_type_object(value, arm, depth + 1) is None for arm in args):
            return None
        return _mismatch(type[target], value)
    if isinstance(target, typing.TypeVar):
        if target.__constraints__:
            if any(_check_type_object(value, c, depth + 1) is None for c in target.__constraints__):
                return None
            return _mismatch(type[target], value)
        if target.__bound__ is not None:
            return _check_type_object(value, target.__bound__, depth + 1)
        return None
    if isinstance(target, type):
        if getattr(target, "_is_protocol", False) and not getattr(
            target, "_is_runtime_protocol", False
        ):
            return None
        try:
            ok = issubclass(value, target)
        except TypeError:
            return None
        return None if ok else _mismatch(type[target], value)
    return None


def _is_qualifier_name(origin: Any, name: str) -> bool:
    if origin is None:
        return False
    target = getattr(typing, name, None)
    if target is not None and origin is target:
        return True
    return (
        getattr(origin, "__module__", "") == "typing_extensions"
        and getattr(origin, "__name__", "") == name
    )


def _check_typeddict(
    value: Any,
    td_type: Any,
    sample_size: int,
    depth: int,
) -> str | None:
    if not isinstance(value, Mapping):
        return _mismatch(td_type, value)
    try:
        hints = typing.get_type_hints(td_type, include_extras=True)
    except (NameError, TypeError, AttributeError, ValueError):
        hints = dict(getattr(td_type, "__annotations__", {}))
    # Reconcile `__required_keys__` with resolved PEP 655 qualifiers because
    # `from __future__ import annotations` defers `Required`/`NotRequired` past class creation.
    required_keys: set[Any] = set(getattr(td_type, "__required_keys__", frozenset()))
    unwrapped_hints: dict[Any, Any] = {}
    for key, field_type in hints.items():
        f_origin = get_origin(field_type)
        f_args = get_args(field_type)
        if _is_qualifier_name(f_origin, "Required"):
            required_keys.add(key)
            if f_args:
                field_type = f_args[0]
        elif _is_qualifier_name(f_origin, "NotRequired"):
            required_keys.discard(key)
            if f_args:
                field_type = f_args[0]
        unwrapped_hints[key] = field_type
    for key in sorted(required_keys, key=str):
        if key not in value:
            return f"Missing required TypedDict key {key!r} for {_format_type(td_type)}"
    for key, field_type in unwrapped_hints.items():
        if key not in value:
            continue
        err = _check_value(value[key], field_type, sample_size, depth + 1)
        if err is not None:
            return f"{_format_type(td_type)}[{key!r}]: {err}"
    return None


def _check_special_forms(
    value: Any,
    expected_type: Any,
    origin: Any,
    args: tuple[Any, ...],
    sample_size: int,
    depth: int,
) -> tuple[bool, str | None]:
    if origin is typing.Annotated:
        return True, _check_value(value, args[0], sample_size, depth + 1) if args else None
    if origin in (Final, ClassVar):
        return True, _check_value(value, args[0], sample_size, depth + 1) if args else None
    if origin in (typing.Union, types.UnionType):
        if any(_check_value(value, arm, sample_size, depth + 1) is None for arm in args):
            return True, None
        return True, _mismatch(expected_type, value)
    if origin is typing.Literal:
        if any(type(value) is type(lit) and value == lit for lit in args):
            return True, None
        return True, _mismatch(expected_type, value)
    if isinstance(expected_type, typing.TypeVar):
        if expected_type.__constraints__:
            if any(
                _check_value(value, c, sample_size, depth + 1) is None
                for c in expected_type.__constraints__
            ):
                return True, None
            return True, _mismatch(expected_type, value)
        if expected_type.__bound__ is not None:
            return True, _check_value(value, expected_type.__bound__, sample_size, depth + 1)
        return True, None
    if hasattr(expected_type, "__supertype__"):
        return True, _check_value(value, expected_type.__supertype__, sample_size, depth + 1)
    if origin is Callable or expected_type is Callable or expected_type is typing.Callable:
        return True, None if callable(value) else _mismatch(expected_type, value)
    if origin is type or expected_type is type:
        if not args:
            return True, None if isinstance(value, type) else _mismatch(expected_type, value)
        return True, _check_type_object(value, args[0], depth + 1)
    return False, None


def _check_containers(
    value: Any,
    expected_type: Any,
    origin: Any,
    args: tuple[Any, ...],
    sample_size: int,
    depth: int,
) -> tuple[bool, str | None]:
    if expected_type is tuple or expected_type is typing.Tuple:  # noqa: UP006
        return True, None if isinstance(value, tuple) else _mismatch(expected_type, value)
    if origin is tuple:
        if not isinstance(value, tuple):
            return True, _mismatch(expected_type, value)
        if args in ((), ((),)):
            if len(value) == 0:
                return True, None
            return True, f"Expected empty tuple, got tuple of length {len(value)}"
        if len(args) == 2 and args[1] is Ellipsis:
            return True, _check_sequence_elements(value, args[0], sample_size, "tuple", depth + 1)
        if len(value) != len(args):
            return True, f"Expected tuple of length {len(args)}, got length {len(value)}"
        for idx, (item, arm) in enumerate(zip(value, args, strict=True)):
            err = _check_value(item, arm, sample_size, depth + 1)
            if err is not None:
                return True, f"tuple[{idx}]: {err}"
        return True, None
    if origin is list:
        if not isinstance(value, list):
            return True, _mismatch(expected_type, value)
        if not args:
            return True, None
        return True, _check_sequence_elements(value, args[0], sample_size, "list", depth + 1)
    if origin in _SEQUENCE_ORIGINS:
        if not isinstance(value, origin):
            return True, _mismatch(expected_type, value)
        if not args:
            return True, None
        if isinstance(value, (str, bytes, bytearray)):
            return True, _mismatch(expected_type, value)
        return True, _check_sequence_elements(
            value, args[0], sample_size, origin.__name__, depth + 1
        )
    if origin in _SET_ORIGINS:
        if not isinstance(value, origin):
            return True, _mismatch(expected_type, value)
        if args and sample_size > 0:
            for idx, item in enumerate(itertools.islice(iter(value), sample_size)):
                err = _check_value(item, args[0], sample_size, depth + 1)
                if err is not None:
                    return True, f"{origin.__name__}[{idx}]: {err}"
        return True, None
    if origin in _MAPPING_ORIGINS:
        if not isinstance(value, origin):
            return True, _mismatch(expected_type, value)
        if len(args) == 2 and sample_size > 0:
            for key, val in itertools.islice(value.items(), sample_size):
                k_err = _check_value(key, args[0], sample_size, depth + 1)
                if k_err is not None:
                    return True, f"{origin.__name__} key {key!r}: {k_err}"
                v_err = _check_value(val, args[1], sample_size, depth + 1)
                if v_err is not None:
                    return True, f"{origin.__name__}[{key!r}]: {v_err}"
        return True, None
    return False, None


def _check_value(value: Any, expected_type: Any, sample_size: int, depth: int) -> str | None:
    if depth > _MAX_DEPTH:
        return None
    if expected_type is Any or expected_type is object or expected_type in (Final, ClassVar):
        return None
    if expected_type is None or expected_type is types.NoneType:
        return None if value is None else _mismatch(expected_type, value)
    if isinstance(expected_type, (str, typing.ForwardRef)):
        return None

    origin = get_origin(expected_type)
    args = get_args(expected_type)

    handled, err = _check_special_forms(value, expected_type, origin, args, sample_size, depth)
    if handled:
        return err

    handled, err = _check_containers(value, expected_type, origin, args, sample_size, depth)
    if handled:
        return err

    if is_typeddict(expected_type):
        return _check_typeddict(value, expected_type, sample_size, depth)

    if isinstance(expected_type, type):
        if getattr(expected_type, "_is_protocol", False):
            if expected_type is typing.Protocol or not getattr(
                expected_type, "_is_runtime_protocol", False
            ):
                return None
            try:
                ok = isinstance(value, expected_type)
            except TypeError:
                return None
            return None if ok else _mismatch(expected_type, value)
        # Follow PEP 484 numeric tower and Python's subclass hierarchy:
        # `bool` subclasses `int` (accepted for `int`, rejected when `bool` is expected),
        # and `int` is accepted where `float` is expected.
        if expected_type is float:
            return None if isinstance(value, (int, float)) else _mismatch(expected_type, value)
        try:
            ok = isinstance(value, expected_type)
        except TypeError:
            return None
        return None if ok else _mismatch(expected_type, value)

    return None


def check_value_against_type(
    value: Any,
    expected_type: Any,
    sample_size: int = 5,
    use_beartype: bool = False,
) -> str | None:
    """Validate ``value`` against ``expected_type`` and return an error message or ``None``.

    Semantics follow Python's subclass hierarchy and PEP 484 numeric compatibility:
    ``bool`` is accepted for ``int`` (while ``int`` is rejected for ``bool``), and
    ``int`` is accepted for ``float``. Non-``@runtime_checkable`` ``Protocol`` types
    and unresolved forward references return ``None`` rather than raising.
    """
    if use_beartype:
        handled, err = _check_with_beartype(value, expected_type)
        if handled:
            return err
    return _check_value(value, expected_type, sample_size, 0)


def _source_location(func: Any | None, fallback_nodeid: str) -> tuple[Path, int]:
    if func is not None:
        target = _unwrap_callable(func)
        try:
            source_file = inspect.getsourcefile(target) or inspect.getfile(target)
            _, lineno = inspect.getsourcelines(target)
            return Path(source_file), lineno
        except (TypeError, OSError):
            pass
    file_part = fallback_nodeid.split("::", 1)[0] or "<unknown>"
    return Path(file_part), 1


class RuntimeValidator:
    """Collects runtime contract checks, violations, and dynamic fixture edges."""

    def __init__(
        self,
        mode: RuntimeMode = "off",
        sample_size: int = 5,
        use_beartype: bool = False,
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(
                f"Invalid runtime mode {mode!r}; expected one of {sorted(_VALID_MODES)}"
            )
        if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 0:
            raise ValueError(f"Invalid sample_size {sample_size!r}; expected non-negative int")
        self.mode: RuntimeMode = mode
        self.sample_size: int = sample_size
        self.use_beartype: bool = use_beartype
        self.violations: list[ContractViolation] = []
        self.checked_providers: int = 0
        self.checked_consumers: int = 0
        self.deferred_to_static: int = 0
        self.dynamic_edges: dict[str, set[str]] = {}

    @property
    def enabled(self) -> bool:
        """Return ``True`` when runtime validation is active (``warn`` or ``strict``)."""
        return self.mode != "off"

    def _record_violation(self, violation: ContractViolation) -> ContractViolation:
        self.violations.append(violation)
        if self.mode == "strict":
            raise PinoutContractError(violation.message, violation=violation)
        return violation

    def check_provider_value(
        self,
        fixture_name: str,
        fixture_func: Any,
        expected_type: Any,
        actual_value: Any,
        nodeid: str,
    ) -> ContractViolation | None:
        """Validate a fixture's produced value against its declared return type."""
        if not self.enabled:
            return None
        self.checked_providers += 1
        mismatch = check_value_against_type(
            actual_value,
            expected_type,
            sample_size=self.sample_size,
            use_beartype=self.use_beartype,
        )
        if mismatch is None:
            return None
        file_path, lineno = _source_location(fixture_func, nodeid)
        severity: Literal["error", "warning"] = "error" if self.mode == "strict" else "warning"
        type_label = _format_type(expected_type)
        violation = ContractViolation(
            code="PIN001",
            severity=severity,
            file=file_path,
            lineno=lineno,
            message=(
                f"Fixture '{fixture_name}' returned incompatible runtime value for "
                f"{type_label}: {mismatch}"
            ),
            provider_ref=f"{file_path}:{lineno}",
            consumer_ref=nodeid,
            remediation=(
                f"Return a value matching {type_label} from fixture '{fixture_name}' "
                "or update its return annotation."
            ),
        )
        return self._record_violation(violation)

    def check_consumer_value(
        self,
        nodeid: str,
        param_name: str,
        expected_type: Any,
        actual_value: Any,
        consumer_func: Any | None = None,
    ) -> ContractViolation | None:
        """Validate a fixture argument injected into a test or consumer parameter."""
        if not self.enabled:
            return None
        self.checked_consumers += 1
        mismatch = check_value_against_type(
            actual_value,
            expected_type,
            sample_size=self.sample_size,
            use_beartype=self.use_beartype,
        )
        if mismatch is None:
            return None
        file_path, lineno = _source_location(consumer_func, nodeid)
        severity: Literal["error", "warning"] = "error" if self.mode == "strict" else "warning"
        type_label = _format_type(expected_type)
        violation = ContractViolation(
            code="PIN001",
            severity=severity,
            file=file_path,
            lineno=lineno,
            message=(
                f"Consumer '{nodeid}' parameter '{param_name}' received incompatible runtime "
                f"value for {type_label}: {mismatch}"
            ),
            consumer_ref=nodeid,
            remediation=(
                f"Ensure fixture '{param_name}' provides a value matching {type_label} "
                f"or update the annotation on '{param_name}'."
            ),
        )
        return self._record_violation(violation)

    def record_dynamic_edge(self, nodeid: str, fixture_name: str) -> None:
        """Record a runtime ``request.getfixturevalue`` edge."""
        self.dynamic_edges.setdefault(nodeid, set()).add(fixture_name)

    def to_dict(self) -> dict[str, Any]:
        """Serialize counts, violations, and dynamic edges using JSON-safe primitives."""
        return {
            "checked_providers": self.checked_providers,
            "checked_consumers": self.checked_consumers,
            "deferred_to_static": self.deferred_to_static,
            "violations": [
                {
                    "code": v.code,
                    "severity": v.severity,
                    "file": str(v.file),
                    "lineno": v.lineno,
                    "message": v.message,
                    "provider_ref": v.provider_ref,
                    "remediation": v.remediation,
                    "consumer_ref": v.consumer_ref,
                }
                for v in self.violations
            ],
            "dynamic_edges": {
                nodeid: sorted(fixtures) for nodeid, fixtures in sorted(self.dynamic_edges.items())
            },
        }

    def merge_worker_data(self, data: dict[str, Any]) -> None:
        """Merge a serialized worker payload produced by :meth:`to_dict`."""
        self.checked_providers += int(data.get("checked_providers", 0))
        self.checked_consumers += int(data.get("checked_consumers", 0))
        self.deferred_to_static += int(data.get("deferred_to_static", 0))
        for raw in data.get("violations", []):
            severity: Literal["error", "warning"] = (
                "error" if raw.get("severity") == "error" else "warning"
            )
            self.violations.append(
                ContractViolation(
                    code=str(raw["code"]),
                    severity=severity,
                    file=Path(str(raw["file"])),
                    lineno=int(raw["lineno"]),
                    message=str(raw["message"]),
                    provider_ref=raw.get("provider_ref"),
                    remediation=raw.get("remediation"),
                    consumer_ref=raw.get("consumer_ref"),
                )
            )
        for nodeid, fixtures in data.get("dynamic_edges", {}).items():
            self.dynamic_edges.setdefault(str(nodeid), set()).update(str(f) for f in fixtures)

    def persist_dynamic_edges(self, root: Path) -> Path:
        """Merge recorded dynamic edges into ``.pinout_cache/dynamic_edges.json`` atomically."""
        cache_dir = root / ".pinout_cache"
        cache_path = cache_dir / "dynamic_edges.json"
        merged: dict[str, set[str]] = {}

        if cache_path.is_file():
            try:
                existing = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                existing = {}
            if isinstance(existing, dict):
                for nodeid, fixtures in existing.items():
                    if isinstance(nodeid, str) and isinstance(fixtures, list):
                        merged.setdefault(nodeid, set()).update(
                            f for f in fixtures if isinstance(f, str)
                        )

        for nodeid, fixtures in self.dynamic_edges.items():
            merged.setdefault(nodeid, set()).update(fixtures)

        payload = {nodeid: sorted(fixtures) for nodeid, fixtures in sorted(merged.items())}
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=cache_dir,
                delete=False,
                suffix=".tmp",
            ) as tmp_file:
                json.dump(payload, tmp_file, indent=2)
                tmp_file.write("\n")
                tmp_path = tmp_file.name
            os.replace(tmp_path, cache_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)
        return cache_path
