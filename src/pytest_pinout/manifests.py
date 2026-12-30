"""Built-in and third-party plugin fixture manifests with pytest11 introspection."""

from __future__ import annotations

import ast
import importlib.metadata
import inspect
import json
import logging
from pathlib import Path
from typing import Any, cast, get_origin

from pytest_pinout.model import FixturePin, ScopeName, Visibility

_LOGGER = logging.getLogger(__name__)
_SCHEMA_VERSION = 1
_CACHE_REL_PATH = Path(".pinout_cache") / "plugin_manifests.json"
_VALID_SCOPES: frozenset[str] = frozenset({"function", "class", "module", "package", "session"})
_VALID_VISIBILITIES: frozenset[str] = frozenset({"public", "subtree", "local", "deprecated"})


def _builtin_pin(name: str, scope: ScopeName, return_annotation: str) -> FixturePin:
    return FixturePin(
        name=name,
        func_name=name,
        file=Path("<pytest-builtin>"),
        lineno=0,
        scope=scope,
        return_annotation=return_annotation,
        is_generator=False,
        is_async=False,
        autouse=False,
        visibility="public",
        visibility_explicit=True,
        is_builtin=True,
        plugin_name="pytest",
    )


def _plugin_pin(
    name: str,
    scope: ScopeName,
    return_annotation: str,
    plugin_name: str,
) -> FixturePin:
    return FixturePin(
        name=name,
        func_name=name,
        file=Path(f"<plugin:{plugin_name}>"),
        lineno=0,
        scope=scope,
        return_annotation=return_annotation,
        is_generator=False,
        is_async=False,
        autouse=False,
        visibility="public",
        visibility_explicit=True,
        is_builtin=False,
        plugin_name=plugin_name,
    )


def is_bundled_plugin_fallback(pin: FixturePin) -> bool:
    """Return True for synthetic bundled fallback plugin fixtures (``<plugin:...>``)."""
    return (
        not pin.is_builtin and pin.plugin_name is not None and str(pin.file).startswith("<plugin:")
    )


BUILTIN_FIXTURES: dict[str, FixturePin] = {
    "request": _builtin_pin("request", "function", "pytest.FixtureRequest"),
    "tmp_path": _builtin_pin("tmp_path", "function", "pathlib.Path"),
    "tmp_path_factory": _builtin_pin("tmp_path_factory", "session", "pytest.TempPathFactory"),
    "tmpdir": _builtin_pin("tmpdir", "function", "Any"),
    "tmpdir_factory": _builtin_pin("tmpdir_factory", "session", "pytest.TempdirFactory"),
    "monkeypatch": _builtin_pin("monkeypatch", "function", "pytest.MonkeyPatch"),
    "caplog": _builtin_pin("caplog", "function", "pytest.LogCaptureFixture"),
    "capsys": _builtin_pin("capsys", "function", "pytest.CaptureFixture[str]"),
    "capsysbinary": _builtin_pin("capsysbinary", "function", "pytest.CaptureFixture[bytes]"),
    "capfd": _builtin_pin("capfd", "function", "pytest.CaptureFixture[str]"),
    "capfdbinary": _builtin_pin("capfdbinary", "function", "pytest.CaptureFixture[bytes]"),
    "capteesys": _builtin_pin("capteesys", "function", "pytest.CaptureFixture[str]"),
    "pytestconfig": _builtin_pin("pytestconfig", "session", "pytest.Config"),
    "cache": _builtin_pin("cache", "function", "pytest.Cache"),
    "record_property": _builtin_pin("record_property", "function", "Callable[[str, object], None]"),
    "record_xml_attribute": _builtin_pin(
        "record_xml_attribute", "function", "Callable[[str, object], None]"
    ),
    "record_testsuite_property": _builtin_pin(
        "record_testsuite_property", "session", "Callable[[str, object], None]"
    ),
    "recwarn": _builtin_pin("recwarn", "function", "pytest.WarningsRecorder"),
    "doctest_namespace": _builtin_pin("doctest_namespace", "session", "dict[str, Any]"),
    "pytester": _builtin_pin("pytester", "function", "pytest.Pytester"),
    "testdir": _builtin_pin("testdir", "function", "pytest.Testdir"),
    "subtests": _builtin_pin("subtests", "function", "pytest.Subtests"),
}


KNOWN_PLUGIN_FIXTURES: dict[str, FixturePin] = {
    # pytest-mock
    "mocker": _plugin_pin("mocker", "function", "Any", "pytest-mock"),
    "class_mocker": _plugin_pin("class_mocker", "class", "Any", "pytest-mock"),
    "module_mocker": _plugin_pin("module_mocker", "module", "Any", "pytest-mock"),
    "package_mocker": _plugin_pin("package_mocker", "package", "Any", "pytest-mock"),
    "session_mocker": _plugin_pin("session_mocker", "session", "Any", "pytest-mock"),
    # pytest-django
    "client": _plugin_pin("client", "function", "Any", "pytest-django"),
    "async_client": _plugin_pin("async_client", "function", "Any", "pytest-django"),
    "admin_client": _plugin_pin("admin_client", "function", "Any", "pytest-django"),
    "admin_user": _plugin_pin("admin_user", "function", "Any", "pytest-django"),
    "django_user_model": _plugin_pin("django_user_model", "function", "Any", "pytest-django"),
    "django_username_field": _plugin_pin(
        "django_username_field", "function", "str", "pytest-django"
    ),
    "rf": _plugin_pin("rf", "function", "Any", "pytest-django"),
    "async_rf": _plugin_pin("async_rf", "function", "Any", "pytest-django"),
    "settings": _plugin_pin("settings", "function", "Any", "pytest-django"),
    "db": _plugin_pin("db", "function", "None", "pytest-django"),
    "transactional_db": _plugin_pin("transactional_db", "function", "None", "pytest-django"),
    "django_db_reset_sequences": _plugin_pin(
        "django_db_reset_sequences", "function", "None", "pytest-django"
    ),
    "django_db_serialized_rollback": _plugin_pin(
        "django_db_serialized_rollback", "function", "None", "pytest-django"
    ),
    "django_db_blocker": _plugin_pin("django_db_blocker", "session", "Any", "pytest-django"),
    "django_db_setup": _plugin_pin("django_db_setup", "session", "None", "pytest-django"),
    "live_server": _plugin_pin("live_server", "session", "Any", "pytest-django"),
    "mailoutbox": _plugin_pin("mailoutbox", "function", "list[Any]", "pytest-django"),
    "django_assert_num_queries": _plugin_pin(
        "django_assert_num_queries", "function", "Any", "pytest-django"
    ),
    "django_assert_max_num_queries": _plugin_pin(
        "django_assert_max_num_queries", "function", "Any", "pytest-django"
    ),
    "django_capture_on_commit_callbacks": _plugin_pin(
        "django_capture_on_commit_callbacks", "function", "Any", "pytest-django"
    ),
    # pytest-playwright
    "page": _plugin_pin("page", "function", "Any", "pytest-playwright"),
    "context": _plugin_pin("context", "function", "Any", "pytest-playwright"),
    "browser": _plugin_pin("browser", "session", "Any", "pytest-playwright"),
    "browser_name": _plugin_pin("browser_name", "session", "str", "pytest-playwright"),
    "browser_type": _plugin_pin("browser_type", "session", "Any", "pytest-playwright"),
    "browser_type_launch_args": _plugin_pin(
        "browser_type_launch_args", "session", "dict[str, Any]", "pytest-playwright"
    ),
    "browser_context_args": _plugin_pin(
        "browser_context_args", "session", "dict[str, Any]", "pytest-playwright"
    ),
    "playwright": _plugin_pin("playwright", "session", "Any", "pytest-playwright"),
    "base_url": _plugin_pin("base_url", "session", "str", "pytest-playwright"),
    "is_webkit": _plugin_pin("is_webkit", "session", "bool", "pytest-playwright"),
    "is_firefox": _plugin_pin("is_firefox", "session", "bool", "pytest-playwright"),
    "is_chromium": _plugin_pin("is_chromium", "session", "bool", "pytest-playwright"),
    "device": _plugin_pin("device", "session", "str | None", "pytest-playwright"),
    # pytest-asyncio / anyio
    "event_loop": _plugin_pin(
        "event_loop", "function", "asyncio.AbstractEventLoop", "pytest-asyncio"
    ),
    "event_loop_policy": _plugin_pin(
        "event_loop_policy", "session", "asyncio.AbstractEventLoopPolicy", "pytest-asyncio"
    ),
    "unused_tcp_port": _plugin_pin("unused_tcp_port", "function", "int", "pytest-asyncio"),
    "unused_tcp_port_factory": _plugin_pin(
        "unused_tcp_port_factory", "function", "Callable[[], int]", "pytest-asyncio"
    ),
    "unused_udp_port": _plugin_pin("unused_udp_port", "function", "int", "pytest-asyncio"),
    "unused_udp_port_factory": _plugin_pin(
        "unused_udp_port_factory", "function", "Callable[[], int]", "pytest-asyncio"
    ),
    "anyio_backend": _plugin_pin(
        "anyio_backend", "module", "str | tuple[str, dict[str, Any]]", "anyio"
    ),
    "anyio_backend_name": _plugin_pin("anyio_backend_name", "module", "str", "anyio"),
    "anyio_backend_options": _plugin_pin(
        "anyio_backend_options", "module", "dict[str, Any]", "anyio"
    ),
    "free_tcp_port": _plugin_pin("free_tcp_port", "function", "int", "anyio"),
    "free_udp_port": _plugin_pin("free_udp_port", "function", "int", "anyio"),
    "free_tcp_port_factory": _plugin_pin(
        "free_tcp_port_factory", "function", "Callable[[], int]", "anyio"
    ),
    "free_udp_port_factory": _plugin_pin(
        "free_udp_port_factory", "function", "Callable[[], int]", "anyio"
    ),
    # pytest-httpx
    "httpx_mock": _plugin_pin("httpx_mock", "function", "Any", "pytest-httpx"),
    # pytest-xdist
    "worker_id": _plugin_pin("worker_id", "session", "str", "pytest-xdist"),
    "testrun_uid": _plugin_pin("testrun_uid", "session", "str", "pytest-xdist"),
    # pytest-benchmark
    "benchmark": _plugin_pin("benchmark", "function", "Any", "pytest-benchmark"),
    "benchmark_weave": _plugin_pin("benchmark_weave", "function", "Any", "pytest-benchmark"),
    # time-machine / freezegun
    "time_machine": _plugin_pin("time_machine", "function", "Any", "time-machine"),
    "freezer": _plugin_pin("freezer", "function", "Any", "freezegun"),
    # pytest-responses
    "responses": _plugin_pin("responses", "function", "Any", "pytest-responses"),
}


MANIFEST_IMPORTS: dict[str, tuple[str, ...]] = {
    # Built-ins
    "request": ("import pytest",),
    "tmp_path": ("import pathlib",),
    "tmp_path_factory": ("import pytest",),
    "tmpdir": ("from typing import Any",),
    "tmpdir_factory": ("import pytest",),
    "monkeypatch": ("import pytest",),
    "caplog": ("import pytest",),
    "capsys": ("import pytest",),
    "capsysbinary": ("import pytest",),
    "capfd": ("import pytest",),
    "capfdbinary": ("import pytest",),
    "capteesys": ("import pytest",),
    "pytestconfig": ("import pytest",),
    "cache": ("import pytest",),
    "record_property": ("from collections.abc import Callable",),
    "record_xml_attribute": ("from collections.abc import Callable",),
    "record_testsuite_property": ("from collections.abc import Callable",),
    "recwarn": ("import pytest",),
    "doctest_namespace": ("from typing import Any",),
    "pytester": ("import pytest",),
    "testdir": ("import pytest",),
    "subtests": ("import pytest",),
    # Known plugins
    "mocker": ("from typing import Any",),
    "class_mocker": ("from typing import Any",),
    "module_mocker": ("from typing import Any",),
    "package_mocker": ("from typing import Any",),
    "session_mocker": ("from typing import Any",),
    "client": ("from typing import Any",),
    "async_client": ("from typing import Any",),
    "admin_client": ("from typing import Any",),
    "admin_user": ("from typing import Any",),
    "django_user_model": ("from typing import Any",),
    "rf": ("from typing import Any",),
    "async_rf": ("from typing import Any",),
    "settings": ("from typing import Any",),
    "django_db_blocker": ("from typing import Any",),
    "live_server": ("from typing import Any",),
    "mailoutbox": ("from typing import Any",),
    "django_assert_num_queries": ("from typing import Any",),
    "django_assert_max_num_queries": ("from typing import Any",),
    "django_capture_on_commit_callbacks": ("from typing import Any",),
    "page": ("from typing import Any",),
    "context": ("from typing import Any",),
    "browser": ("from typing import Any",),
    "browser_type": ("from typing import Any",),
    "browser_type_launch_args": ("from typing import Any",),
    "browser_context_args": ("from typing import Any",),
    "playwright": ("from typing import Any",),
    "event_loop": ("import asyncio",),
    "event_loop_policy": ("import asyncio",),
    "unused_tcp_port_factory": ("from collections.abc import Callable",),
    "unused_udp_port_factory": ("from collections.abc import Callable",),
    "anyio_backend": ("from typing import Any",),
    "anyio_backend_options": ("from typing import Any",),
    "free_tcp_port_factory": ("from collections.abc import Callable",),
    "free_udp_port_factory": ("from collections.abc import Callable",),
    "httpx_mock": ("from typing import Any",),
    "benchmark": ("from typing import Any",),
    "benchmark_weave": ("from typing import Any",),
    "time_machine": ("from typing import Any",),
    "freezer": ("from typing import Any",),
    "responses": ("from typing import Any",),
}


def _format_annotation(annotation: Any) -> str | None:
    if annotation is inspect.Signature.empty:
        return None
    if annotation is None or annotation is type(None):
        return "None"
    if isinstance(annotation, str):
        stripped = annotation.strip()
        if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {"'", '"'}:
            try:
                tree = ast.parse(stripped, mode="eval")
            except SyntaxError:
                return stripped
            if isinstance(tree.body, ast.Constant) and isinstance(tree.body.value, str):
                stripped = tree.body.value.strip()
        return stripped or None
    if get_origin(annotation) is not None:
        return str(annotation)
    if isinstance(annotation, type):
        if annotation.__module__ == "builtins":
            return annotation.__qualname__
        module = "pathlib" if annotation.__module__ == "pathlib._local" else annotation.__module__
        return f"{module}.{annotation.__qualname__}"
    return str(annotation)


def _extract_signature_metadata(func: Any) -> tuple[str | None, tuple[str, ...]]:
    return_annotation: str | None = None
    params: tuple[str, ...] = ()
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        annotations = getattr(func, "__annotations__", None)
        if isinstance(annotations, dict) and "return" in annotations:
            return_annotation = _format_annotation(annotations["return"])
        return return_annotation, params

    return_annotation = _format_annotation(sig.return_annotation)
    params = tuple(param_name for param_name in sig.parameters if param_name not in {"self", "cls"})
    return return_annotation, params


def extract_fixture_pin_from_obj(name: str, obj: Any, plugin_name: str) -> FixturePin | None:
    """Extract a FixturePin from a pytest 8.x or 9.x fixture object, or return None."""
    candidate = obj.__func__ if isinstance(obj, (staticmethod, classmethod)) else obj

    marker = getattr(candidate, "_fixture_function_marker", None)
    if marker is not None:
        # pytest 8.4+ / 9.x FixtureFunctionDefinition wrapper
        getter = getattr(candidate, "_get_wrapped_function", None)
        func = getter() if callable(getter) else getattr(candidate, "_fixture_function", None)
        if func is None:
            func = candidate
    else:
        # Legacy pytest 8.0–8.3 marker attached directly to the callable
        marker = getattr(candidate, "_pytestfixturefunction", None)
        if marker is None or marker is False:
            return None
        func = candidate

    if isinstance(func, (staticmethod, classmethod)):
        func = func.__func__

    try:
        unwrapped = inspect.unwrap(func)
    except ValueError:
        unwrapped = func

    fixture_name = getattr(marker, "name", None) or name
    func_name = getattr(unwrapped, "__name__", name)

    raw_scope = getattr(marker, "scope", "function")
    if callable(raw_scope):
        scope: ScopeName = "function"
        dynamic_scope = True
    elif isinstance(raw_scope, str) and raw_scope in _VALID_SCOPES:
        scope = cast(ScopeName, raw_scope)
        dynamic_scope = False
    else:
        scope = "function"
        dynamic_scope = False

    autouse = bool(getattr(marker, "autouse", False))
    has_params = bool(getattr(marker, "params", None))
    is_generator = inspect.isgeneratorfunction(unwrapped) or inspect.isasyncgenfunction(unwrapped)
    is_async = inspect.iscoroutinefunction(unwrapped) or inspect.isasyncgenfunction(unwrapped)
    return_annotation, params = _extract_signature_metadata(unwrapped)

    code = getattr(unwrapped, "__code__", None)
    if code is not None:
        file_path = Path(code.co_filename)
        lineno = int(code.co_firstlineno)
    else:
        file_path = Path(f"<plugin:{plugin_name}>")
        lineno = 0

    return FixturePin(
        name=str(fixture_name),
        func_name=str(func_name),
        file=file_path,
        lineno=lineno,
        scope=scope,
        return_annotation=return_annotation,
        is_generator=is_generator,
        is_async=is_async,
        autouse=autouse,
        visibility="public",
        visibility_explicit=True,
        params=params,
        is_builtin=False,
        plugin_name=plugin_name,
        dynamic_scope=dynamic_scope,
        has_params=has_params,
    )


def _scan_namespace(namespace: Any, plugin_name: str, discovered: dict[str, FixturePin]) -> None:
    try:
        items = list(vars(namespace).items())
    except Exception as exc:
        _LOGGER.debug("Skipping unreadable namespace for plugin %s: %s", plugin_name, exc)
        return

    mod_name = getattr(namespace, "__name__", None)
    for attr_name, attr_obj in items:
        pin = extract_fixture_pin_from_obj(attr_name, attr_obj, plugin_name)
        if pin is not None:
            discovered[pin.name] = pin
            continue
        if inspect.isclass(attr_obj) and getattr(attr_obj, "__module__", None) == mod_name:
            try:
                cls_items = list(vars(attr_obj).items())
            except Exception as exc:
                _LOGGER.debug(
                    "Skipping unreadable class %s in plugin %s: %s", attr_name, plugin_name, exc
                )
                continue
            for method_name, method_obj in cls_items:
                cls_pin = extract_fixture_pin_from_obj(method_name, method_obj, plugin_name)
                if cls_pin is not None:
                    discovered[cls_pin.name] = cls_pin


def introspect_installed_plugins() -> dict[str, FixturePin]:
    """Discover fixtures exported by installed pytest11 entry points."""
    discovered: dict[str, FixturePin] = {}
    for ep in importlib.metadata.entry_points(group="pytest11"):
        if ep.name == "pinout":
            continue
        try:
            loaded = ep.load()
        except Exception as exc:
            _LOGGER.debug("Failed to load pytest11 plugin %r: %s", ep.name, exc)
            continue
        _scan_namespace(loaded, ep.name, discovered)
    return discovered


def _serialize_pin(pin: FixturePin) -> dict[str, Any]:
    return {
        "name": pin.name,
        "func_name": pin.func_name,
        "file": str(pin.file),
        "lineno": pin.lineno,
        "scope": pin.scope,
        "return_annotation": pin.return_annotation,
        "is_generator": pin.is_generator,
        "is_async": pin.is_async,
        "autouse": pin.autouse,
        "visibility": pin.visibility,
        "visibility_explicit": pin.visibility_explicit,
        "explicit_override": pin.explicit_override,
        "params": list(pin.params),
        "owner_dir": str(pin.owner_dir),
        "class_name": pin.class_name,
        "is_builtin": pin.is_builtin,
        "plugin_name": pin.plugin_name,
        "dynamic_scope": pin.dynamic_scope,
        "has_params": pin.has_params,
    }


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _deserialize_pin(raw: Any) -> FixturePin | None:
    if not isinstance(raw, dict):
        return None
    name = raw.get("name")
    func_name = raw.get("func_name")
    file_str = raw.get("file")
    lineno = raw.get("lineno")
    scope = raw.get("scope")
    return_annotation = raw.get("return_annotation")
    is_generator = raw.get("is_generator")
    is_async = raw.get("is_async")

    if (
        not isinstance(name, str)
        or not isinstance(func_name, str)
        or not isinstance(file_str, str)
        or not _is_strict_int(lineno)
        or not isinstance(scope, str)
        or scope not in _VALID_SCOPES
        or (return_annotation is not None and not isinstance(return_annotation, str))
        or not isinstance(is_generator, bool)
        or not isinstance(is_async, bool)
    ):
        return None

    raw_visibility = raw.get("visibility", "public")
    if not isinstance(raw_visibility, str) or raw_visibility not in _VALID_VISIBILITIES:
        return None

    raw_params = raw.get("params", [])
    if not isinstance(raw_params, list) or not all(isinstance(p, str) for p in raw_params):
        return None

    owner_dir_raw = raw.get("owner_dir", ".")
    if not isinstance(owner_dir_raw, str):
        return None

    class_name = raw.get("class_name")
    if class_name is not None and not isinstance(class_name, str):
        return None

    plugin_name = raw.get("plugin_name")
    if plugin_name is not None and not isinstance(plugin_name, str):
        return None

    bool_fields = (
        "autouse",
        "visibility_explicit",
        "explicit_override",
        "is_builtin",
        "dynamic_scope",
        "has_params",
    )
    if any(not isinstance(raw.get(field_name, False), bool) for field_name in bool_fields):
        return None

    return FixturePin(
        name=name,
        func_name=func_name,
        file=Path(file_str),
        lineno=lineno,
        scope=cast(ScopeName, scope),
        return_annotation=return_annotation,
        is_generator=is_generator,
        is_async=is_async,
        autouse=raw.get("autouse", False),
        visibility=cast(Visibility, raw_visibility),
        visibility_explicit=raw.get("visibility_explicit", True),
        explicit_override=raw.get("explicit_override", False),
        params=tuple(raw_params),
        owner_dir=Path(owner_dir_raw),
        class_name=class_name,
        is_builtin=raw.get("is_builtin", False),
        plugin_name=plugin_name,
        dynamic_scope=raw.get("dynamic_scope", False),
        has_params=raw.get("has_params", False),
    )


def write_plugin_manifests(
    output_path: Path, fixtures: dict[str, FixturePin] | None = None
) -> Path:
    """Serialize fixture manifests to JSON, introspecting installed plugins if omitted."""
    data = introspect_installed_plugins() if fixtures is None else fixtures
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "fixtures": {name: _serialize_pin(data[name]) for name in sorted(data)},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path


def load_plugin_manifests(cache_path: Path) -> dict[str, FixturePin]:
    """Load cached plugin fixture manifests from JSON, returning {} if missing or corrupt."""
    if not cache_path.is_file():
        return {}
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        _LOGGER.debug("Failed to read plugin manifest cache %s: %s", cache_path, exc)
        return {}

    if not isinstance(payload, dict):
        return {}
    raw_fixtures = payload.get("fixtures")
    if not isinstance(raw_fixtures, dict):
        return {}

    result: dict[str, FixturePin] = {}
    for key, raw_pin in raw_fixtures.items():
        pin = _deserialize_pin(raw_pin)
        if pin is not None:
            result[key] = pin
    return result


def get_all_manifest_fixtures(root: Path) -> dict[str, FixturePin]:
    """Return merged fixtures with precedence KNOWN_PLUGIN < cached JSON < BUILTIN."""
    merged: dict[str, FixturePin] = dict(KNOWN_PLUGIN_FIXTURES)
    merged.update(load_plugin_manifests(root / _CACHE_REL_PATH))
    merged.update(BUILTIN_FIXTURES)
    return merged
