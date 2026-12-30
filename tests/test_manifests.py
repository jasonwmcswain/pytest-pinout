"""Tests for built-in and third-party plugin fixture manifests."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from pytest_pinout.manifests import (
    BUILTIN_FIXTURES,
    KNOWN_PLUGIN_FIXTURES,
    MANIFEST_IMPORTS,
    extract_fixture_pin_from_obj,
    get_all_manifest_fixtures,
    introspect_installed_plugins,
    load_plugin_manifests,
    write_plugin_manifests,
)
from pytest_pinout.model import FixturePin

EXPECTED_BUILTINS: dict[str, tuple[str, str]] = {
    "request": ("function", "pytest.FixtureRequest"),
    "tmp_path": ("function", "pathlib.Path"),
    "tmp_path_factory": ("session", "pytest.TempPathFactory"),
    "tmpdir": ("function", "Any"),
    "tmpdir_factory": ("session", "pytest.TempdirFactory"),
    "monkeypatch": ("function", "pytest.MonkeyPatch"),
    "caplog": ("function", "pytest.LogCaptureFixture"),
    "capsys": ("function", "pytest.CaptureFixture[str]"),
    "capsysbinary": ("function", "pytest.CaptureFixture[bytes]"),
    "capfd": ("function", "pytest.CaptureFixture[str]"),
    "capfdbinary": ("function", "pytest.CaptureFixture[bytes]"),
    "capteesys": ("function", "pytest.CaptureFixture[str]"),
    "pytestconfig": ("session", "pytest.Config"),
    "cache": ("function", "pytest.Cache"),
    "record_property": ("function", "Callable[[str, object], None]"),
    "record_xml_attribute": ("function", "Callable[[str, object], None]"),
    "record_testsuite_property": ("session", "Callable[[str, object], None]"),
    "recwarn": ("function", "pytest.WarningsRecorder"),
    "doctest_namespace": ("session", "dict[str, Any]"),
    "pytester": ("function", "pytest.Pytester"),
    "testdir": ("function", "pytest.Testdir"),
    "subtests": ("function", "pytest.Subtests"),
}


def test_builtin_fixtures_complete_and_accurate() -> None:
    assert set(EXPECTED_BUILTINS).issubset(BUILTIN_FIXTURES.keys())
    for name, (scope, annotation) in EXPECTED_BUILTINS.items():
        pin = BUILTIN_FIXTURES[name]
        assert pin.name == name
        assert pin.func_name == name
        assert pin.is_builtin is True
        assert pin.visibility == "public"
        assert pin.visibility_explicit is True
        assert pin.scope == scope
        assert pin.return_annotation == annotation
        assert pin.plugin_name == "pytest"


def test_known_plugin_fixtures_cover_major_plugins() -> None:
    required_by_plugin = {
        "mocker": "pytest-mock",
        "class_mocker": "pytest-mock",
        "module_mocker": "pytest-mock",
        "package_mocker": "pytest-mock",
        "session_mocker": "pytest-mock",
        "client": "pytest-django",
        "db": "pytest-django",
        "transactional_db": "pytest-django",
        "rf": "pytest-django",
        "settings": "pytest-django",
        "admin_client": "pytest-django",
        "live_server": "pytest-django",
        "page": "pytest-playwright",
        "context": "pytest-playwright",
        "browser": "pytest-playwright",
        "playwright": "pytest-playwright",
        "event_loop": "pytest-asyncio",
        "unused_tcp_port": "pytest-asyncio",
        "anyio_backend": "anyio",
        "free_tcp_port": "anyio",
        "httpx_mock": "pytest-httpx",
        "worker_id": "pytest-xdist",
        "testrun_uid": "pytest-xdist",
        "benchmark": "pytest-benchmark",
        "time_machine": "time-machine",
        "freezer": "freezegun",
        "responses": "pytest-responses",
    }
    for name, plugin_name in required_by_plugin.items():
        pin = KNOWN_PLUGIN_FIXTURES[name]
        assert pin.is_builtin is False
        assert pin.visibility == "public"
        assert pin.plugin_name == plugin_name
        assert pin.return_annotation is not None


def test_manifest_imports_cover_non_builtin_annotations() -> None:
    symbol_to_import = {
        "pytest.": "import pytest",
        "pathlib.": "import pathlib",
        "asyncio.": "import asyncio",
        "Callable": "from collections.abc import Callable",
        "Any": "from typing import Any",
    }
    combined = {**KNOWN_PLUGIN_FIXTURES, **BUILTIN_FIXTURES}
    for name, pin in combined.items():
        ann = pin.return_annotation or ""
        imports = MANIFEST_IMPORTS.get(name, ())
        for token, required_import in symbol_to_import.items():
            if token in ann:
                assert required_import in imports, f"{name} missing {required_import!r}"


def test_extract_fixture_pin_pytest9_definition_and_alias() -> None:
    @pytest.fixture(scope="module", name="aliased_mod", autouse=True, params=[1, 2])
    def _impl(tmp_path: Path) -> str:
        return str(tmp_path)

    pin = extract_fixture_pin_from_obj("_impl", _impl, "demo_plugin")
    assert pin is not None
    assert pin.name == "aliased_mod"
    assert pin.func_name == "_impl"
    assert pin.scope == "module"
    assert pin.autouse is True
    assert pin.has_params is True
    assert pin.dynamic_scope is False
    assert pin.is_generator is False
    assert pin.is_async is False
    assert pin.is_builtin is False
    assert pin.visibility == "public"
    assert pin.plugin_name == "demo_plugin"
    assert pin.params == ("tmp_path",)
    assert pin.return_annotation == "str"
    assert pin.lineno > 0


def test_extract_fixture_pin_unwraps_functools_wraps_generator_and_async() -> None:
    def _gen() -> Generator[int, None, None]:  # type: ignore[name-defined]  # noqa: F821
        yield 1

    @functools.wraps(_gen)
    def wrapped_gen(*args: Any, **kwargs: Any) -> Any:
        return _gen(*args, **kwargs)

    gen_fixture = pytest.fixture(scope="function")(wrapped_gen)
    gen_pin = extract_fixture_pin_from_obj("gen_fixture", gen_fixture, "gen_plugin")
    assert gen_pin is not None
    assert gen_pin.is_generator is True
    assert gen_pin.is_async is False
    assert gen_pin.return_annotation == "Generator[int, None, None]"

    async def _async_gen() -> "AsyncIterator[bytes]":  # type: ignore[name-defined]  # noqa: F821, UP037
        yield b"ok"

    @functools.wraps(_async_gen)
    def wrapped_async_gen(*args: Any, **kwargs: Any) -> Any:
        return _async_gen(*args, **kwargs)

    async_gen_fixture = pytest.fixture(scope="session")(wrapped_async_gen)
    async_gen_pin = extract_fixture_pin_from_obj(
        "async_gen_fixture", async_gen_fixture, "async_plugin"
    )
    assert async_gen_pin is not None
    assert async_gen_pin.is_generator is True
    assert async_gen_pin.is_async is True
    assert async_gen_pin.scope == "session"
    assert async_gen_pin.return_annotation == "AsyncIterator[bytes]"

    async def _coro() -> int:
        return 42

    coro_fixture = pytest.fixture()(_coro)
    coro_pin = extract_fixture_pin_from_obj("coro_fixture", coro_fixture, "async_plugin")
    assert coro_pin is not None
    assert coro_pin.is_generator is False
    assert coro_pin.is_async is True
    assert coro_pin.return_annotation == "int"


def test_extract_fixture_pin_legacy_pytest8_marker_and_edge_cases() -> None:
    def _legacy_impl() -> None:
        return None

    @functools.wraps(_legacy_impl)
    def legacy_wrapper(*args: Any, **kwargs: Any) -> Any:
        return _legacy_impl(*args, **kwargs)

    legacy_wrapper._pytestfixturefunction = SimpleNamespace(  # type: ignore[attr-defined]
        scope="class",
        name="legacy_alias",
        autouse=True,
        params=("a",),
    )
    pin = extract_fixture_pin_from_obj("legacy_wrapper", legacy_wrapper, "legacy_plugin")
    assert pin is not None
    assert pin.name == "legacy_alias"
    assert pin.func_name == "_legacy_impl"
    assert pin.scope == "class"
    assert pin.autouse is True
    assert pin.has_params is True
    assert pin.return_annotation == "None"

    def _dynamic_scope_fn() -> str:
        return "dyn"

    _dynamic_scope_fn._pytestfixturefunction = SimpleNamespace(  # type: ignore[attr-defined]
        scope=lambda fixture_name, config: "session",
        name=None,
        autouse=False,
        params=None,
    )
    dyn_pin = extract_fixture_pin_from_obj("dyn_fn", _dynamic_scope_fn, "legacy_plugin")
    assert dyn_pin is not None
    assert dyn_pin.scope == "function"
    assert dyn_pin.dynamic_scope is True
    assert dyn_pin.return_annotation == "str"

    # Non-fixture objects and disabled markers return None.
    assert extract_fixture_pin_from_obj("plain", lambda: 1, "p") is None

    def _disabled() -> int:
        return 0

    _disabled._pytestfixturefunction = False  # type: ignore[attr-defined]
    assert extract_fixture_pin_from_obj("_disabled", _disabled, "p") is None


def test_extract_fixture_pin_staticmethod_and_unannotated_and_runtime_types() -> None:
    def _static_fn() -> Path:
        return Path(".")

    static_fixture = pytest.fixture(scope="session")(staticmethod(_static_fn))
    pin = extract_fixture_pin_from_obj("static_fixture", static_fixture, "static_plugin")
    assert pin is not None
    assert pin.scope == "session"
    assert pin.return_annotation is not None
    assert "Path" in pin.return_annotation

    def _no_ann():
        return 1

    _no_ann._pytestfixturefunction = SimpleNamespace(  # type: ignore[attr-defined]
        scope="invalid-scope",
        name=None,
        autouse=False,
        params=None,
    )
    no_ann_pin = extract_fixture_pin_from_obj("_no_ann", _no_ann, "legacy")
    assert no_ann_pin is not None
    assert no_ann_pin.scope == "function"
    assert no_ann_pin.return_annotation is None


def test_introspect_installed_plugins_discovers_and_survives_broken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_mod = ModuleType("fake_good_plugin")

    @pytest.fixture(scope="session")
    def good_fixture() -> str:
        return "ok"

    good_mod.good_fixture = good_fixture  # type: ignore[attr-defined]

    class GoodPluginClass:
        @pytest.fixture(scope="module")
        def class_plugin_fixture(self) -> int:
            return 7

    GoodPluginClass.__module__ = good_mod.__name__
    good_mod.GoodPluginClass = GoodPluginClass  # type: ignore[attr-defined]

    class _GoodEP:
        name = "good_plugin"

        def load(self) -> ModuleType:
            return good_mod

    class _BrokenEP:
        name = "broken_plugin"

        def load(self) -> Any:
            raise RuntimeError("boom on import")

    class _PinoutEP:
        name = "pinout"

        def load(self) -> Any:
            raise AssertionError("pinout self entry point should be skipped")

    monkeypatch.setattr(
        "pytest_pinout.manifests.importlib.metadata.entry_points",
        lambda *, group: [_BrokenEP(), _PinoutEP(), _GoodEP()],
    )

    discovered = introspect_installed_plugins()
    assert "good_fixture" in discovered
    assert discovered["good_fixture"].scope == "session"
    assert discovered["good_fixture"].plugin_name == "good_plugin"
    assert "class_plugin_fixture" in discovered
    assert discovered["class_plugin_fixture"].scope == "module"
    assert discovered["class_plugin_fixture"].plugin_name == "good_plugin"


def test_write_and_load_plugin_manifests_round_trip(tmp_path: Path) -> None:
    cache_file = tmp_path / ".pinout_cache" / "plugin_manifests.json"
    sample = {
        "custom_fx": FixturePin(
            name="custom_fx",
            func_name="_custom_fx",
            file=Path("plugins/custom.py"),
            lineno=12,
            scope="module",
            return_annotation="dict[str, int]",
            is_generator=True,
            is_async=False,
            autouse=True,
            visibility="public",
            visibility_explicit=True,
            params=("tmp_path",),
            is_builtin=False,
            plugin_name="custom-plugin",
            dynamic_scope=False,
            has_params=True,
        )
    }

    written = write_plugin_manifests(cache_file, sample)
    assert written == cache_file
    assert cache_file.is_file()

    loaded = load_plugin_manifests(cache_file)
    assert loaded == sample


def test_write_plugin_manifests_defaults_to_introspection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = {
        "auto_fx": FixturePin(
            name="auto_fx",
            func_name="auto_fx",
            file=Path("auto.py"),
            lineno=1,
            scope="session",
            return_annotation="str",
            is_generator=False,
            is_async=False,
            visibility="public",
            visibility_explicit=True,
            plugin_name="auto",
        )
    }
    monkeypatch.setattr("pytest_pinout.manifests.introspect_installed_plugins", lambda: sentinel)

    cache_file = tmp_path / "manifests.json"
    write_plugin_manifests(cache_file)
    assert load_plugin_manifests(cache_file) == sentinel


def test_load_plugin_manifests_missing_and_corrupt(tmp_path: Path) -> None:
    assert load_plugin_manifests(tmp_path / "does_not_exist.json") == {}

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert load_plugin_manifests(bad_json) == {}

    wrong_shape = tmp_path / "wrong.json"
    wrong_shape.write_text(json.dumps({"fixtures": ["oops"]}), encoding="utf-8")
    assert load_plugin_manifests(wrong_shape) == {}

    non_dict_root = tmp_path / "list.json"
    non_dict_root.write_text(json.dumps(["oops"]), encoding="utf-8")
    assert load_plugin_manifests(non_dict_root) == {}

    base_entry: dict[str, Any] = {
        "name": "valid",
        "func_name": "valid",
        "file": "p.py",
        "lineno": 5,
        "scope": "function",
        "return_annotation": "int",
        "is_generator": False,
        "is_async": False,
    }
    bad_entry = tmp_path / "bad_entry.json"
    bad_entry.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "fixtures": {
                    "not_a_dict": "oops",
                    "broken_name": {**base_entry, "name": 123},
                    "bool_lineno": {**base_entry, "lineno": True},
                    "bad_vis": {**base_entry, "visibility": "secret"},
                    "bad_params": {**base_entry, "params": [1, 2]},
                    "bad_owner": {**base_entry, "owner_dir": 99},
                    "bad_class": {**base_entry, "class_name": 99},
                    "bad_plugin": {**base_entry, "plugin_name": 99},
                    "bad_bool": {**base_entry, "autouse": "yes"},
                    "valid": base_entry,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_plugin_manifests(bad_entry)
    assert list(loaded.keys()) == ["valid"]
    assert loaded["valid"].return_annotation == "int"


def test_extract_fixture_pin_runtime_types_and_fallbacks() -> None:
    def _runtime_none() -> None:
        return None

    _runtime_none.__annotations__ = {"return": None}
    _runtime_none._pytestfixturefunction = SimpleNamespace(  # type: ignore[attr-defined]
        scope="function", name=None, autouse=False, params=None
    )
    assert extract_fixture_pin_from_obj("r_none", _runtime_none, "p").return_annotation == "None"  # type: ignore[union-attr]

    def _runtime_builtin() -> int:
        return 1

    _runtime_builtin.__annotations__ = {"return": int}
    _runtime_builtin._pytestfixturefunction = SimpleNamespace(  # type: ignore[attr-defined]
        scope="function", name=None, autouse=False, params=None
    )
    assert extract_fixture_pin_from_obj("r_int", _runtime_builtin, "p").return_annotation == "int"  # type: ignore[union-attr]

    def _runtime_path() -> Path:
        return Path(".")

    _runtime_path.__annotations__ = {"return": Path}
    _runtime_path._pytestfixturefunction = SimpleNamespace(  # type: ignore[attr-defined]
        scope="function", name=None, autouse=False, params=None
    )
    assert (
        extract_fixture_pin_from_obj("r_path", _runtime_path, "p").return_annotation  # type: ignore[union-attr]
        == "pathlib.Path"
    )

    def _runtime_generic() -> list[str]:
        return []

    _runtime_generic.__annotations__ = {"return": list[str]}
    _runtime_generic._pytestfixturefunction = SimpleNamespace(  # type: ignore[attr-defined]
        scope="function", name=None, autouse=False, params=None
    )
    assert (
        extract_fixture_pin_from_obj("r_gen", _runtime_generic, "p").return_annotation  # type: ignore[union-attr]
        == "list[str]"
    )

    # FixtureFunctionDefinition-style fallback using _fixture_function without _get_wrapped_function
    def _cyclic_fn() -> int:
        return 1

    _cyclic_fn.__wrapped__ = _cyclic_fn  # type: ignore[attr-defined]
    cyclic_wrapper = SimpleNamespace(
        _fixture_function_marker=SimpleNamespace(
            scope="function", name=None, autouse=False, params=None
        ),
        _fixture_function=_cyclic_fn,
    )
    cyclic_pin = extract_fixture_pin_from_obj("cyclic", cyclic_wrapper, "p")
    assert cyclic_pin is not None
    assert cyclic_pin.return_annotation == "int"

    # Callable without __code__ and failing inspect.signature falls back to __annotations__
    class _UninspectableCallable:
        __name__ = "uninspectable"
        __annotations__ = {"return": "CustomResult"}
        _fixture_function_marker = SimpleNamespace(
            scope="module", name=None, autouse=False, params=None
        )
        _fixture_function = None

        @property
        def __signature__(self) -> Any:
            raise ValueError("unsupported signature")

        def __call__(self) -> Any:
            return None

    uninspectable = _UninspectableCallable()
    uninspectable_pin = extract_fixture_pin_from_obj("uninspectable", uninspectable, "p")
    assert uninspectable_pin is not None
    assert uninspectable_pin.file == Path("<plugin:p>")
    assert uninspectable_pin.lineno == 0
    assert uninspectable_pin.return_annotation == "CustomResult"
    assert uninspectable_pin.params == ()

    # Real plugin introspection works cleanly on installed plugins (pytest-cov, pytest-xdist).
    real_discovered = introspect_installed_plugins()
    assert "worker_id" in real_discovered
    assert "testrun_uid" in real_discovered
    assert "cov" in real_discovered
    assert "no_cover" in real_discovered

    # Unreadable namespace and class objects are skipped cleanly.
    from pytest_pinout import manifests

    class _NoDict:
        __slots__ = ()

    manifests._scan_namespace(_NoDict(), "bad_ns", {})

    class _BadCls:
        pass

    bad_mod = ModuleType("bad_mod")
    _BadCls.__module__ = bad_mod.__name__
    bad_mod._BadCls = _BadCls  # type: ignore[attr-defined]
    real_vars = vars

    def _failing_vars(obj: Any) -> Any:
        if obj is _BadCls:
            raise RuntimeError("unreadable class dict")
        return real_vars(obj)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("builtins.vars", _failing_vars)
        manifests._scan_namespace(bad_mod, "bad_cls", {})


def test_get_all_manifest_fixtures_precedence(tmp_path: Path) -> None:
    cache_file = tmp_path / ".pinout_cache" / "plugin_manifests.json"
    cached = {
        "mocker": FixturePin(
            name="mocker",
            func_name="mocker",
            file=Path("pytest_mock.py"),
            lineno=10,
            scope="function",
            return_annotation="MockerFixture",
            is_generator=False,
            is_async=False,
            visibility="public",
            visibility_explicit=True,
            plugin_name="pytest-mock-cached",
        ),
        "tmp_path": FixturePin(
            name="tmp_path",
            func_name="tmp_path",
            file=Path("override.py"),
            lineno=1,
            scope="session",
            return_annotation="str",
            is_generator=False,
            is_async=False,
            visibility="public",
            visibility_explicit=True,
            is_builtin=False,
            plugin_name="impostor",
        ),
        "only_cached": FixturePin(
            name="only_cached",
            func_name="only_cached",
            file=Path("cached.py"),
            lineno=3,
            scope="module",
            return_annotation="float",
            is_generator=False,
            is_async=False,
            visibility="public",
            visibility_explicit=True,
            plugin_name="cached-plugin",
        ),
    }
    write_plugin_manifests(cache_file, cached)

    merged = get_all_manifest_fixtures(tmp_path)
    # Known plugin fixture not in cache remains present.
    assert merged["httpx_mock"] == KNOWN_PLUGIN_FIXTURES["httpx_mock"]
    # Cached plugin manifest overrides KNOWN_PLUGIN_FIXTURES.
    assert merged["mocker"].plugin_name == "pytest-mock-cached"
    assert merged["mocker"].return_annotation == "MockerFixture"
    assert merged["only_cached"].return_annotation == "float"
    # BUILTIN_FIXTURES overrides cached plugin manifest.
    assert merged["tmp_path"] == BUILTIN_FIXTURES["tmp_path"]
    assert merged["tmp_path"].is_builtin is True
    assert merged["tmp_path"].return_annotation == "pathlib.Path"


def test_extract_fixture_pin_preserves_operand_quoted_unions() -> None:
    cases: list[tuple[str, str | None]] = [
        ("'Foo' | 'Bar'", "'Foo' | 'Bar'"),
        ('"Foo" | "Bar"', '"Foo" | "Bar"'),
        ("'Foo'", "Foo"),
        ('"AsyncIterator[bytes]"', "AsyncIterator[bytes]"),
        ("'a'b'", "'a'b'"),
        ("''", None),
    ]
    for raw_annotation, expected in cases:

        def _fx() -> Any:
            return None

        _fx.__annotations__ = {"return": raw_annotation}
        _fx._pytestfixturefunction = SimpleNamespace(  # type: ignore[attr-defined]
            scope="function",
            name=None,
            autouse=False,
            params=None,
        )
        pin = extract_fixture_pin_from_obj("fx", _fx, "p")
        assert pin is not None
        assert pin.return_annotation == expected
