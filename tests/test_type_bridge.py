"""Tests for pytest_pinout.type_bridge."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from pytest_pinout.indexer import index_file
from pytest_pinout.manifests import BUILTIN_FIXTURES, KNOWN_PLUGIN_FIXTURES
from pytest_pinout.model import (
    BindingEdge,
    ConsumerSocket,
    FixturePin,
    ModuleIndex,
    ParamSpec,
    PinoutConfig,
    ProjectGraph,
)
from pytest_pinout.resolver import resolve_graph
from pytest_pinout.type_bridge import (
    check_type_contracts,
    fast_ast_type_check,
    run_mypy,
    run_pyright,
    synthesize_bridge,
    unwrap_annotation_str,
)


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _build_graph(
    root: Path,
    files: dict[str, str],
    extra_manifests: dict[str, FixturePin] | None = None,
    config: PinoutConfig | None = None,
) -> ProjectGraph:
    cfg = config or PinoutConfig()
    modules: dict[Path, ModuleIndex] = {}
    for rel_path, source in files.items():
        path = _write(root / rel_path, source)
        modules[path.resolve()] = index_file(path.resolve(), root.resolve(), cfg)
    manifests = dict(KNOWN_PLUGIN_FIXTURES)
    if extra_manifests:
        manifests.update(extra_manifests)
    manifests.update(BUILTIN_FIXTURES)
    return resolve_graph(modules, manifests, root.resolve(), cfg)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Generator[Session, None, None]", "Session"),
        ("typing.Generator[Session, None, None]", "Session"),
        ("Iterator[Session]", "Session"),
        ("collections.abc.Iterator[Session]", "Session"),
        ("AsyncGenerator[Client, None]", "Client"),
        ("typing.AsyncGenerator[Client, None]", "Client"),
        ("AsyncIterator[Client]", "Client"),
        ("collections.abc.AsyncIterator[Client]", "Client"),
        ("Coroutine[Any, Any, Client]", "Client"),
        ("typing.Coroutine[Any, Any, Client]", "Client"),
        ('Annotated[Iterator[Session], "meta"]', "Session"),
        ('typing.Annotated[AsyncGenerator[Client, None], "meta"]', "Client"),
        ('Annotated[Session, "meta"]', "Session"),
        ("Iterator[Iterator[int]]", "Iterator[int]"),
        ("Generator[Iterator[str], None, None]", "Iterator[str]"),
        ("Session", "Session"),
        ("None", "None"),
        ("", None),
        (None, None),
    ],
)
def test_unwrap_annotation_str(raw: str | None, expected: str | None) -> None:
    assert unwrap_annotation_str(raw) == expected


def test_synthesize_bridge_duplicate_conftests_and_stale_cleanup(tmp_path: Path) -> None:
    graph = _build_graph(
        tmp_path,
        {
            "a/conftest.py": (
                "import pytest\n"
                "class Alpha:\n"
                "    pass\n"
                "@pytest.fixture\n"
                "def item() -> Alpha:\n"
                "    return Alpha()\n"
            ),
            "b/conftest.py": (
                "import pytest\n"
                "class Beta:\n"
                "    pass\n"
                "@pytest.fixture\n"
                "def item() -> Beta:\n"
                "    return Beta()\n"
            ),
            "a/test_a.py": "from conftest import Alpha\ndef test_a(item: Alpha) -> None: pass\n",
            "b/test_b.py": "from conftest import Beta\ndef test_b(item: Beta) -> None: pass\n",
        },
    )
    cache_dir = tmp_path / ".pinout_cache"
    stale_stub = _write(cache_dir / "stubs" / "_pinout_m_99_stale.pyi", "broken syntax = (\n")
    dynamic_edges = _write(cache_dir / "dynamic_edges.json", "{}\n")

    contracts_path, sourcemap_path, sourcemap = synthesize_bridge(graph, cache_dir)

    assert not stale_stub.exists()
    assert dynamic_edges.exists()
    stubs = sorted(p.name for p in (cache_dir / "stubs").glob("*.pyi"))
    assert "_pinout_builtins.pyi" in stubs
    conftest_stubs = [name for name in stubs if name.endswith("_conftest.pyi")]
    assert len(conftest_stubs) == 2
    assert conftest_stubs[0] != conftest_stubs[1]
    assert conftest_stubs[0].startswith("_pinout_m_")
    assert conftest_stubs[1].startswith("_pinout_m_")

    contracts_src = contracts_path.read_text(encoding="utf-8")
    assert "..." not in contracts_src
    assert "class _Expect(Generic[_T]):" in contracts_src
    assert "def _unwrap(" in contracts_src
    assert "def _expect_of(" in contracts_src
    assert "raise NotImplementedError" in contracts_src
    assert "pass" in contracts_src
    assert "def _check_0() -> None:" in contracts_src

    loaded_map = json.loads(sourcemap_path.read_text(encoding="utf-8"))
    assert {int(k): v for k, v in loaded_map.items()} == sourcemap
    assert sourcemap

    test_a_stub = next((cache_dir / "stubs").glob("*_test_a.pyi")).read_text(encoding="utf-8")
    test_b_stub = next((cache_dir / "stubs").glob("*_test_b.pyi")).read_text(encoding="utf-8")
    assert f"from {conftest_stubs[0].removesuffix('.pyi')} import Alpha" in test_a_stub
    assert f"from {conftest_stubs[1].removesuffix('.pyi')} import Beta" in test_b_stub


def test_synthesize_bridge_async_generator_vs_coroutine_and_package_identity(
    tmp_path: Path,
) -> None:
    graph = _build_graph(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/conftest.py": (
                "from collections.abc import AsyncGenerator, AsyncIterator\n"
                "from typing import Annotated\n"
                "import pytest\n"
                "class AuthenticatedUser:\n"
                "    name: str\n"
                "@pytest.fixture\n"
                "async def async_gen() -> AsyncGenerator[AuthenticatedUser, None]:\n"
                "    yield AuthenticatedUser()\n"
                "@pytest.fixture\n"
                "async def async_val() -> AuthenticatedUser:\n"
                "    return AuthenticatedUser()\n"
                "@pytest.fixture\n"
                "def sync_async_iter() -> Annotated[AsyncIterator[AuthenticatedUser], 'm']:\n"
                "    raise NotImplementedError\n"
            ),
            "pkg/test_auth.py": (
                "from pkg.conftest import AuthenticatedUser\n"
                "def test_ok(\n"
                "    async_gen: AuthenticatedUser,\n"
                "    async_val: AuthenticatedUser,\n"
                "    sync_async_iter: AuthenticatedUser,\n"
                ") -> None: pass\n"
            ),
        },
    )
    cache_dir = tmp_path / ".pinout_cache"
    synthesize_bridge(graph, cache_dir)
    cf_stub = next((cache_dir / "stubs").glob("*_conftest.pyi")).read_text(encoding="utf-8")

    assert "from pkg.conftest import AuthenticatedUser" in cf_stub
    assert "class AuthenticatedUser:" not in cf_stub
    # Async generator and outer AsyncIterator must NOT use `async def` in .pyi.
    assert "def _pinout_p_0_async_gen() ->" in cf_stub
    assert "async def _pinout_p_0_async_gen" not in cf_stub
    assert "async def _pinout_p_1_async_val() ->" in cf_stub
    assert "def _pinout_p_2_sync_async_iter() ->" in cf_stub
    assert "async def _pinout_p_2_sync_async_iter" not in cf_stub


def test_synthesize_bridge_builtins_and_unimportable_plugin_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plugin_pin = FixturePin(
        name="ghost_client",
        func_name="ghost_client",
        file=Path("<plugin:ghost-pkg>"),
        lineno=0,
        scope="function",
        return_annotation="nonexistent_ghost_pkg.Client",
        is_generator=False,
        is_async=False,
        visibility="public",
        visibility_explicit=True,
        is_builtin=False,
        plugin_name="ghost-pkg",
    )
    graph = _build_graph(
        tmp_path,
        {
            "test_b.py": (
                "from pathlib import Path\n"
                "from typing import Any\n"
                "def test_b(tmp_path: Path, subtests: Any, ghost_client: str) -> None: pass\n"
            ),
        },
        extra_manifests={"ghost_client": fake_plugin_pin},
    )
    had_subtests = hasattr(pytest, "Subtests")
    if had_subtests:
        monkeypatch.delattr(pytest, "Subtests")

    cache_dir = tmp_path / ".pinout_cache"
    synthesize_bridge(graph, cache_dir)
    builtins_stub = (cache_dir / "stubs" / "_pinout_builtins.pyi").read_text(encoding="utf-8")

    assert "pathlib.Path" in builtins_stub
    assert "pytest.Subtests" not in builtins_stub
    assert "nonexistent_ghost_pkg" not in builtins_stub
    assert "-> Any:" in builtins_stub


def test_synthesize_bridge_handles_non_import_alias_and_non_package_classes(
    tmp_path: Path,
) -> None:
    cf_path = _write(
        tmp_path / "conftest.py",
        (
            "from dataclasses import dataclass\n"
            "from enum import Enum\n"
            "from typing import Protocol, TypedDict\n"
            "import pytest\n"
            "class Reader(Protocol):\n"
            "    def read(self) -> str: ...\n"
            "class Payload(TypedDict, total=False):\n"
            "    user_id: int\n"
            "class Color(Enum):\n"
            "    RED = 1\n"
            "@dataclass\n"
            "class Record:\n"
            "    name: str\n"
            "    count: int = 0\n"
            "@pytest.fixture\n"
            "def rec() -> Record:\n"
            "    return Record('a')\n"
        ),
    )
    test_path = _write(
        tmp_path / "test_x.py",
        "from conftest import Record\ndef test_x(rec: Record) -> None: pass\n",
    )
    cfg = PinoutConfig()
    cf_mod = index_file(cf_path.resolve(), tmp_path.resolve(), cfg)
    cf_mod.imports_source.extend(["FLAGS = READ | WRITE", "BAD = foo[bar]", "BROKEN === ("])
    test_mod = index_file(test_path.resolve(), tmp_path.resolve(), cfg)
    graph = resolve_graph(
        {cf_path.resolve(): cf_mod, test_path.resolve(): test_mod},
        dict(BUILTIN_FIXTURES),
        tmp_path.resolve(),
        cfg,
    )
    cache_dir = tmp_path / ".pinout_cache"
    synthesize_bridge(graph, cache_dir)
    cf_stub = next((cache_dir / "stubs").glob("*_conftest.pyi")).read_text(encoding="utf-8")

    assert "class Reader(Protocol):" in cf_stub
    assert "class Payload(TypedDict, total=False):" in cf_stub
    assert "class Color(Enum):" in cf_stub
    assert "@dataclass" in cf_stub
    assert "class Record:" in cf_stub
    assert "FLAGS: Any" in cf_stub
    assert "BAD: Any" in cf_stub
    assert "BROKEN ===" not in cf_stub


def test_synthesize_bridge_liskov_ancestor_consumer_count(tmp_path: Path) -> None:
    graph = _build_graph(
        tmp_path,
        {
            "conftest.py": (
                "import pytest\n"
                "class Animal: pass\n"
                "class Dog(Animal): pass\n"
                "@pytest.fixture\n"
                "def pet() -> Dog: return Dog()\n"
            ),
            "test_root_1.py": "from conftest import Dog\ndef test_1(pet: Dog) -> None: pass\n",
            "test_root_2.py": "from conftest import Dog\ndef test_2(pet: Dog) -> None: pass\n",
            "sub/conftest.py": (
                "import pytest\n"
                "from conftest import Animal\n"
                "# pinout: override\n"
                "@pytest.fixture\n"
                "def pet() -> Animal: return Animal()\n"
            ),
        },
    )
    cache_dir = tmp_path / ".pinout_cache"
    contracts_path, _, sourcemap = synthesize_bridge(graph, cache_dir)
    contracts_src = contracts_path.read_text(encoding="utf-8")
    assert "_expect_of(_unwrap(" in contracts_src
    assert ")).accept(_unwrap(" in contracts_src
    liskov_entries = [entry for entry in sourcemap.values() if entry["kind"] == "liskov"]
    assert len(liskov_entries) == 1
    assert liskov_entries[0]["ancestor_consumer_count"] == 2


def _rich_contract_files() -> dict[str, str]:
    return {
        "conftest.py": (
            "from __future__ import annotations\n"
            "from collections.abc import AsyncGenerator, Generator\n"
            "from typing import TYPE_CHECKING, NewType, Protocol, TypedDict\n"
            "import pytest\n"
            "if TYPE_CHECKING:\n"
            "    from typing import Final\n"
            "    from helpers import SecretToken\n"
            "UserId = NewType('UserId', int)\n"
            "class Session:\n"
            "    def query(self) -> str: return ''\n"
            "class Client:\n"
            "    def fetch(self) -> bytes: return b''\n"
            "class HasId(Protocol):\n"
            "    id: int\n"
            "class GoodEntity:\n"
            "    id: int\n"
            "class BadEntity:\n"
            "    name: str\n"
            "class UserDict(TypedDict):\n"
            "    name: str\n"
            "class OrderDict(TypedDict):\n"
            "    total: int\n"
            "class Animal:\n"
            "    pass\n"
            "class Dog(Animal):\n"
            "    pass\n"
            "@pytest.fixture\n"
            "def session_db() -> Generator[Session, None, None]:\n"
            "    yield Session()\n"
            "@pytest.fixture\n"
            "async def async_client() -> AsyncGenerator[Client, None]:\n"
            "    yield Client()\n"
            "@pytest.fixture\n"
            "async def direct_client() -> Client:\n"
            "    return Client()\n"
            "@pytest.fixture\n"
            "def good_entity() -> GoodEntity:\n"
            "    return GoodEntity()\n"
            "@pytest.fixture\n"
            "def bad_entity() -> BadEntity:\n"
            "    return BadEntity()\n"
            "@pytest.fixture\n"
            "def user_payload() -> UserDict:\n"
            "    return {'name': 'a'}\n"
            "@pytest.fixture\n"
            "def raw_int() -> int:\n"
            "    return 42\n"
            "@pytest.fixture\n"
            "def secret() -> SecretToken:\n"
            "    raise NotImplementedError\n"
            "@pytest.fixture\n"
            "def pet() -> Dog:\n"
            "    return Dog()\n"
            "@pytest.fixture\n"
            "def critter() -> Animal:\n"
            "    return Animal()\n"
        ),
        "helpers.py": "class SecretToken:\n    pass\n",
        "test_root.py": (
            "from __future__ import annotations\n"
            "from typing import TYPE_CHECKING\n"
            "from conftest import Client, HasId, OrderDict, Session, UserId\n"
            "if TYPE_CHECKING:\n"
            "    from helpers import SecretToken\n"
            "def test_valid(\n"
            "    session_db: Session, async_client: Client, direct_client: Client\n"
            ") -> None:\n"
            "    pass\n"
            "def test_valid_proto(good_entity: HasId) -> None:\n"
            "    pass\n"
            "def test_bad_gen(session_db: str) -> None:\n"
            "    pass\n"
            "def test_bad_async_gen(async_client: str) -> None:\n"
            "    pass\n"
            "def test_bad_coro(direct_client: str) -> None:\n"
            "    pass\n"
            "def test_bad_proto(bad_entity: HasId) -> None:\n"
            "    pass\n"
            "def test_bad_typeddict(user_payload: OrderDict) -> None:\n"
            "    pass\n"
            "def test_bad_newtype(raw_int: UserId) -> None:\n"
            "    pass\n"
            "def test_bad_type_checking(secret: int) -> None:\n"
            "    pass\n"
            "def test_bad_builtin(tmp_path: str) -> None:\n"
            "    pass\n"
        ),
        "sub/conftest.py": (
            "import pytest\n"
            "from conftest import Animal, Dog\n"
            "# pinout: override\n"
            "@pytest.fixture\n"
            "def pet() -> Animal:\n"
            "    return Animal()\n"
            "# pinout: override\n"
            "@pytest.fixture\n"
            "def critter() -> Dog:\n"
            "    return Dog()\n"
        ),
    }


@pytest.mark.parametrize("backend", ["fast-ast", "mypy", "pyright"])
def test_check_type_contracts_all_backends(tmp_path: Path, backend: str) -> None:
    graph = _build_graph(tmp_path, _rich_contract_files())
    violations, used_backend, elapsed = check_type_contracts(graph, PinoutConfig(), backend=backend)

    assert used_backend == backend
    assert elapsed >= 0.0

    pin001 = [v for v in violations if v.code == "PIN001"]
    pin003 = [v for v in violations if v.code == "PIN003"]

    pin001_msgs = "\n".join(f"{v.file.name}:{v.lineno}: {v.message}" for v in pin001)
    assert len(pin001) == 8, f"Expected 8 PIN001 violations on {backend}, got:\n{pin001_msgs}"
    # Verify exact test_root.py line numbers for every mismatch (and none for valid tests).
    test_root_text = (tmp_path / "test_root.py").read_text(encoding="utf-8").splitlines()
    expected_bad_funcs = {
        "test_bad_gen",
        "test_bad_async_gen",
        "test_bad_coro",
        "test_bad_proto",
        "test_bad_typeddict",
        "test_bad_newtype",
        "test_bad_type_checking",
        "test_bad_builtin",
    }
    found_funcs = {test_root_text[v.lineno - 1].split("(")[0].removeprefix("def ") for v in pin001}
    assert found_funcs == expected_bad_funcs
    assert all(v.file == (tmp_path / "test_root.py").resolve() for v in pin001)

    assert len(pin003) == 1, f"Expected 1 PIN003 violation on {backend}, got: {pin003}"
    assert pin003[0].file == (tmp_path / "sub" / "conftest.py").resolve()
    assert "pet" in pin003[0].message


def test_check_type_contracts_liskov_consumer_count_and_config_flag(tmp_path: Path) -> None:
    graph = _build_graph(
        tmp_path,
        {
            "conftest.py": ("import pytest\n@pytest.fixture\ndef port() -> int: return 80\n"),
            "test_a.py": "def test_a(port: int) -> None: pass\n",
            "test_b.py": "def test_b(port: int) -> None: pass\n",
            "sub/conftest.py": (
                "import pytest\n"
                "# pinout: override\n"
                "@pytest.fixture\n"
                "def port() -> str: return '80'\n"
            ),
        },
    )
    violations, _, _ = check_type_contracts(graph, PinoutConfig(), backend="mypy")
    pin003 = [v for v in violations if v.code == "PIN003"]
    assert len(pin003) == 1
    assert "2" in pin003[0].message

    violations_fast, _, _ = check_type_contracts(graph, PinoutConfig(), backend="fast-ast")
    pin003_fast = [v for v in violations_fast if v.code == "PIN003"]
    assert len(pin003_fast) == 1
    assert "2" in pin003_fast[0].message

    disabled_cfg = PinoutConfig(enforce_liskov_overrides=False)
    violations_disabled, _, _ = check_type_contracts(graph, disabled_cfg, backend="mypy")
    assert [v for v in violations_disabled if v.code == "PIN003"] == []


def test_package_nominal_identity_passes_all_backends(tmp_path: Path) -> None:
    graph = _build_graph(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/conftest.py": (
                "import pytest\n"
                "class AuthenticatedUser:\n"
                "    name: str\n"
                "@pytest.fixture\n"
                "def current_user() -> AuthenticatedUser:\n"
                "    return AuthenticatedUser()\n"
            ),
            "pkg/test_auth.py": (
                "from pkg.conftest import AuthenticatedUser\n"
                "def test_user(current_user: AuthenticatedUser) -> None:\n"
                "    pass\n"
            ),
            "pkg/sub/__init__.py": "",
            "pkg/sub/test_rel.py": (
                "from ..conftest import AuthenticatedUser\n"
                "def test_rel(current_user: AuthenticatedUser) -> None:\n"
                "    pass\n"
            ),
        },
    )
    for backend in ("fast-ast", "mypy", "pyright"):
        violations, _, _ = check_type_contracts(graph, PinoutConfig(), backend=backend)
        assert violations == [], f"Unexpected violations on {backend}: {violations}"


def test_run_pyright_mocked_zero_indexed_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contracts = _write(tmp_path / "_pinout_contracts.py", "x = 1\n")
    other = tmp_path / "stubs" / "_pinout_m_0_conftest.pyi"
    payload = {
        "generalDiagnostics": [
            {
                "file": str(contracts),
                "severity": "error",
                "message": "bad type",
                "range": {
                    "start": {"line": 11, "character": 4},
                    "end": {"line": 11, "character": 9},
                },
            },
            {
                "file": str(contracts),
                "severity": "warning",
                "message": "ignore warning",
                "range": {"start": {"line": 5, "character": 0}, "end": {"line": 5, "character": 1}},
            },
            {
                "file": str(other),
                "severity": "error",
                "message": "ignore other file",
                "range": {"start": {"line": 2, "character": 0}, "end": {"line": 2, "character": 1}},
            },
        ]
    }
    monkeypatch.setattr("pytest_pinout.type_bridge.shutil.which", lambda _: "/usr/bin/pyright")
    monkeypatch.setattr(
        "pytest_pinout.type_bridge.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stdout=json.dumps(payload), stderr=""
        ),
    )

    assert run_pyright(contracts, tmp_path, tmp_path) == [(12, "bad type")]

    monkeypatch.setattr("pytest_pinout.type_bridge.shutil.which", lambda _: None)
    with pytest.raises(FileNotFoundError):
        run_pyright(contracts, tmp_path, tmp_path)


def test_run_mypy_mocked_one_indexed_ndjson_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contracts = _write(tmp_path / "_pinout_contracts.py", "x = 1\n")
    other = tmp_path / "stubs" / "_pinout_m_0_conftest.pyi"
    ndjson = "\n".join(
        [
            "",
            json.dumps(
                {
                    "file": "_pinout_contracts.py",
                    "line": 15,
                    "severity": "error",
                    "message": "incompatible type",
                }
            ),
            json.dumps(
                {
                    "file": "_pinout_contracts.py",
                    "line": 8,
                    "severity": "note",
                    "message": "ignore note",
                }
            ),
            json.dumps(
                {
                    "file": str(other),
                    "line": 3,
                    "severity": "error",
                    "message": "ignore stub error",
                }
            ),
        ]
    )
    monkeypatch.setattr("pytest_pinout.type_bridge.shutil.which", lambda _: "/usr/bin/mypy")
    monkeypatch.setattr(
        "pytest_pinout.type_bridge.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout=ndjson, stderr=""),
    )

    assert run_mypy(contracts, tmp_path, tmp_path) == [(15, "incompatible type")]

    monkeypatch.setattr("pytest_pinout.type_bridge.shutil.which", lambda _: None)
    with pytest.raises(FileNotFoundError):
        run_mypy(contracts, tmp_path, tmp_path)


def test_fast_ast_type_check_subtyping_and_ignores(tmp_path: Path) -> None:
    mod_file = tmp_path / "test_types.py"
    pin_file = tmp_path / "conftest.py"

    def _edge(
        name: str,
        prov_ann: str | None,
        cons_ann: str | None,
        *,
        cons_ignore: frozenset[str] = frozenset(),
        prov_ignore: frozenset[str] = frozenset(),
        lineno: int = 1,
    ) -> BindingEdge:
        pin = FixturePin(
            name=name,
            func_name=name,
            file=pin_file,
            lineno=lineno,
            scope="function",
            return_annotation=prov_ann,
            is_generator=False,
            is_async=False,
            ignore_codes=prov_ignore,
        )
        cons = ConsumerSocket(
            name=f"test_{name}",
            qualname=f"test_{name}",
            kind="test",
            file=mod_file,
            lineno=lineno,
            params=(ParamSpec(name=name, annotation=cons_ann),),
            ignore_codes=cons_ignore,
        )
        return BindingEdge(
            consumer=cons,
            param_name=name,
            param_annotation=cons_ann,
            provider=pin,
            resolution="conftest",
        )

    valid_edges = [
        _edge("i_to_f", "int", "float", lineno=1),
        _edge("b_to_i", "bool", "int", lineno=2),
        _edge("t_to_opt", "int", "int | None", lineno=3),
        _edge("list_to_seq", "list[int]", "Sequence[int]", lineno=4),
        _edge("list_to_seq_f", "list[int]", "Sequence[float]", lineno=5),
        _edge("dict_to_map", "dict[str, int]", "Mapping[str, float]", lineno=6),
        _edge("any_prov", "Any", "str", lineno=7),
        _edge("any_cons", "str", "Any", lineno=8),
        _edge("sub_to_base", "Child", "Base", lineno=9),
        _edge("deep_sub", "GrandChild", "Root", lineno=10),
        _edge("to_obj", "Child", "object", lineno=11),
        _edge("ignored_c", "int", "str", cons_ignore=frozenset({"PIN001"}), lineno=12),
        _edge("ignored_p", "int", "str", prov_ignore=frozenset({"PIN001"}), lineno=13),
        _edge("none_ann", None, "str", lineno=14),
    ]
    bad_edges = [
        _edge("f_to_i", "float", "int", lineno=20),
        _edge("opt_to_t", "int | None", "int", lineno=21),
        _edge("list_inv", "list[int]", "list[float]", lineno=22),
        _edge("base_to_sub", "Base", "Child", lineno=23),
    ]
    override_ignored = FixturePin(
        name="ov",
        func_name="ov",
        file=mod_file,
        lineno=30,
        scope="function",
        return_annotation="str",
        is_generator=False,
        is_async=False,
        ignore_codes=frozenset({"PIN003"}),
    )
    ancestor = FixturePin(
        name="ov",
        func_name="ov",
        file=pin_file,
        lineno=30,
        scope="function",
        return_annotation="int",
        is_generator=False,
        is_async=False,
    )
    mod = ModuleIndex(
        file=pin_file,
        is_conftest=True,
        class_bases={
            "Child": ("Base[int]", "Generic[T]"),
            "GrandChild": ("Child", "list[int]"),
            "Base": ("Root",),
            "CycleA": ("CycleB",),
            "CycleB": ("CycleA",),
        },
    )
    graph = ProjectGraph(
        root=tmp_path,
        modules={pin_file: mod},
        edges=[*valid_edges, *bad_edges],
        shadow_pairs=[(override_ignored, ancestor)],
    )
    violations = fast_ast_type_check(graph, PinoutConfig())
    assert [(v.code, v.lineno) for v in violations] == [
        ("PIN001", 20),
        ("PIN001", 21),
        ("PIN001", 22),
        ("PIN001", 23),
    ]


def test_check_type_contracts_auto_fallback_and_bad_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _build_graph(tmp_path, {"test_empty.py": "def test_ok() -> None: pass\n"})

    monkeypatch.setattr("pytest_pinout.type_bridge.shutil.which", lambda _: None)
    _, used, _ = check_type_contracts(graph, PinoutConfig(), backend="auto")
    assert used == "fast-ast"

    monkeypatch.setattr(
        "pytest_pinout.type_bridge.shutil.which",
        lambda name: "/usr/bin/mypy" if name == "mypy" else None,
    )
    monkeypatch.setattr(
        "pytest_pinout.type_bridge.run_mypy",
        lambda *args, **kwargs: [],
    )
    _, used, _ = check_type_contracts(graph, PinoutConfig(), backend="auto")
    assert used == "mypy"

    with pytest.raises(ValueError, match="Unsupported"):
        check_type_contracts(graph, PinoutConfig(), backend="unknown")


def test_subprocess_errors_raise_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contracts = _write(tmp_path / "_pinout_contracts.py", "x = 1\n")
    monkeypatch.setattr("pytest_pinout.type_bridge.shutil.which", lambda _: "/usr/bin/tool")
    monkeypatch.setattr(
        "pytest_pinout.type_bridge.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=["tool"], returncode=2, stdout="", stderr="boom"
        ),
    )
    with pytest.raises(RuntimeError, match="boom"):
        run_pyright(contracts, tmp_path, tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        run_mypy(contracts, tmp_path, tmp_path)


def test_auto_ignores_dict_key_error_check_and_unannotated_contracts(tmp_path: Path) -> None:
    graph = _build_graph(
        tmp_path,
        {
            "test_only.py": (
                "import pytest\n"
                "@pytest.fixture\n"
                "def mystery():\n"
                "    return 1\n"
                "def test_ok(mystery: int) -> None:\n"
                "    pass\n"
            ),
        },
    )
    for backend in ("fast-ast", "mypy", "pyright"):
        violations, _, _ = check_type_contracts(graph, PinoutConfig(), backend=backend)
        assert violations == []


def test_pinout_check_respects_ignore_codes_all_backends(tmp_path: Path) -> None:
    graph = _build_graph(
        tmp_path,
        {
            "conftest.py": ("import pytest\n@pytest.fixture\ndef num() -> int: return 1\n"),
            "test_ig.py": ("# pinout: ignore=PIN001\ndef test_ig(num: str) -> None: pass\n"),
            "sub/conftest.py": (
                "import pytest\n"
                "# pinout: override, ignore=PIN003\n"
                "@pytest.fixture\n"
                "def num() -> str: return 'x'\n"
            ),
        },
    )
    for backend in ("fast-ast", "mypy", "pyright"):
        violations, _, _ = check_type_contracts(graph, PinoutConfig(), backend=backend)
        assert violations == [], f"Expected ignored violations on {backend}, got {violations}"


def test_unwrap_annotation_edge_cases() -> None:
    assert unwrap_annotation_str("Generator") == "Any"
    assert unwrap_annotation_str("Coroutine[Any, Any]") == "Any"
    assert unwrap_annotation_str("'Iterator[int]'") == "int"
    assert unwrap_annotation_str("bad[syntax") == "bad[syntax"
    assert unwrap_annotation_str("Generator[()]") == "Any"


def test_fast_ast_literals_callables_unions_tuples_and_generics(tmp_path: Path) -> None:
    mod_file = tmp_path / "test_extra.py"
    pin_file = tmp_path / "conftest.py"

    def _edge(name: str, prov_ann: str, cons_ann: str, lineno: int) -> BindingEdge:
        pin = FixturePin(
            name=name,
            func_name=name,
            file=pin_file,
            lineno=lineno,
            scope="function",
            return_annotation=prov_ann,
            is_generator=False,
            is_async=False,
        )
        cons = ConsumerSocket(
            name=f"test_{name}",
            qualname=f"test_{name}",
            kind="test",
            file=mod_file,
            lineno=lineno,
            params=(ParamSpec(name=name, annotation=cons_ann),),
        )
        return BindingEdge(
            consumer=cons,
            param_name=name,
            param_annotation=cons_ann,
            provider=pin,
            resolution="conftest",
        )

    valid_edges = [
        _edge("lit_str", "Literal['a']", "str", 1),
        _edge("lit_sub", "Literal['a']", "Literal['a', 'b']", 2),
        _edge("lit_int", "Literal[1]", "float", 3),
        _edge("lit_bool", "Literal[True]", "int", 4),
        _edge("lit_bytes", "Literal[b'x']", "bytes", 5),
        _edge("lit_none", "Literal[None]", "None", 6),
        _edge("call_ok", "Callable[[int], str]", "Callable[[bool], object]", 7),
        _edge("call_dots", "Callable[..., int]", "Callable[[str], float]", 8),
        _edge("union_ok", "Union[int, bool]", "Optional[float]", 9),
        _edge("tup_fix", "tuple[int, bool]", "tuple[float, int]", 10),
        _edge("tup_var", "tuple[int, bool]", "tuple[float, ...]", 11),
        _edge("tup_vv", "tuple[int, ...]", "tuple[float, ...]", 12),
        _edge("tup_seq", "tuple[int, ...]", "Sequence[float]", 13),
        _edge("box_ok", "Box[int]", "Box[float]", 14),
        _edge("newtype_base", "UserId", "int", 15),
        _edge("td_map", "UserDict", "Mapping[str, Any]", 16),
        _edge("tv_ok", "T", "str", 17),
        _edge("raw_sub", "list[int]", "Sequence", 18),
        _edge("sub_from_raw", "list", "Sequence[int]", 19),
        _edge("map_cov", "dict[str, Sub]", "Mapping[str, Base]", 20),
    ]
    bad_edges = [
        _edge("lit_bool_vs_int", "Literal[True]", "Literal[1]", 30),
        _edge("str_vs_lit", "str", "Literal['a']", 31),
        _edge("call_arity", "Callable[[int], str]", "Callable[[int, str], str]", 32),
        _edge("call_ret", "Callable[[int], str]", "Callable[[int], int]", 33),
        _edge("tup_var_fix", "tuple[int, ...]", "tuple[int, int]", 34),
        _edge("box_bad", "Box[str]", "Box[int]", 35),
        _edge("box_arity", "Box[int]", "Box[int, str]", 36),
        _edge("newtype_other", "UserId", "OrderId", 37),
        _edge("none_to_sub", "None", "Sequence[int]", 38),
        _edge("cycle_bad", "CycleA", "Unrelated", 39),
        _edge("list_to_set", "list[int]", "set[int]", 40),
        _edge("dict_kv_bad", "dict[str, int]", "dict[int, bytes]", 41),
        _edge("dict_val_bad", "dict[str, int]", "dict[str, str]", 42),
        _edge("dict_inv_sub", "dict[str, Sub]", "dict[str, Base]", 43),
    ]
    mod = ModuleIndex(
        file=pin_file,
        is_conftest=True,
        imports_source=[
            "from typing import NewType, TypeVar, TypedDict",
            "UserId = NewType('UserId', int)",
            "OrderId = NewType('OrderId', int)",
            "T = TypeVar('T')",
        ],
        class_bases={
            "UserDict": ("TypedDict",),
            "Sub": ("Base",),
            "CycleA": ("CycleB",),
            "CycleB": ("CycleA",),
        },
    )
    graph = ProjectGraph(
        root=tmp_path,
        modules={pin_file: mod},
        edges=[*valid_edges, *bad_edges],
    )
    violations = fast_ast_type_check(graph, PinoutConfig())
    assert [(v.code, v.lineno) for v in violations] == [("PIN001", line) for line in range(30, 44)]


def test_synthesize_bridge_relative_imports_nested_classes_and_fallback(tmp_path: Path) -> None:
    _write(tmp_path / "src" / "README.txt", "")
    graph = _build_graph(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/helpers.py": "class Helper:\n    pass\n",
            "pkg/conftest.py": (
                "from typing import NewType\n"
                "import pytest\n"
                "Token = NewType('Token', str)\n"
                "@pytest.fixture\n"
                "def tok() -> Token:\n"
                "    return Token('x')\n"
            ),
            "pkg/test_rel.py": (
                "from . import helpers\n"
                "from .helpers import Helper\n"
                "from .conftest import Token\n"
                "def test_rel(tok: Token) -> None: pass\n"
            ),
            "plain/conftest.py": (
                "from dataclasses import dataclass\n"
                "import pytest\n"
                "class Outer:\n"
                "    TAG = 'v1'\n"
                "    class Inner:\n"
                "        x: int\n"
                "    @staticmethod\n"
                "    def make(a: int) -> str:\n"
                "        return str(a)\n"
                "@pytest.fixture\n"
                "def outer() -> Outer: return Outer()\n"
            ),
            "plain/sub/test_star.py": (
                "from conftest import *\ndef test_s(outer: Outer) -> None: pass\n"
            ),
        },
    )
    # Add a synthetic class with no module_source to hit class fallback.
    fallback_file = tmp_path / "plain" / "test_fb.py"
    _write(fallback_file, "")
    graph.modules[fallback_file.resolve()] = ModuleIndex(
        file=fallback_file.resolve(),
        is_conftest=False,
        local_classes=["GhostBase"],
        class_bases={"GhostBase": ("object",)},
    )
    cache_dir = tmp_path / ".pinout_cache"
    contracts_path, _, _ = synthesize_bridge(graph, cache_dir)
    assert contracts_path.exists()
    pkg_test_stub = next((cache_dir / "stubs").glob("*_test_rel.pyi")).read_text(encoding="utf-8")
    assert "from pkg import helpers as helpers" in pkg_test_stub
    assert "from pkg.helpers import Helper" in pkg_test_stub
    plain_cf_stub = next(
        p.read_text(encoding="utf-8")
        for p in (cache_dir / "stubs").glob("*_conftest.pyi")
        if "class Outer:" in p.read_text(encoding="utf-8")
    )
    assert "class Inner:" in plain_cf_stub
    assert "def make(a: int) -> str: ..." in plain_cf_stub
    fb_stub = next((cache_dir / "stubs").glob("*_test_fb.pyi")).read_text(encoding="utf-8")
    assert "class GhostBase(object): ..." in fb_stub


def test_run_pyright_invalid_json_and_mypy_malformed_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "src").mkdir()
    contracts = _write(tmp_path / "_pinout_contracts.py", "x = 1\n")
    monkeypatch.setenv("MYPYPATH", "/existing/path")
    monkeypatch.setattr("pytest_pinout.type_bridge.shutil.which", lambda _: "/usr/bin/tool")
    monkeypatch.setattr(
        "pytest_pinout.type_bridge.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="{bad json", stderr=""),
    )
    with pytest.raises(RuntimeError, match="invalid JSON"):
        run_pyright(contracts, tmp_path, tmp_path)

    captured_env: dict[str, str] = {}

    def _fake_mypy_run(*args: object, **kwargs: object) -> SimpleNamespace:
        env = kwargs.get("env")
        if isinstance(env, dict):
            captured_env.update({str(k): str(v) for k, v in env.items()})
        return SimpleNamespace(
            returncode=1,
            stdout="not-json\n"
            + json.dumps(
                {"file": "_pinout_contracts.py", "line": 4, "severity": "error", "message": "err"}
            )
            + "\n",
            stderr="",
        )

    monkeypatch.setattr("pytest_pinout.type_bridge.subprocess.run", _fake_mypy_run)
    assert run_mypy(contracts, tmp_path, tmp_path) == [(4, "err")]
    assert "/existing/path" in captured_env["MYPYPATH"]
    assert str((tmp_path / "src").resolve()) in captured_env["MYPYPATH"]


def test_manifest_and_stub_edge_cases(tmp_path: Path) -> None:
    bad_syntax_pin = FixturePin(
        name="bad_syn",
        func_name="bad_syn",
        file=Path("<plugin:weird>"),
        lineno=0,
        scope="function",
        return_annotation="bad[syntax",
        is_generator=False,
        is_async=False,
        plugin_name="weird",
    )
    missing_mod_pin = FixturePin(
        name="missing_mod",
        func_name="missing_mod",
        file=Path("<plugin:missing>"),
        lineno=0,
        scope="function",
        return_annotation="totally_missing_lib.Thing",
        is_generator=False,
        is_async=False,
        plugin_name="missing",
    )
    callable_pin = FixturePin(
        name="custom_cb",
        func_name="custom_cb",
        file=Path("<plugin:cb>"),
        lineno=0,
        scope="function",
        return_annotation="Callable[[int], str]",
        is_generator=False,
        is_async=False,
        plugin_name="cb",
    )
    graph = _build_graph(
        tmp_path,
        {
            "conftest.py": (
                "from __future__ import annotations\n"
                "from typing import NewType\n"
                "import pytest\n"
                "MyId = NewType('MyId', int)\n"
                "class BaseItem:\n"
                "    pass\n"
                "@pytest.fixture\n"
                "def base_item() -> BaseItem: return BaseItem()\n"
            ),
            "sub/conftest.py": (
                "from conftest import BaseItem, MyId\n"
                "import pytest\n"
                "# pinout: override\n"
                "@pytest.fixture\n"
                "def base_item() -> BaseItem: return BaseItem()\n"
            ),
            "sub/test_m.py": (
                "from typing import Any\n"
                "def test_m(\n"
                "    event_loop: Any,\n"
                "    record_property: Any,\n"
                "    bad_syn: Any,\n"
                "    missing_mod: Any,\n"
                "    custom_cb: Any,\n"
                ") -> None: pass\n"
            ),
            "orphan/test_orphan.py": ("from conftest import Missing\ndef test_o() -> None: pass\n"),
            "pkg/__init__.py": "",
            "pkg/sub/__init__.py": "",
            "pkg/sub/test_unindexed.py": (
                "from ..other_mod import Thing\ndef test_u() -> None: pass\n"
            ),
        },
        extra_manifests={
            "bad_syn": bad_syntax_pin,
            "missing_mod": missing_mod_pin,
            "custom_cb": callable_pin,
        },
    )
    cache_dir = tmp_path / ".pinout_cache"
    synthesize_bridge(graph, cache_dir)
    builtins_stub = (cache_dir / "stubs" / "_pinout_builtins.pyi").read_text(encoding="utf-8")
    assert "import asyncio" in builtins_stub
    assert "from collections.abc import Callable" in builtins_stub
    assert "totally_missing_lib" not in builtins_stub
    unindexed_stub = next((cache_dir / "stubs").glob("*_test_unindexed.pyi")).read_text(
        encoding="utf-8"
    )
    assert "from pkg.other_mod import Thing" in unindexed_stub
    sub_cf_stub = next(
        p.read_text(encoding="utf-8")
        for p in (cache_dir / "stubs").glob("*_conftest.pyi")
        if "BaseItem, MyId" in p.read_text(encoding="utf-8")
    )
    assert "from _pinout_m_" in sub_cf_stub
    # Check fast-ast Liskov disabled and empty/None edges.
    assert fast_ast_type_check(graph, PinoutConfig(enforce_liskov_overrides=False)) == []
    # Check auto selection with pyright available (mocked).
    monkeypatch_free_graph = _build_graph(tmp_path / "mini", {"test_x.py": "def test_x(): pass\n"})
    violations, used, _ = check_type_contracts(
        monkeypatch_free_graph, PinoutConfig(), backend="auto"
    )
    assert used == "pyright"
    assert violations == []


def test_run_mypy_isolates_from_target_repo_config(tmp_path: Path) -> None:
    _write(
        tmp_path / "pyproject.toml",
        '[tool.mypy]\ndisable_error_code = ["arg-type"]\nignore_errors = true\n',
    )
    graph = _build_graph(
        tmp_path,
        {
            "conftest.py": "import pytest\n@pytest.fixture\ndef count() -> int: return 1\n",
            "test_cfg.py": "def test_cfg(count: str) -> None: pass\n",
        },
    )
    violations, used, _ = check_type_contracts(graph, PinoutConfig(), backend="mypy")
    assert used == "mypy"
    assert len(violations) == 1
    assert violations[0].code == "PIN001"
    assert (tmp_path / ".pinout_cache" / "mypy.ini").is_file()
