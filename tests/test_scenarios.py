"""Comprehensive end-to-end bespoke scenario suite covering PIN001-PIN007 and edge cases."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pytest_pinout.auditor import audit_project
from pytest_pinout.cli import main
from pytest_pinout.manifests import write_plugin_manifests
from pytest_pinout.model import FixturePin


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _run_pytest_subprocess(root: Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", *extra_args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_pinout_check(
    root: Path,
    *extra_args: str,
) -> tuple[int, dict[str, object]]:
    proc = subprocess.run(
        ["pinout", "check", "--root", str(root), "--format", "json", *extra_args],
        capture_output=True,
        text=True,
        check=False,
    )
    payload = json.loads(proc.stdout)
    return proc.returncode, payload


# ---------------------------------------------------------------------------
# 1. PIN001 static: mypy, pyright, fast-ast with rich typing constructs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["mypy", "pyright"])
def test_scenario_pin001_static_rich_typing_and_duplicate_conftests(
    tmp_path: Path,
    backend: str,
) -> None:
    """PIN001 across duplicate conftest.py (no __init__.py), Protocol, TypedDict, NewType,
    TypeAlias, TYPE_CHECKING, Generator/AsyncGenerator/Coroutine, name=, pytest_plugins,
    and direct vs indirect @pytest.mark.parametrize.
    """
    _write(
        tmp_path / "pyproject.toml",
        "[tool.pinout]\n"
        f"type_checker = '{backend}'\n"
        "strict_shadowing = false\n"
        "require_fixture_annotations = 'off'\n",
    )
    _write(
        tmp_path / "shared_types.py",
        "from typing import NewType, Protocol, TypeAlias, TypedDict\n\n"
        "UserId = NewType('UserId', int)\n"
        "ScoreMap: TypeAlias = dict[str, int]\n\n"
        "class Repo(Protocol):\n"
        "    def fetch(self, uid: UserId) -> str: ...\n\n"
        "class Payload(TypedDict):\n"
        "    name: str\n"
        "    active: bool\n\n"
        "class ConcreteRepo:\n"
        "    def fetch(self, uid: UserId) -> str:\n"
        "        return f'user-{uid}'\n",
    )
    _write(
        tmp_path / "plugin_mod.py",
        "import pytest\n\n@pytest.fixture\ndef plugin_token() -> str:\n    return 'tok-1'\n",
    )
    _write(
        tmp_path / "conftest.py",
        "from __future__ import annotations\n"
        "from collections.abc import AsyncGenerator, Coroutine, Generator\n"
        "from typing import TYPE_CHECKING, Any\n"
        "import pytest\n"
        "from shared_types import ConcreteRepo, Payload, Repo, ScoreMap, UserId\n\n"
        "if TYPE_CHECKING:\n"
        "    from shared_types import Repo as TCRepo\n\n"
        "pytest_plugins = ['plugin_mod']\n\n"
        "@pytest.fixture\n"
        "def repo() -> Generator[ConcreteRepo, None, None]:\n"
        "    yield ConcreteRepo()\n\n"
        "@pytest.fixture\n"
        "async def async_uid() -> AsyncGenerator[UserId, None]:\n"
        "    yield UserId(7)\n\n"
        "@pytest.fixture\n"
        "def coro_scores() -> Coroutine[Any, Any, ScoreMap]:\n"
        "    async def _make() -> ScoreMap:\n"
        "        return {'a': 1}\n"
        "    return _make()\n\n"
        "@pytest.fixture(name='payload')\n"
        "def make_payload() -> Payload:\n"
        "    return {'name': 'ada', 'active': True}\n\n"
        "@pytest.fixture\n"
        "def raw_label(request: pytest.FixtureRequest) -> str:\n"
        "    return str(request.param)\n",
    )
    # Two sibling packages WITHOUT __init__.py, each with their own conftest.py
    _write(
        tmp_path / "svc_a" / "conftest.py",
        "import pytest\n\n@pytest.fixture\ndef endpoint() -> str:\n    return '/a'\n",
    )
    _write(
        tmp_path / "svc_a" / "test_a.py",
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "import pytest\n"
        "from shared_types import Payload, Repo, ScoreMap, UserId\n\n"
        "if TYPE_CHECKING:\n"
        "    from shared_types import Repo as TCRepo\n\n"
        "def test_valid_contracts(\n"
        "    repo: Repo,\n"
        "    async_uid: UserId,\n"
        "    coro_scores: ScoreMap,\n"
        "    payload: Payload,\n"
        "    plugin_token: str,\n"
        "    endpoint: str,\n"
        ") -> None:\n"
        "    assert repo.fetch(async_uid)\n"
        "    assert coro_scores and payload and plugin_token and endpoint\n\n"
        "def test_tc_repo_valid(repo: TCRepo) -> None:\n"
        "    assert repo\n\n"
        "@pytest.mark.parametrize('plugin_token', [123])\n"
        "def test_direct_parametrize_skips_pin001(plugin_token: int) -> None:\n"
        "    assert plugin_token == 123\n\n"
        "@pytest.mark.parametrize('raw_label', ['ok'], indirect=True)\n"
        "def test_indirect_parametrize_mismatch(raw_label: int) -> None:\n"
        "    assert raw_label\n",
    )
    _write(
        tmp_path / "svc_b" / "conftest.py",
        "import pytest\n\n@pytest.fixture\ndef endpoint() -> int:\n    return 404\n",
    )
    _write(
        tmp_path / "svc_b" / "test_b.py",
        "def test_endpoint_mismatch(endpoint: str) -> None:\n"
        "    assert endpoint\n\n"
        "def test_plugin_token_mismatch(plugin_token: int) -> None:\n"
        "    assert plugin_token\n",
    )

    code, payload = _run_pinout_check(tmp_path)
    assert code == 1
    summary = payload["summary"]
    assert isinstance(summary, dict)
    assert summary["backend_used"] == backend
    violations = payload["violations"]
    assert isinstance(violations, list)
    pin001 = [v for v in violations if v["code"] == "PIN001"]

    matched_files_lines = {(v["file"], v["lineno"]) for v in pin001}
    assert matched_files_lines == {
        ("svc_a/test_a.py", 28),
        ("svc_b/test_b.py", 1),
        ("svc_b/test_b.py", 4),
    }


def test_scenario_pin001_fast_ast_in_graph_typing_and_duplicate_conftests(
    tmp_path: Path,
) -> None:
    """Verify fast-ast on in-graph Protocol, TypedDict, NewType, TypeAlias, TYPE_CHECKING,
    Generator/AsyncGenerator/Coroutine, name=, pytest_plugins, duplicate conftests, and
    direct vs indirect parametrize.
    """
    _write(
        tmp_path / "pyproject.toml",
        "[tool.pinout]\n"
        "type_checker = 'fast-ast'\n"
        "strict_shadowing = false\n"
        "require_fixture_annotations = 'off'\n",
    )
    _write(
        tmp_path / "plugin_mod.py",
        "import pytest\n\n@pytest.fixture\ndef plugin_token() -> str:\n    return 'tok-1'\n",
    )
    _write(
        tmp_path / "conftest.py",
        "from __future__ import annotations\n"
        "from collections.abc import AsyncGenerator, Coroutine, Generator\n"
        "from typing import TYPE_CHECKING, Any, NewType, Protocol, TypeAlias, TypedDict\n"
        "import pytest\n\n"
        "pytest_plugins = ['plugin_mod']\n\n"
        "UserId = NewType('UserId', int)\n"
        "ScoreMap: TypeAlias = dict[str, int]\n\n"
        "class Repo(Protocol):\n"
        "    def fetch(self, uid: UserId) -> str: ...\n\n"
        "class Payload(TypedDict):\n"
        "    name: str\n\n"
        "class ConcreteRepo:\n"
        "    def fetch(self, uid: UserId) -> str:\n"
        "        return str(uid)\n\n"
        "if TYPE_CHECKING:\n"
        "    class Deferred:\n"
        "        pass\n\n"
        "@pytest.fixture\n"
        "def repo() -> Generator[ConcreteRepo, None, None]:\n"
        "    yield ConcreteRepo()\n\n"
        "@pytest.fixture\n"
        "async def async_uid() -> AsyncGenerator[UserId, None]:\n"
        "    yield UserId(1)\n\n"
        "@pytest.fixture\n"
        "def coro_scores() -> Coroutine[Any, Any, ScoreMap]:\n"
        "    async def _m() -> ScoreMap:\n"
        "        return {'a': 1}\n"
        "    return _m()\n\n"
        "@pytest.fixture(name='payload')\n"
        "def make_payload() -> Payload:\n"
        "    return {'name': 'ada'}\n\n"
        "@pytest.fixture\n"
        "def deferred_item() -> Deferred:\n"
        "    return Deferred()\n\n"
        "@pytest.fixture\n"
        "def raw_label(request: pytest.FixtureRequest) -> str:\n"
        "    return str(request.param)\n",
    )
    _write(
        tmp_path / "svc_a" / "conftest.py",
        "import pytest\n\n@pytest.fixture\ndef endpoint() -> str:\n    return '/a'\n",
    )
    _write(
        tmp_path / "svc_a" / "test_a.py",
        "import pytest\n\n"
        "def test_ok(\n"
        "    repo: Repo,\n"
        "    async_uid: UserId,\n"
        "    coro_scores: ScoreMap,\n"
        "    payload: Payload,\n"
        "    deferred_item: Deferred,\n"
        "    plugin_token: str,\n"
        "    endpoint: str,\n"
        ") -> None:\n"
        "    assert repo and async_uid and coro_scores and payload\n"
        "    assert deferred_item and plugin_token and endpoint\n\n"
        "@pytest.mark.parametrize('plugin_token', [123])\n"
        "def test_direct_param(plugin_token: int) -> None:\n"
        "    assert plugin_token == 123\n\n"
        "@pytest.mark.parametrize('raw_label', ['ok'], indirect=True)\n"
        "def test_indirect_bad(raw_label: int) -> None:\n"
        "    assert raw_label\n",
    )
    _write(
        tmp_path / "svc_b" / "conftest.py",
        "import pytest\n\n@pytest.fixture\ndef endpoint() -> int:\n    return 404\n",
    )
    _write(
        tmp_path / "svc_b" / "test_b.py",
        "def test_bad_ep(endpoint: str) -> None:\n    assert endpoint\n\n"
        "def test_bad_tok(plugin_token: int) -> None:\n    assert plugin_token\n",
    )

    code, payload = _run_pinout_check(tmp_path)
    assert code == 1
    violations = payload["violations"]
    assert isinstance(violations, list)
    pin001 = [v for v in violations if v["code"] == "PIN001"]
    assert {(v["file"], v["lineno"]) for v in pin001} == {
        ("svc_a/test_a.py", 20),
        ("svc_b/test_b.py", 1),
        ("svc_b/test_b.py", 4),
    }


# ---------------------------------------------------------------------------
# 2. PIN001 runtime: strict, warn, beartype, 50k O(1) sampling, TYPE_CHECKING
#    deferral, and dynamic getfixturevalue -> static orphan feedback loop
# ---------------------------------------------------------------------------


def test_scenario_pin001_runtime_modes_sampling_beartype_and_dynamic_edges(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "conftest.py",
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "import pytest\n\n"
        "if TYPE_CHECKING:\n"
        "    class OnlyAtTypeCheck:\n"
        "        pass\n\n"
        "@pytest.fixture\n"
        "def bad_provider() -> int:\n"
        "    return 'not-an-int'\n\n"
        "@pytest.fixture\n"
        "def big_list() -> list[int]:\n"
        "    return list(range(50_000))\n\n"
        "@pytest.fixture\n"
        "def deferred_fix() -> OnlyAtTypeCheck:\n"
        "    return object()\n\n"
        "@pytest.fixture\n"
        "def dyn_secret() -> str:\n"
        "    return 's3cr3t'\n",
    )
    _write(
        tmp_path / "test_runtime_scenarios.py",
        "from __future__ import annotations\n"
        "import pytest\n\n"
        "def test_bad(bad_provider: int) -> None:\n"
        "    assert bad_provider == 'not-an-int'\n\n"
        "def test_big(big_list: list[int]) -> None:\n"
        "    assert len(big_list) == 50_000\n\n"
        "def test_deferred(deferred_fix) -> None:\n"
        "    assert deferred_fix is not None\n\n"
        "def test_dynamic(request: pytest.FixtureRequest) -> None:\n"
        "    assert request.getfixturevalue('dyn_secret') == 's3cr3t'\n",
    )

    # Warn mode: records PIN001, defers TYPE_CHECKING forward ref, records dynamic edge, exits 0
    warn_json = tmp_path / "warn.json"
    start = time.perf_counter()
    warn_proc = _run_pytest_subprocess(tmp_path, "--pinout=warn", "--pinout-json", str(warn_json))
    elapsed = time.perf_counter() - start
    assert warn_proc.returncode == 0, warn_proc.stdout + warn_proc.stderr
    assert elapsed < 15.0
    assert "deferred_to_static=" in warn_proc.stdout
    warn_data = json.loads(warn_json.read_text(encoding="utf-8"))
    assert any(v["code"] == "PIN001" for v in warn_data["violations"])

    # Strict mode: fails test suite on runtime PIN001
    strict_proc = _run_pytest_subprocess(tmp_path, "--pinout=strict")
    assert strict_proc.returncode != 0
    assert "PIN001" in strict_proc.stdout + strict_proc.stderr

    # Beartype mode: also catches runtime mismatch cleanly
    beartype_json = tmp_path / "beartype.json"
    bear_proc = _run_pytest_subprocess(
        tmp_path,
        "--pinout=warn",
        "--pinout-beartype",
        "--pinout-json",
        str(beartype_json),
    )
    assert bear_proc.returncode == 0, bear_proc.stdout + bear_proc.stderr
    bear_data = json.loads(beartype_json.read_text(encoding="utf-8"))
    assert bear_data["summary"]["backend_used"] == "runtime-beartype"
    assert any(v["code"] == "PIN001" for v in bear_data["violations"])

    # Dynamic edge cache written by runtime run feeds back into static orphan detection
    dyn_cache = tmp_path / ".pinout_cache" / "dynamic_edges.json"
    assert dyn_cache.is_file()
    dyn_payload = json.loads(dyn_cache.read_text(encoding="utf-8"))
    assert any("dyn_secret" in names for names in dyn_payload.values())

    _write(
        tmp_path / "pyproject.toml",
        "[tool.pinout]\nfail_on_unused = true\nrequire_fixture_annotations = 'off'\n",
    )
    code, static_payload = _run_pinout_check(tmp_path, "--fast")
    violations = static_payload["violations"]
    assert isinstance(violations, list)
    orphan_msgs = [
        v["message"] for v in violations if v["code"] == "PIN007" and "unused" in v["message"]
    ]
    assert not any("dyn_secret" in msg for msg in orphan_msgs), (code, orphan_msgs)


# ---------------------------------------------------------------------------
# 3. PIN002: accidental shadow vs # pinout: override vs @pinout.override
#    + bundled plugin fallback regression (db vs tmp_path vs cached plugin)
# ---------------------------------------------------------------------------


def test_scenario_pin002_shadowing_and_override_markers(tmp_path: Path) -> None:
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def service() -> str:\n"
        "    return 'base'\n\n"
        "@pytest.fixture\n"
        "def auth() -> str:\n"
        "    return 'base-auth'\n\n"
        "@pytest.fixture\n"
        "def token_cache() -> str:\n"
        "    return 'base-cache'\n",
    )
    _write(
        tmp_path / "sub" / "conftest.py",
        "import pytest\n"
        "import pytest_pinout as pinout\n\n"
        "@pytest.fixture\n"
        "def service() -> str:\n"
        "    return 'accidental'\n\n"
        "# pinout: override\n"
        "@pytest.fixture\n"
        "def auth() -> str:\n"
        "    return 'comment-override'\n\n"
        "@pinout.override\n"
        "@pytest.fixture\n"
        "def token_cache() -> str:\n"
        "    return 'decorator-override'\n",
    )
    _write(
        tmp_path / "sub" / "test_shadow.py",
        "def test_all(service: str, auth: str, token_cache: str) -> None:\n"
        "    assert service and auth and token_cache\n",
    )

    code, payload = _run_pinout_check(tmp_path, "--fast")
    assert code == 1
    violations = payload["violations"]
    assert isinstance(violations, list)
    pin002 = [v for v in violations if v["code"] == "PIN002"]
    assert len(pin002) == 1
    assert "service" in pin002[0]["message"]


@pytest.mark.parametrize("backend", ["fast-ast", "mypy", "pyright"])
def test_scenario_pin002_pin003_bundled_fallback_ignored_but_builtin_and_cached_enforced(
    tmp_path: Path,
    backend: str,
) -> None:
    """Mandatory regression test:
    - Defining `db() -> Iterator[str]` in a plain project (shadowing uninstalled bundled
      fallback `<plugin:pytest-django>`) must NOT emit PIN002 or PIN003.
    - Overriding built-in `tmp_path() -> str` (is_builtin=True) MUST emit PIN002 and PIN003.
    - Overriding a cached installed plugin fixture (real file path, not `<plugin:...>`)
      MUST emit PIN002 and PIN003.
    """
    fake_plugin_file = tmp_path / "site_pkg" / "fake_plugin.py"
    _write(fake_plugin_file, "def cached_client() -> int:\n    return 1\n")
    write_plugin_manifests(
        tmp_path / ".pinout_cache" / "plugin_manifests.json",
        {
            "cached_client": FixturePin(
                name="cached_client",
                func_name="cached_client",
                file=fake_plugin_file,
                lineno=1,
                scope="function",
                return_annotation="int",
                is_generator=False,
                is_async=False,
                visibility="public",
                visibility_explicit=True,
                is_builtin=False,
                plugin_name="fake-plugin",
            )
        },
    )
    _write(
        tmp_path / "conftest.py",
        "from collections.abc import Iterator\n"
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def db() -> Iterator[str]:\n"
        "    yield 'sqlite:///:memory:'\n\n"
        "@pytest.fixture\n"
        "def tmp_path() -> str:\n"
        "    return '/override'\n\n"
        "@pytest.fixture\n"
        "def cached_client() -> str:\n"
        "    return 'wrong-type'\n",
    )
    _write(
        tmp_path / "test_fallback.py",
        "def test_uses(db: str, tmp_path: str, cached_client: str) -> None:\n"
        "    assert db and tmp_path and cached_client\n",
    )

    result, _graph = audit_project(tmp_path, type_checker=backend)
    pin002_names = [v.message for v in result.violations if v.code == "PIN002"]
    pin003_names = [v.message for v in result.violations if v.code == "PIN003"]

    assert not any("'db'" in msg for msg in pin002_names), pin002_names
    assert not any("'db'" in msg for msg in pin003_names), pin003_names
    assert any("'tmp_path'" in msg for msg in pin002_names), pin002_names
    assert any("'tmp_path'" in msg for msg in pin003_names), pin003_names
    assert any("'cached_client'" in msg for msg in pin002_names), pin002_names
    assert any("'cached_client'" in msg for msg in pin003_names), pin003_names


# ---------------------------------------------------------------------------
# 4. PIN003: Liskov override mismatch (with consumer count) vs valid subclass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["mypy", "pyright"])
def test_scenario_pin003_liskov_mismatch_and_valid_subclass(
    tmp_path: Path,
    backend: str,
) -> None:
    _write(
        tmp_path / "models.py",
        "class Animal:\n    pass\n\nclass Dog(Animal):\n    pass\n",
    )
    _write(
        tmp_path / "conftest.py",
        "import pytest\n"
        "from models import Animal\n\n"
        "@pytest.fixture\n"
        "def pet() -> Animal:\n"
        "    return Animal()\n\n"
        "@pytest.fixture\n"
        "def badge() -> int:\n"
        "    return 1\n",
    )
    _write(
        tmp_path / "test_parent.py",
        "from models import Animal\n\n"
        "def test_p1(pet: Animal, badge: int) -> None:\n    assert pet and badge\n\n"
        "def test_p2(badge: int) -> None:\n    assert badge == 1\n",
    )
    _write(
        tmp_path / "sub" / "conftest.py",
        "import pytest\n"
        "import pytest_pinout as pinout\n"
        "from models import Dog\n\n"
        "@pinout.override\n"
        "@pytest.fixture\n"
        "def pet() -> Dog:\n"
        "    return Dog()\n\n"
        "@pinout.override\n"
        "@pytest.fixture\n"
        "def badge() -> str:\n"
        "    return 'not-int'\n",
    )
    _write(
        tmp_path / "sub" / "test_sub.py",
        "from models import Dog\n\n"
        "def test_s(pet: Dog, badge: str) -> None:\n    assert pet and badge\n",
    )

    code, payload = _run_pinout_check(tmp_path, "--type-checker", backend)
    assert code == 1
    violations = payload["violations"]
    assert isinstance(violations, list)
    pin003 = [v for v in violations if v["code"] == "PIN003"]
    assert len(pin003) == 1
    assert "badge" in pin003[0]["message"]
    assert "2 consumer(s)" in pin003[0]["message"]


def test_scenario_pin003_fast_ast_in_graph_subclass_liskov(tmp_path: Path) -> None:
    """Verify fast-ast Liskov override checking with in-graph class hierarchy."""
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n"
        "class Animal:\n    pass\n\n"
        "class Dog(Animal):\n    pass\n\n"
        "@pytest.fixture\n"
        "def pet() -> Animal:\n"
        "    return Animal()\n\n"
        "@pytest.fixture\n"
        "def badge() -> int:\n"
        "    return 1\n",
    )
    _write(
        tmp_path / "test_parent.py",
        "def test_p1(pet: Animal, badge: int) -> None:\n    assert pet and badge\n\n"
        "def test_p2(badge: int) -> None:\n    assert badge == 1\n",
    )
    _write(
        tmp_path / "sub" / "conftest.py",
        "import pytest\n"
        "import pytest_pinout as pinout\n\n"
        "@pinout.override\n"
        "@pytest.fixture\n"
        "def pet() -> Dog:\n"
        "    return Dog()\n\n"
        "@pinout.override\n"
        "@pytest.fixture\n"
        "def badge() -> str:\n"
        "    return 'not-int'\n",
    )
    _write(
        tmp_path / "sub" / "test_sub.py",
        "def test_s(pet: Dog, badge: str) -> None:\n    assert pet and badge\n",
    )

    code, payload = _run_pinout_check(tmp_path, "--fast")
    assert code == 1
    violations = payload["violations"]
    assert isinstance(violations, list)
    pin003 = [v for v in violations if v["code"] == "PIN003"]
    assert len(pin003) == 1
    assert "badge" in pin003[0]["message"]
    assert "2 consumer(s)" in pin003[0]["message"]


# ---------------------------------------------------------------------------
# 5. PIN004: private _, local, subtree cross-dir, deprecated warning, public
# ---------------------------------------------------------------------------


def test_scenario_pin004_visibility_boundaries_and_deprecation(tmp_path: Path) -> None:
    _write(
        tmp_path / "pkg_a" / "conftest.py",
        "import pytest\n"
        "import pytest_pinout as pinout\n\n"
        "@pytest.fixture\n"
        "def _internal() -> str:\n"
        "    return 'priv'\n\n"
        "@pinout.visibility('local')\n"
        "@pytest.fixture\n"
        "def local_only() -> str:\n"
        "    return 'loc'\n\n"
        "@pinout.visibility('subtree')\n"
        "@pytest.fixture\n"
        "def subtree_only() -> str:\n"
        "    return 'sub'\n\n"
        "@pinout.visibility('public')\n"
        "@pytest.fixture\n"
        "def public_api() -> str:\n"
        "    return 'pub'\n\n"
        "@pinout.deprecated\n"
        "@pytest.fixture\n"
        "def old_fix() -> str:\n"
        "    return 'old'\n",
    )
    # Cross-directory access via pytest_plugins triggers subtree/local breaches
    _write(
        tmp_path / "pkg_b" / "conftest.py",
        "pytest_plugins = ['pkg_a.conftest']\n",
    )
    _write(
        tmp_path / "pkg_b" / "test_cross.py",
        "def test_breaches(\n"
        "    _internal: str,\n"
        "    local_only: str,\n"
        "    subtree_only: str,\n"
        "    public_api: str,\n"
        "    old_fix: str,\n"
        ") -> None:\n"
        "    assert _internal and local_only and subtree_only and public_api and old_fix\n",
    )

    code, payload = _run_pinout_check(tmp_path, "--fast")
    assert code == 1
    violations = payload["violations"]
    assert isinstance(violations, list)
    pin004 = [v for v in violations if v["code"] == "PIN004"]

    errors = [v for v in pin004 if v["severity"] == "error"]
    warnings = [v for v in pin004 if v["severity"] == "warning"]
    assert any("'_internal'" in v["message"] for v in errors)
    assert any("'local_only'" in v["message"] for v in errors)
    assert any("'subtree_only'" in v["message"] for v in errors)
    assert not any("'public_api'" in v["message"] for v in pin004)
    assert any("'old_fix'" in v["message"] for v in warnings)


# ---------------------------------------------------------------------------
# 6. PIN005: scope inversion vs request polymorphism vs dynamic scope vs super
# ---------------------------------------------------------------------------


def test_scenario_pin005_scope_inversion_and_exemptions(tmp_path: Path) -> None:
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n"
        "def _choose_scope(fixture_name: str, config: pytest.Config) -> str:\n"
        "    return 'session'\n\n"
        "@pytest.fixture(scope='function')\n"
        "def narrow() -> str:\n"
        "    return 'fn'\n\n"
        "@pytest.fixture(scope='session')\n"
        "def wide_bad(narrow: str) -> str:\n"
        "    return narrow\n\n"
        "@pytest.fixture(scope='session')\n"
        "def wide_uses_request(request: pytest.FixtureRequest) -> str:\n"
        "    return str(request.scope)\n\n"
        "@pytest.fixture(scope=_choose_scope)\n"
        "def dynamic_scoped(narrow: str) -> str:\n"
        "    return narrow\n\n"
        "@pytest.fixture(scope='function')\n"
        "def base_item() -> str:\n"
        "    return 'base'\n",
    )
    _write(
        tmp_path / "sub" / "conftest.py",
        "import pytest\n"
        "import pytest_pinout as pinout\n\n"
        "@pinout.override\n"
        "@pytest.fixture(scope='session')\n"
        "def base_item(base_item: str) -> str:\n"
        "    return base_item + '+super'\n",
    )
    _write(
        tmp_path / "sub" / "test_scope.py",
        "def test_s(\n"
        "    wide_bad: str,\n"
        "    wide_uses_request: str,\n"
        "    dynamic_scoped: str,\n"
        "    base_item: str,\n"
        ") -> None:\n"
        "    assert wide_bad and wide_uses_request and dynamic_scoped and base_item\n",
    )

    code, payload = _run_pinout_check(tmp_path, "--fast")
    assert code == 1
    violations = payload["violations"]
    assert isinstance(violations, list)
    pin005 = [v for v in violations if v["code"] == "PIN005"]
    assert len(pin005) == 1
    assert "wide_bad" in pin005[0]["message"]
    assert "narrow" in pin005[0]["message"]


# ---------------------------------------------------------------------------
# 7. PIN006: direct cycle, indirect cross-layer shadowing cycle, super-shadow
# ---------------------------------------------------------------------------


def test_scenario_pin006_cycles_and_valid_super_shadowing(tmp_path: Path) -> None:
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def self_loop(self_loop: str) -> str:\n"
        "    return self_loop\n\n"
        "@pytest.fixture\n"
        "def layered_a(layered_b: str) -> str:\n"
        "    return layered_b\n\n"
        "@pytest.fixture\n"
        "def layered_b() -> str:\n"
        "    return 'root-b'\n\n"
        "@pytest.fixture\n"
        "def cfg() -> str:\n"
        "    return 'root-cfg'\n",
    )
    _write(
        tmp_path / "sub" / "conftest.py",
        "import pytest\n"
        "import pytest_pinout as pinout\n\n"
        "@pinout.override\n"
        "@pytest.fixture\n"
        "def layered_b(layered_a: str) -> str:\n"
        "    return layered_a\n\n"
        "@pinout.override\n"
        "@pytest.fixture\n"
        "def cfg(cfg: str) -> str:\n"
        "    return cfg + ':sub'\n",
    )
    _write(
        tmp_path / "sub" / "test_cycles.py",
        "def test_c(self_loop: str, layered_b: str, cfg: str) -> None:\n"
        "    assert self_loop and layered_b and cfg\n",
    )

    code, payload = _run_pinout_check(tmp_path, "--fast")
    assert code == 1
    violations = payload["violations"]
    assert isinstance(violations, list)
    pin006 = [v for v in violations if v["code"] == "PIN006"]
    messages = [v["message"] for v in pin006]
    assert any("self_loop -> self_loop" in m for m in messages), messages
    assert any("layered_a" in m and "layered_b" in m for m in messages), messages
    assert not any("cfg" in m for m in messages), messages


def test_scenario_pin006_disjoint_sibling_overrides_no_false_cycle(tmp_path: Path) -> None:
    """Sibling overrides under separate directories are never simultaneously active."""
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def a() -> str:\n"
        "    return 'root-a'\n\n"
        "@pytest.fixture\n"
        "def b() -> str:\n"
        "    return 'root-b'\n",
    )
    _write(
        tmp_path / "dir_one" / "conftest.py",
        "import pytest\n"
        "import pytest_pinout as pinout\n\n"
        "@pinout.override\n"
        "@pytest.fixture\n"
        "def a(b: str) -> str:\n"
        "    return b + '-1'\n",
    )
    _write(
        tmp_path / "dir_one" / "test_one.py",
        "def test_one(a: str) -> None:\n    assert a\n",
    )
    _write(
        tmp_path / "dir_two" / "conftest.py",
        "import pytest\n"
        "import pytest_pinout as pinout\n\n"
        "@pinout.override\n"
        "@pytest.fixture\n"
        "def b(a: str) -> str:\n"
        "    return a + '-2'\n",
    )
    _write(
        tmp_path / "dir_two" / "test_two.py",
        "def test_two(b: str) -> None:\n    assert b\n",
    )

    code, payload = _run_pinout_check(tmp_path, "--fast")
    assert code == 0, payload
    violations = payload["violations"]
    assert isinstance(violations, list)
    assert not any(v["code"] == "PIN006" for v in violations)


# ---------------------------------------------------------------------------
# 8. PIN007: per-directory require_fixture_annotations, test param annotations,
#    orphaned vs autouse, usefixtures, shadowed parent, and dynamic edge
# ---------------------------------------------------------------------------


def test_scenario_pin007_hygiene_boundaries_and_orphan_exemptions(tmp_path: Path) -> None:
    _write(
        tmp_path / "pyproject.toml",
        "[tool.pinout]\n"
        "require_fixture_annotations = 'off'\n"
        "require_test_param_annotations = 'error'\n"
        "fail_on_unused = true\n\n"
        "[[tool.pinout.boundaries]]\n"
        "path = 'strict_dir/'\n"
        "require_fixture_annotations = 'error'\n",
    )
    _write(
        tmp_path / "conftest.py",
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def legacy_untyped():\n"
        "    return 'ok'\n\n"
        "@pytest.fixture(autouse=True)\n"
        "def auto_setup() -> None:\n"
        "    pass\n\n"
        "@pytest.fixture\n"
        "def marked_used() -> None:\n"
        "    pass\n\n"
        "@pytest.fixture\n"
        "def shadowed_parent() -> str:\n"
        "    return 'parent'\n\n"
        "@pytest.fixture\n"
        "def dyn_used() -> str:\n"
        "    return 'dyn'\n\n"
        "@pytest.fixture\n"
        "def true_orphan() -> str:\n"
        "    return 'nobody'\n",
    )
    _write(
        tmp_path / "strict_dir" / "test_strict.py",
        "import pytest\n"
        "import pytest_pinout as pinout\n\n"
        "@pytest.fixture\n"
        "def missing_ret():\n"
        "    return 1\n\n"
        "@pinout.override\n"
        "@pytest.fixture\n"
        "def shadowed_parent() -> str:\n"
        "    return 'child'\n\n"
        "@pytest.mark.usefixtures('marked_used')\n"
        "def test_hygiene(\n"
        "    legacy_untyped: str,\n"
        "    missing_ret,\n"
        "    shadowed_parent: str,\n"
        ") -> None:\n"
        "    assert legacy_untyped and missing_ret and shadowed_parent\n",
    )
    _write(
        tmp_path / ".pinout_cache" / "dynamic_edges.json",
        json.dumps({"strict_dir/test_strict.py::test_hygiene": ["dyn_used"]}),
    )

    assert main(["check", "--root", str(tmp_path), "--fast"]) == 1
    code, payload = _run_pinout_check(tmp_path, "--fast")
    assert code == 1
    violations = payload["violations"]
    assert isinstance(violations, list)
    pin007 = [v for v in violations if v["code"] == "PIN007"]
    msgs = [v["message"] for v in pin007]

    assert any("'missing_ret' is missing a return type annotation" in m for m in msgs), msgs
    assert not any("'legacy_untyped'" in m for m in msgs), msgs
    assert any("parameter 'missing_ret' is missing a type annotation" in m for m in msgs), msgs

    orphan_msgs = [m for m in msgs if "unused" in m]
    assert any("'true_orphan'" in m for m in orphan_msgs), orphan_msgs
    assert not any("'auto_setup'" in m for m in orphan_msgs), orphan_msgs
    assert not any("'marked_used'" in m for m in orphan_msgs), orphan_msgs
    assert not any("'shadowed_parent'" in m for m in orphan_msgs), orphan_msgs
    assert not any("'dyn_used'" in m for m in orphan_msgs), orphan_msgs
