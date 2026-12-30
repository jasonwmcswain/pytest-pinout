"""Tests for pytest_pinout.resolver."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from pytest_pinout.indexer import index_project
from pytest_pinout.manifests import BUILTIN_FIXTURES, KNOWN_PLUGIN_FIXTURES
from pytest_pinout.model import (
    BindingEdge,
    ConsumerSocket,
    FixturePin,
    ModuleIndex,
    ParamSpec,
    PinoutConfig,
)
from pytest_pinout.resolver import load_dynamic_edges, resolve_graph


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")
    return path


def _manifests() -> dict[str, FixturePin]:
    merged = dict(KNOWN_PLUGIN_FIXTURES)
    merged.update(BUILTIN_FIXTURES)
    return merged


def _edges_for(
    edges: list[BindingEdge], qualname: str, file: Path | None = None
) -> list[BindingEdge]:
    resolved = file.resolve() if file is not None else None
    return [
        edge
        for edge in edges
        if edge.consumer.qualname == qualname
        and (resolved is None or edge.consumer.file.resolve() == resolved)
    ]


def _edge(
    edges: list[BindingEdge], qualname: str, param_name: str, file: Path | None = None
) -> BindingEdge:
    matches = [edge for edge in _edges_for(edges, qualname, file) if edge.param_name == param_name]
    assert len(matches) == 1, f"Expected 1 edge for {qualname}({param_name}), got {matches}"
    return matches[0]


class TestPrecedenceLevels:
    def test_direct_parametrize_shadows_fixture(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "tests" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def x() -> int:
                return 1
            """,
        )
        test_file = _write(
            tmp_path / "tests" / "test_param.py",
            """
            import pytest

            @pytest.mark.parametrize("x", [10, 20])
            def test_direct(x: int) -> None:
                assert x > 0
            """,
        )

        modules = index_project(tmp_path, PinoutConfig())
        graph = resolve_graph(modules, _manifests(), tmp_path, PinoutConfig())

        edge = _edge(graph.edges, "test_direct", "x", test_file)
        assert edge.resolution == "direct_parametrize"
        assert edge.provider is None
        assert edge.shadow_chain == ()
        assert edge.param_annotation == "int"

    def test_indirect_parametrize_bool_and_list_resolve_to_fixture(self, tmp_path: Path) -> None:
        cf_file = _write(
            tmp_path / "tests" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def x() -> str:
                return "root"

            @pytest.fixture
            def y() -> int:
                return 42
            """,
        )
        test_file = _write(
            tmp_path / "tests" / "test_indirect.py",
            """
            import pytest

            @pytest.mark.parametrize("x", ["a"], indirect=True)
            def test_bool(x: str) -> None:
                assert x

            @pytest.mark.parametrize("x,y", [("a", 1)], indirect=["x"])
            def test_partial(x: str, y: int) -> None:
                assert x and y

            @pytest.mark.parametrize("missing", [1], indirect=True)
            def test_missing(missing: int) -> None:
                assert missing
            """,
        )

        modules = index_project(tmp_path, PinoutConfig())
        graph = resolve_graph(modules, _manifests(), tmp_path, PinoutConfig())

        edge_bool = _edge(graph.edges, "test_bool", "x", test_file)
        assert edge_bool.resolution == "indirect_parametrize"
        assert edge_bool.provider is not None
        assert edge_bool.provider.file == cf_file.resolve()
        assert edge_bool.provider.name == "x"

        edge_partial_x = _edge(graph.edges, "test_partial", "x", test_file)
        assert edge_partial_x.resolution == "indirect_parametrize"
        assert edge_partial_x.provider is not None
        assert edge_partial_x.provider.name == "x"

        edge_partial_y = _edge(graph.edges, "test_partial", "y", test_file)
        assert edge_partial_y.resolution == "direct_parametrize"
        assert edge_partial_y.provider is None

        edge_missing = _edge(graph.edges, "test_missing", "missing", test_file)
        assert edge_missing.resolution == "unresolved"
        assert edge_missing.provider is None

    def test_inner_parametrize_overrides_outer_parametrize(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "tests" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def val() -> int:
                return 0
            """,
        )
        test_file = _write(
            tmp_path / "tests" / "test_override_param.py",
            """
            import pytest

            pytestmark = pytest.mark.parametrize("val", [1], indirect=True)

            @pytest.mark.parametrize("val", [2], indirect=False)
            def test_direct_inner(val: int) -> None:
                assert val == 2

            def test_indirect_outer(val: int) -> None:
                assert val == 1
            """,
        )

        modules = index_project(tmp_path, PinoutConfig())
        graph = resolve_graph(modules, _manifests(), tmp_path, PinoutConfig())

        assert _edge(graph.edges, "test_direct_inner", "val", test_file).resolution == (
            "direct_parametrize"
        )
        inner_indirect = _edge(graph.edges, "test_indirect_outer", "val", test_file)
        assert inner_indirect.resolution == "indirect_parametrize"
        assert inner_indirect.provider is not None

    def test_class_beats_module_beats_conftest_and_isolates_sibling_classes(
        self, tmp_path: Path
    ) -> None:
        cf_file = _write(
            tmp_path / "tests" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def resource() -> str:
                return "conftest"
            """,
        )
        test_file = _write(
            tmp_path / "tests" / "test_scopes.py",
            """
            import pytest

            @pytest.fixture
            def resource() -> str:
                return "module"

            class TestWithOverride:
                @pytest.fixture
                def resource(self) -> str:
                    return "class"

                def test_uses_class(self, resource: str) -> None:
                    assert resource == "class"

            class TestSibling:
                def test_uses_module(self, resource: str) -> None:
                    assert resource == "module"

            def test_top_level(resource: str) -> None:
                assert resource == "module"
            """,
        )

        modules = index_project(tmp_path, PinoutConfig())
        graph = resolve_graph(modules, _manifests(), tmp_path, PinoutConfig())

        cls_edge = _edge(graph.edges, "TestWithOverride.test_uses_class", "resource", test_file)
        assert cls_edge.resolution == "class"
        assert cls_edge.provider is not None
        assert cls_edge.provider.class_name == "TestWithOverride"
        assert [(p.file, p.class_name) for p in cls_edge.shadow_chain] == [
            (test_file.resolve(), None),
            (cf_file.resolve(), None),
        ]

        sib_edge = _edge(graph.edges, "TestSibling.test_uses_module", "resource", test_file)
        assert sib_edge.resolution == "module"
        assert sib_edge.provider is not None
        assert sib_edge.provider.file == test_file.resolve()
        assert sib_edge.provider.class_name is None
        assert [p.file for p in sib_edge.shadow_chain] == [cf_file.resolve()]

        top_edge = _edge(graph.edges, "test_top_level", "resource", test_file)
        assert top_edge.resolution == "module"
        assert [p.file for p in top_edge.shadow_chain] == [cf_file.resolve()]

    def test_nested_conftest_shadow_chain_nearest_first(self, tmp_path: Path) -> None:
        root_cf = _write(
            tmp_path / "tests" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def db() -> str:
                return "root"
            """,
        )
        mid_cf = _write(
            tmp_path / "tests" / "area" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def db() -> str:
                return "mid"
            """,
        )
        leaf_cf = _write(
            tmp_path / "tests" / "area" / "sub" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def db() -> str:
                return "leaf"
            """,
        )
        test_file = _write(
            tmp_path / "tests" / "area" / "sub" / "test_deep.py",
            """
            def test_deep(db: str) -> None:
                assert db == "leaf"
            """,
        )

        modules = index_project(tmp_path, PinoutConfig())
        graph = resolve_graph(modules, _manifests(), tmp_path, PinoutConfig())

        edge = _edge(graph.edges, "test_deep", "db", test_file)
        assert edge.resolution == "conftest"
        assert edge.provider is not None
        assert edge.provider.file == leaf_cf.resolve()
        assert [p.file for p in edge.shadow_chain] == [
            mid_cf.resolve(),
            root_cf.resolve(),
            Path("<plugin:pytest-django>"),
        ]

    def test_conftest_walk_does_not_escape_root(self, tmp_path: Path) -> None:
        root = tmp_path / "proj"
        outside_cf = _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def leaked() -> str:
                return "outside"
            """,
        )
        test_file = _write(
            root / "tests" / "test_local.py",
            """
            def test_local(leaked: str) -> None:
                assert leaked
            """,
        )
        # Include outside conftest explicitly in modules to ensure root bounds the walk.
        outside_mods = index_project(tmp_path, PinoutConfig())
        project_mods = index_project(root, PinoutConfig())
        modules = {**project_mods, outside_cf.resolve(): outside_mods[outside_cf.resolve()]}

        graph = resolve_graph(modules, _manifests(), root, PinoutConfig())
        edge = _edge(graph.edges, "test_local", "leaked", test_file)
        assert edge.resolution == "unresolved"
        assert edge.provider is None

    def test_file_outside_root_checks_only_its_own_dir_conftest(self, tmp_path: Path) -> None:
        root = tmp_path / "proj"
        root.mkdir()
        ext_cf = _write(
            tmp_path / "external" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def ext_fix() -> int:
                return 1
            """,
        )
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def parent_fix() -> int:
                return 2
            """,
        )
        ext_test = _write(
            tmp_path / "external" / "test_ext.py",
            """
            def test_ext(ext_fix: int, parent_fix: int) -> None:
                assert ext_fix and parent_fix
            """,
        )
        modules = index_project(tmp_path, PinoutConfig())
        graph = resolve_graph(modules, _manifests(), root, PinoutConfig())

        ext_edge = _edge(graph.edges, "test_ext", "ext_fix", ext_test)
        assert ext_edge.resolution == "conftest"
        assert ext_edge.provider is not None
        assert ext_edge.provider.file == ext_cf.resolve()

        parent_edge = _edge(graph.edges, "test_ext", "parent_fix", ext_test)
        assert parent_edge.resolution == "unresolved"
        assert parent_edge.provider is None

    def test_pytest_plugins_precedence_dotted_src_package_and_transitive(
        self, tmp_path: Path
    ) -> None:
        plug_src = _write(
            tmp_path / "src" / "my_pkg" / "plug.py",
            """
            import pytest

            pytest_plugins = ["my_pkg.nested"]

            @pytest.fixture
            def mocker() -> str:
                return "local-plugin-mocker"

            @pytest.fixture
            def plug_only() -> str:
                return "from-plug"
            """,
        )
        plug_nested = _write(
            tmp_path / "src" / "my_pkg" / "nested" / "__init__.py",
            """
            import pytest

            pytest_plugins = ["my_pkg.plug"]  # cycle guard

            @pytest.fixture
            def nested_fix() -> str:
                return "nested"
            """,
        )
        local_cf_plug = _write(
            tmp_path / "tests" / "helpers" / "cf_plug.py",
            """
            import pytest

            @pytest.fixture
            def rel_fix() -> str:
                return "relative-plugin"
            """,
        )
        _write(
            tmp_path / "tests" / "helpers" / "conftest.py",
            """
            pytest_plugins = ["cf_plug", "nonexistent_external_plugin", "123-invalid"]
            """,
        )
        test_file = _write(
            tmp_path / "tests" / "helpers" / "test_plugins.py",
            """
            pytest_plugins = ["my_pkg.plug"]

            def test_uses_plugins(
                mocker: str, plug_only: str, nested_fix: str, rel_fix: str
            ) -> None:
                assert mocker and plug_only and nested_fix and rel_fix
            """,
        )
        # Also test that local conftest beats pytest_plugins
        sub_cf = _write(
            tmp_path / "tests" / "helpers" / "override_sub" / "conftest.py",
            """
            import pytest

            pytest_plugins = ["my_pkg.plug"]

            @pytest.fixture
            def plug_only() -> str:
                return "local-conftest"
            """,
        )
        sub_test = _write(
            tmp_path / "tests" / "helpers" / "override_sub" / "test_sub.py",
            """
            def test_local_beats_plugin(plug_only: str) -> None:
                assert plug_only == "local-conftest"
            """,
        )

        modules = index_project(tmp_path, PinoutConfig())
        graph = resolve_graph(modules, _manifests(), tmp_path, PinoutConfig())

        mocker_edge = _edge(graph.edges, "test_uses_plugins", "mocker", test_file)
        assert mocker_edge.resolution == "plugin"
        assert mocker_edge.provider is not None
        assert mocker_edge.provider.file == plug_src.resolve()
        assert [p.file for p in mocker_edge.shadow_chain] == [Path("<plugin:pytest-mock>")]

        plug_edge = _edge(graph.edges, "test_uses_plugins", "plug_only", test_file)
        assert plug_edge.resolution == "plugin"
        assert plug_edge.provider is not None
        assert plug_edge.provider.file == plug_src.resolve()

        nested_edge = _edge(graph.edges, "test_uses_plugins", "nested_fix", test_file)
        assert nested_edge.resolution == "plugin"
        assert nested_edge.provider is not None
        assert nested_edge.provider.file == plug_nested.resolve()

        rel_edge = _edge(graph.edges, "test_uses_plugins", "rel_fix", test_file)
        assert rel_edge.resolution == "plugin"
        assert rel_edge.provider is not None
        assert rel_edge.provider.file == local_cf_plug.resolve()

        beat_edge = _edge(graph.edges, "test_local_beats_plugin", "plug_only", sub_test)
        assert beat_edge.resolution == "conftest"
        assert beat_edge.provider is not None
        assert beat_edge.provider.file == sub_cf.resolve()
        assert [p.file for p in beat_edge.shadow_chain] == [plug_src.resolve()]

    def test_builtin_and_manifest_plugin_resolution_last(self, tmp_path: Path) -> None:
        test_file = _write(
            tmp_path / "tests" / "test_manifests.py",
            """
            def test_builtins(tmp_path, request, mocker, unknown_fix) -> None:
                assert tmp_path and request and mocker and unknown_fix
            """,
        )

        modules = index_project(tmp_path, PinoutConfig())
        manifests = _manifests()
        graph = resolve_graph(modules, manifests, tmp_path, PinoutConfig())

        tmp_edge = _edge(graph.edges, "test_builtins", "tmp_path", test_file)
        assert tmp_edge.resolution == "builtin"
        assert tmp_edge.provider == manifests["tmp_path"]

        req_edge = _edge(graph.edges, "test_builtins", "request", test_file)
        assert req_edge.resolution == "builtin"
        assert req_edge.provider == manifests["request"]

        mocker_edge = _edge(graph.edges, "test_builtins", "mocker", test_file)
        assert mocker_edge.resolution == "plugin"
        assert mocker_edge.provider == manifests["mocker"]

        unknown_edge = _edge(graph.edges, "test_builtins", "unknown_fix", test_file)
        assert unknown_edge.resolution == "unresolved"
        assert unknown_edge.provider is None

        assert graph.plugin_fixtures == manifests


class TestSuperSelfShadowing:
    def test_super_shadowing_across_conftest_module_class_and_manifests(
        self, tmp_path: Path
    ) -> None:
        root_cf = _write(
            tmp_path / "tests" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def db_session() -> str:
                return "root"

            @pytest.fixture
            def sibling() -> str:
                return "sib"

            @pytest.fixture
            def uses_sibling(sibling: str) -> str:
                return sibling

            @pytest.fixture
            def tmp_path(tmp_path):
                return tmp_path

            @pytest.fixture
            def mocker(mocker):
                return mocker
            """,
        )
        sub_cf = _write(
            tmp_path / "tests" / "sub" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def db_session(db_session: str) -> str:
                return f"sub({db_session})"
            """,
        )
        test_file = _write(
            tmp_path / "tests" / "sub" / "test_super.py",
            """
            import pytest

            @pytest.fixture
            def db_session(db_session: str) -> str:
                return f"mod({db_session})"

            class TestSuite:
                @pytest.fixture
                def db_session(self, db_session: str) -> str:
                    return f"cls({db_session})"

                def test_cls(self, db_session: str) -> None:
                    assert db_session

            @pytest.fixture(name="renamed")
            def custom_renamed(tmp_path) -> str:
                return str(tmp_path)
            """,
        )
        _write(
            tmp_path / "tests" / "sub" / "alias_conftest_test.py",
            """
            import pytest

            @pytest.fixture(name="db_session")
            def alias_db(db_session: str) -> str:
                return f"alias({db_session})"
            """,
        )

        modules = index_project(tmp_path, PinoutConfig())
        manifests = _manifests()
        graph = resolve_graph(modules, manifests, tmp_path, PinoutConfig())

        # conftest -> parent conftest
        sub_edge = _edge(graph.edges, "db_session", "db_session", sub_cf)
        assert sub_edge.resolution == "conftest"
        assert sub_edge.provider is not None
        assert sub_edge.provider.file == root_cf.resolve()
        assert sub_edge.shadow_chain == ()

        # conftest fixture requesting sibling in same conftest resolves as module (no double entry)
        sib_edge = _edge(graph.edges, "uses_sibling", "sibling", root_cf)
        assert sib_edge.resolution == "module"
        assert sib_edge.provider is not None
        assert sib_edge.provider.file == root_cf.resolve()
        assert sib_edge.shadow_chain == ()

        # module -> conftest
        mod_edge = _edge(graph.edges, "db_session", "db_session", test_file)
        assert mod_edge.resolution == "conftest"
        assert mod_edge.provider is not None
        assert mod_edge.provider.file == sub_cf.resolve()
        assert [p.file for p in mod_edge.shadow_chain] == [root_cf.resolve()]

        # class -> module
        cls_edge = _edge(graph.edges, "TestSuite.db_session", "db_session", test_file)
        assert cls_edge.resolution == "module"
        assert cls_edge.provider is not None
        assert cls_edge.provider.file == test_file.resolve()
        assert cls_edge.provider.class_name is None
        assert [p.file for p in cls_edge.shadow_chain] == [
            sub_cf.resolve(),
            root_cf.resolve(),
        ]

        # conftest -> builtin and plugin manifest
        tmp_edge = _edge(graph.edges, "tmp_path", "tmp_path", root_cf)
        assert tmp_edge.resolution == "builtin"
        assert tmp_edge.provider == manifests["tmp_path"]

        mocker_edge = _edge(graph.edges, "mocker", "mocker", root_cf)
        assert mocker_edge.resolution == "plugin"
        assert mocker_edge.provider == manifests["mocker"]

        # aliased fixture self-skip
        alias_edge = _edge(
            graph.edges,
            "alias_db",
            "db_session",
            tmp_path / "tests" / "sub" / "alias_conftest_test.py",
        )
        assert alias_edge.resolution == "conftest"
        assert alias_edge.provider is not None
        assert alias_edge.provider.file == sub_cf.resolve()


class TestUsefixturesAndDynamicEdges:
    def test_load_dynamic_edges_missing_corrupt_and_valid(self, tmp_path: Path) -> None:
        assert load_dynamic_edges(tmp_path) == {}

        cache_file = tmp_path / ".pinout_cache" / "dynamic_edges.json"
        cache_file.parent.mkdir(parents=True)

        cache_file.write_text("{corrupt json", encoding="utf-8")
        assert load_dynamic_edges(tmp_path) == {}

        cache_file.write_text('["not", "a", "dict"]', encoding="utf-8")
        assert load_dynamic_edges(tmp_path) == {}

        payload = {
            "tests/test_dyn.py::test_a": ["fix_b", "fix_a", 123, ""],
            "tests/test_dyn.py::test_bad": "not-a-list",
            "tests/test_dyn.py::test_empty": [],
        }
        cache_file.write_text(json.dumps(payload), encoding="utf-8")
        assert load_dynamic_edges(tmp_path) == {
            "tests/test_dyn.py::test_a": {"fix_a", "fix_b"},
        }

    def test_usefixtures_static_getfixturevalue_and_extra_dynamic_edges(
        self, tmp_path: Path
    ) -> None:
        cf_file = _write(
            tmp_path / "tests" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def setup_env() -> None:
                pass

            @pytest.fixture
            def dyn_static() -> str:
                return "static"

            @pytest.fixture
            def dyn_runtime() -> str:
                return "runtime"

            @pytest.fixture
            def dyn_extra() -> str:
                return "extra"
            """,
        )
        test_file = _write(
            tmp_path / "tests" / "test_dyn.py",
            """
            import pytest

            @pytest.mark.usefixtures("setup_env", "missing_use")
            def test_uses(request) -> None:
                request.getfixturevalue("dyn_static")
                request.getfixturevalue("missing_dyn")

            class TestGroup:
                @pytest.mark.parametrize("n", [1, 2])
                def test_method(self, n: int) -> None:
                    assert n > 0

            @pytest.fixture(name="my_alias")
            def alias_fn() -> str:
                return "ok"
            """,
        )
        cache_file = tmp_path / ".pinout_cache" / "dynamic_edges.json"
        cache_file.parent.mkdir(parents=True)
        cache_file.write_text(
            json.dumps(
                {
                    "tests/test_dyn.py::test_uses": ["dyn_static", "dyn_runtime"],
                    "./tests/test_dyn.py::TestGroup::test_method[1]": ["dyn_runtime"],
                    f"{test_file.resolve()}::TestGroup::test_method[2]": ["dyn_extra"],
                    "tests\\test_dyn.py::my_alias": ["setup_env"],
                    "tests/test_other.py::test_unmatched": ["dyn_extra"],
                }
            ),
            encoding="utf-8",
        )

        extra = load_dynamic_edges(tmp_path)
        modules = index_project(tmp_path, PinoutConfig())
        graph = resolve_graph(
            modules, _manifests(), tmp_path, PinoutConfig(), extra_dynamic_edges=extra
        )

        use_edge = _edge(graph.edges, "test_uses", "setup_env", test_file)
        assert use_edge.resolution == "usefixtures"
        assert use_edge.param_annotation is None
        assert use_edge.provider is not None
        assert use_edge.provider.file == cf_file.resolve()

        missing_use = _edge(graph.edges, "test_uses", "missing_use", test_file)
        assert missing_use.resolution == "unresolved"
        assert missing_use.provider is None

        # Deduplicated static + runtime edge for dyn_static
        dyn_static = _edge(graph.edges, "test_uses", "dyn_static", test_file)
        assert dyn_static.resolution == "dynamic_getfixturevalue"
        assert dyn_static.provider is not None
        assert dyn_static.provider.name == "dyn_static"

        missing_dyn = _edge(graph.edges, "test_uses", "missing_dyn", test_file)
        assert missing_dyn.resolution == "unresolved"
        assert missing_dyn.provider is None

        dyn_runtime = _edge(graph.edges, "test_uses", "dyn_runtime", test_file)
        assert dyn_runtime.resolution == "dynamic_getfixturevalue"
        assert dyn_runtime.provider is not None
        assert dyn_runtime.provider.name == "dyn_runtime"

        # Union across parametrized [1] and [2] variants
        m_rt = _edge(graph.edges, "TestGroup.test_method", "dyn_runtime", test_file)
        assert m_rt.resolution == "dynamic_getfixturevalue"
        m_ex = _edge(graph.edges, "TestGroup.test_method", "dyn_extra", test_file)
        assert m_ex.resolution == "dynamic_getfixturevalue"

        # Fixture matched by alias name
        alias_edge = _edge(graph.edges, "alias_fn", "setup_env", test_file)
        assert alias_edge.resolution == "dynamic_getfixturevalue"
        assert alias_edge.provider is not None
        assert alias_edge.provider.name == "setup_env"


class TestShadowPairsAndFixturesByKey:
    def test_shadow_pairs_record_immediate_ancestor_including_unused_and_builtins(
        self, tmp_path: Path
    ) -> None:
        plug_file = _write(
            tmp_path / "local_plug.py",
            """
            import pytest

            @pytest.fixture
            def custom() -> str:
                return "plugin"
            """,
        )
        root_cf = _write(
            tmp_path / "tests" / "conftest.py",
            """
            import pytest

            pytest_plugins = ["local_plug"]

            @pytest.fixture
            def custom() -> str:
                return "root-cf"

            @pytest.fixture
            def tmp_path() -> str:
                return "custom-tmp"

            @pytest.fixture
            def mocker() -> str:
                return "custom-mocker"
            """,
        )
        sub_cf = _write(
            tmp_path / "tests" / "sub" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def custom() -> str:
                return "sub-cf"
            """,
        )
        test_file = _write(
            tmp_path / "tests" / "sub" / "test_overrides.py",
            """
            import pytest

            @pytest.fixture
            def custom() -> str:
                return "module"

            class TestCls:
                @pytest.fixture
                def custom(self) -> str:
                    return "class"
            """,
        )

        modules = index_project(tmp_path, PinoutConfig())
        manifests = _manifests()
        graph = resolve_graph(modules, manifests, tmp_path, PinoutConfig())

        pair_summary = {
            (override.file, override.class_name, override.name, ancestor.file, ancestor.class_name)
            for override, ancestor in graph.shadow_pairs
        }
        assert pair_summary == {
            (test_file.resolve(), "TestCls", "custom", test_file.resolve(), None),
            (test_file.resolve(), None, "custom", sub_cf.resolve(), None),
            (sub_cf.resolve(), None, "custom", root_cf.resolve(), None),
            (root_cf.resolve(), None, "custom", plug_file.resolve(), None),
            (root_cf.resolve(), None, "tmp_path", Path("<pytest-builtin>"), None),
            (root_cf.resolve(), None, "mocker", Path("<plugin:pytest-mock>"), None),
        }

        for mod in modules.values():
            for pin in mod.fixtures:
                key = (pin.file, pin.class_name, pin.name, pin.lineno)
                assert graph.fixtures_by_key[key] == pin

    def test_same_scope_duplicate_alias_records_only_later_over_earlier(
        self, tmp_path: Path
    ) -> None:
        cf_file = _write(
            tmp_path / "tests" / "conftest.py",
            """
            import pytest

            @pytest.fixture(name="dup")
            def dup_first() -> str:
                return "first"

            @pytest.fixture(name="dup")
            def dup_second(dup: str) -> str:
                return f"second({dup})"
            """,
        )

        modules = index_project(tmp_path, PinoutConfig())
        graph = resolve_graph(modules, _manifests(), tmp_path, PinoutConfig())

        assert len(graph.shadow_pairs) == 1
        override, ancestor = graph.shadow_pairs[0]
        assert override.func_name == "dup_second"
        assert ancestor.func_name == "dup_first"

        edge = _edge(graph.edges, "dup_second", "dup", cf_file)
        assert edge.resolution == "module"
        assert edge.provider is not None
        assert edge.provider.func_name == "dup_first"

    def test_synthetic_in_memory_modules_without_disk_files(self, tmp_path: Path) -> None:
        plug_path = (tmp_path / "my_plug.py").resolve()
        test_path = (tmp_path / "tests" / "test_mem.py").resolve()
        plug_pin = FixturePin(
            name="mem_fix",
            func_name="mem_fix",
            file=plug_path,
            lineno=1,
            scope="function",
            return_annotation="int",
            is_generator=False,
            is_async=False,
            owner_dir=plug_path.parent,
        )
        consumer = ConsumerSocket(
            name="test_mem",
            qualname="test_mem",
            kind="test",
            file=test_path,
            lineno=1,
            params=(ParamSpec(name="mem_fix", annotation="int"),),
        )
        modules = {
            plug_path: ModuleIndex(file=plug_path, is_conftest=False, fixtures=[plug_pin]),
            test_path: ModuleIndex(
                file=test_path,
                is_conftest=False,
                consumers=[consumer],
                pytest_plugins=["my_plug"],
            ),
        }

        graph = resolve_graph(modules, {}, tmp_path, PinoutConfig())
        edge = _edge(graph.edges, "test_mem", "mem_fix", test_path)
        assert edge.resolution == "plugin"
        assert edge.provider == plug_pin
