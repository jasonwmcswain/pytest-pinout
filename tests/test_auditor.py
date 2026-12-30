"""Tests for pytest_pinout.auditor."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from pytest_pinout.auditor import (
    AuditResult,
    audit_project,
    check_cycles,
    check_scope_inversion,
    check_shadowing,
    check_untyped_and_orphaned,
    check_visibility,
)
from pytest_pinout.config import load_config
from pytest_pinout.indexer import index_project
from pytest_pinout.manifests import get_all_manifest_fixtures
from pytest_pinout.model import (
    BindingEdge,
    BoundaryPolicy,
    ConsumerSocket,
    ContractViolation,
    FixturePin,
    ModuleIndex,
    ParametrizeBinding,
    ParamSpec,
    PinoutConfig,
    ProjectGraph,
    ScopeName,
    Visibility,
)
from pytest_pinout.resolver import resolve_graph


def _make_pin(
    name: str,
    file: Path,
    lineno: int = 1,
    *,
    scope: ScopeName = "function",
    return_annotation: str | None = "int",
    autouse: bool = False,
    visibility: Visibility = "subtree",
    visibility_explicit: bool = False,
    explicit_override: bool = False,
    owner_dir: Path | None = None,
    class_name: str | None = None,
    is_builtin: bool = False,
    plugin_name: str | None = None,
    dynamic_scope: bool = False,
    ignore_codes: frozenset[str] = frozenset(),
) -> FixturePin:
    return FixturePin(
        name=name,
        func_name=name,
        file=file,
        lineno=lineno,
        scope=scope,
        return_annotation=return_annotation,
        is_generator=False,
        is_async=False,
        autouse=autouse,
        visibility=visibility,
        visibility_explicit=visibility_explicit,
        explicit_override=explicit_override,
        owner_dir=owner_dir if owner_dir is not None else Path(),
        class_name=class_name,
        is_builtin=is_builtin,
        plugin_name=plugin_name,
        dynamic_scope=dynamic_scope,
        ignore_codes=ignore_codes,
    )


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")
    return path


class TestCheckVisibility:
    def test_leading_underscore_defaults_to_local(self, tmp_path: Path) -> None:
        provider_file = tmp_path / "pkg" / "conftest.py"
        same_file = provider_file
        other_file = tmp_path / "pkg" / "test_app.py"
        pin = _make_pin(
            "_secret",
            provider_file,
            lineno=10,
            visibility="subtree",
            visibility_explicit=False,
            owner_dir=provider_file.parent,
        )

        assert check_visibility(same_file, pin, lineno=20) is None
        violation = check_visibility(other_file, pin, lineno=5)
        assert violation is not None
        assert violation.code == "PIN004"
        assert violation.severity == "error"
        assert violation.file == other_file
        assert violation.lineno == 5
        assert violation.provider_ref == f"{provider_file}:10"

    def test_leading_underscore_explicit_subtree_allowed_in_subtree(self, tmp_path: Path) -> None:
        owner = tmp_path / "pkg"
        pin = _make_pin(
            "_shared",
            owner / "conftest.py",
            visibility="subtree",
            visibility_explicit=True,
            owner_dir=owner,
        )

        assert check_visibility(owner / "test_a.py", pin, lineno=3) is None
        assert check_visibility(owner / "sub" / "test_b.py", pin, lineno=4) is None
        outside = check_visibility(tmp_path / "other" / "test_c.py", pin, lineno=7)
        assert outside is not None
        assert outside.code == "PIN004"
        assert outside.severity == "error"

    def test_explicit_local_blocks_cross_file_only(self, tmp_path: Path) -> None:
        file_a = tmp_path / "conftest.py"
        file_b = tmp_path / "test_b.py"
        pin = _make_pin("token", file_a, visibility="local", visibility_explicit=True)

        assert check_visibility(file_a, pin, lineno=12) is None
        violation = check_visibility(file_b, pin, lineno=8)
        assert violation is not None
        assert violation.code == "PIN004"
        assert violation.severity == "error"

    def test_subtree_rejects_outside_and_prefix_sibling_dirs(self, tmp_path: Path) -> None:
        owner = tmp_path / "tests" / "api"
        pin = _make_pin(
            "client",
            owner / "conftest.py",
            visibility="subtree",
            visibility_explicit=True,
            owner_dir=owner,
        )

        assert check_visibility(owner / "v1" / "test_ok.py", pin) is None
        sibling = check_visibility(tmp_path / "tests" / "api_v2" / "test_bad.py", pin, lineno=9)
        assert sibling is not None
        assert sibling.code == "PIN004"
        assert sibling.severity == "error"

    def test_subtree_with_unset_owner_dir_allows(self, tmp_path: Path) -> None:
        pin = _make_pin(
            "client",
            tmp_path / "a" / "conftest.py",
            visibility="subtree",
            owner_dir=Path(),
        )
        assert check_visibility(tmp_path / "b" / "test_any.py", pin) is None

    def test_public_allowed_anywhere(self, tmp_path: Path) -> None:
        pin = _make_pin(
            "shared",
            tmp_path / "a" / "conftest.py",
            visibility="public",
            visibility_explicit=True,
            owner_dir=tmp_path / "a",
        )
        assert check_visibility(tmp_path / "z" / "test_far.py", pin) is None

    def test_deprecated_emits_warning_even_same_file(self, tmp_path: Path) -> None:
        file_a = tmp_path / "test_old.py"
        pin = _make_pin(
            "old_client",
            file_a,
            lineno=3,
            visibility="deprecated",
            visibility_explicit=True,
            owner_dir=tmp_path,
        )
        violation = check_visibility(file_a, pin, lineno=11)
        assert violation is not None
        assert violation.code == "PIN004"
        assert violation.severity == "warning"
        assert violation.lineno == 11

    def test_builtin_skipped_unless_deprecated(self, tmp_path: Path) -> None:
        consumer_file = tmp_path / "test_x.py"
        builtin = _make_pin(
            "tmp_path",
            Path("<pytest-builtin>"),
            lineno=0,
            visibility="local",
            is_builtin=True,
        )
        assert check_visibility(consumer_file, builtin, lineno=1) is None

        deprecated_builtin = _make_pin(
            "legacy_builtin",
            Path("<pytest-builtin>"),
            lineno=0,
            visibility="deprecated",
            visibility_explicit=True,
            is_builtin=True,
        )
        warning = check_visibility(consumer_file, deprecated_builtin, lineno=2)
        assert warning is not None
        assert warning.code == "PIN004"
        assert warning.severity == "warning"

    def test_ignore_code_on_pin_suppresses(self, tmp_path: Path) -> None:
        pin = _make_pin(
            "_secret",
            tmp_path / "conftest.py",
            ignore_codes=frozenset({"PIN004"}),
        )
        assert check_visibility(tmp_path / "test_a.py", pin, lineno=4) is None


class TestCheckScopeInversion:
    @pytest.mark.parametrize(
        ("consumer_scope", "provider_scope"),
        [
            ("session", "function"),
            ("session", "package"),
            ("package", "module"),
            ("module", "class"),
            ("class", "function"),
        ],
    )
    def test_flags_broader_depending_on_narrower(
        self,
        tmp_path: Path,
        consumer_scope: ScopeName,
        provider_scope: ScopeName,
    ) -> None:
        consumer = _make_pin("outer", tmp_path / "conftest.py", lineno=10, scope=consumer_scope)
        provider = _make_pin("inner", tmp_path / "conftest.py", lineno=2, scope=provider_scope)

        violation = check_scope_inversion(consumer, provider)
        assert violation is not None
        assert violation.code == "PIN005"
        assert violation.severity == "error"
        assert violation.file == consumer.file
        assert violation.lineno == 10
        assert violation.provider_ref == f"{provider.file}:2"

    def test_allows_narrower_or_equal_scope(self, tmp_path: Path) -> None:
        func_pin = _make_pin("a", tmp_path / "conftest.py", scope="function")
        sess_pin = _make_pin("b", tmp_path / "conftest.py", scope="session")
        sess_pin2 = _make_pin("c", tmp_path / "conftest.py", scope="session")

        assert check_scope_inversion(func_pin, sess_pin) is None
        assert check_scope_inversion(sess_pin, sess_pin2) is None

    def test_allows_request_builtin(self, tmp_path: Path) -> None:
        sess_pin = _make_pin("env", tmp_path / "conftest.py", scope="session")
        req_pin = _make_pin("request", Path("<pytest-builtin>"), scope="function", is_builtin=True)
        assert check_scope_inversion(sess_pin, req_pin) is None

    def test_skips_dynamic_scope_on_either_side(self, tmp_path: Path) -> None:
        sess_dyn = _make_pin("a", tmp_path / "conftest.py", scope="session", dynamic_scope=True)
        func_pin = _make_pin("b", tmp_path / "conftest.py", scope="function")
        sess_pin = _make_pin("c", tmp_path / "conftest.py", scope="session")
        func_dyn = _make_pin("d", tmp_path / "conftest.py", scope="function", dynamic_scope=True)

        assert check_scope_inversion(sess_dyn, func_pin) is None
        assert check_scope_inversion(sess_pin, func_dyn) is None

    def test_allows_super_shadowing_same_name(self, tmp_path: Path) -> None:
        sub_db = _make_pin("db", tmp_path / "sub" / "conftest.py", scope="session")
        root_db = _make_pin("db", tmp_path / "conftest.py", scope="function")
        assert check_scope_inversion(sub_db, root_db) is None

    def test_respects_ignore_codes_on_consumer_and_provider(self, tmp_path: Path) -> None:
        sess = _make_pin("a", tmp_path / "conftest.py", scope="session")
        func = _make_pin("b", tmp_path / "conftest.py", scope="function")
        sess_ign = _make_pin(
            "a", tmp_path / "conftest.py", scope="session", ignore_codes=frozenset({"PIN005"})
        )
        func_ign = _make_pin(
            "b", tmp_path / "conftest.py", scope="function", ignore_codes=frozenset({"PIN005"})
        )

        assert check_scope_inversion(sess_ign, func) is None
        assert check_scope_inversion(sess, func_ign) is None


class TestCheckShadowing:
    def test_strict_shadowing_flags_unopted_override(self, tmp_path: Path) -> None:
        root_pin = _make_pin("db", tmp_path / "conftest.py", lineno=2)
        sub_pin = _make_pin("db", tmp_path / "sub" / "conftest.py", lineno=4)
        graph = ProjectGraph(root=tmp_path, shadow_pairs=[(sub_pin, root_pin)])

        violations = check_shadowing(graph, PinoutConfig(strict_shadowing=True))
        assert len(violations) == 1
        v = violations[0]
        assert v.code == "PIN002"
        assert v.severity == "error"
        assert v.file == sub_pin.file
        assert v.lineno == 4
        assert v.provider_ref == f"{root_pin.file}:2"

    def test_explicit_override_and_non_strict_pass(self, tmp_path: Path) -> None:
        root_pin = _make_pin("db", tmp_path / "conftest.py", lineno=2)
        sub_pin = _make_pin(
            "db", tmp_path / "sub" / "conftest.py", lineno=4, explicit_override=True
        )
        graph = ProjectGraph(root=tmp_path, shadow_pairs=[(sub_pin, root_pin)])
        assert check_shadowing(graph, PinoutConfig(strict_shadowing=True)) == []

        unopted = _make_pin("db", tmp_path / "sub" / "conftest.py", lineno=4)
        graph2 = ProjectGraph(root=tmp_path, shadow_pairs=[(unopted, root_pin)])
        assert check_shadowing(graph2, PinoutConfig(strict_shadowing=False)) == []

    def test_ignore_codes_on_override_and_ancestor(self, tmp_path: Path) -> None:
        root_pin = _make_pin("db", tmp_path / "conftest.py", lineno=2)
        sub_ign = _make_pin(
            "db",
            tmp_path / "sub" / "conftest.py",
            lineno=4,
            ignore_codes=frozenset({"PIN002"}),
        )
        root_ign = _make_pin(
            "db",
            tmp_path / "conftest.py",
            lineno=2,
            ignore_codes=frozenset({"PIN002"}),
        )
        sub_pin = _make_pin("db", tmp_path / "sub" / "conftest.py", lineno=4)

        assert (
            check_shadowing(
                ProjectGraph(root=tmp_path, shadow_pairs=[(sub_ign, root_pin)]),
                PinoutConfig(strict_shadowing=True),
            )
            == []
        )
        assert (
            check_shadowing(
                ProjectGraph(root=tmp_path, shadow_pairs=[(sub_pin, root_ign)]),
                PinoutConfig(strict_shadowing=True),
            )
            == []
        )


class TestCheckCycles:
    def _build_graph_from_files(self, root: Path) -> ProjectGraph:
        cfg = PinoutConfig()
        modules = index_project(root, cfg)
        return resolve_graph(modules, get_all_manifest_fixtures(root), root, cfg)

    def test_direct_two_node_cycle_deduplicated(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def a(b: int) -> int:
                return b

            @pytest.fixture
            def b(a: int) -> int:
                return a
            """,
        )
        graph = self._build_graph_from_files(tmp_path)
        violations = check_cycles(graph)
        assert len(violations) == 1
        assert violations[0].code == "PIN006"
        assert violations[0].severity == "error"
        assert "a -> b -> a" in violations[0].message

    def test_self_cycle_with_no_parent_flagged(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def a(a: int) -> int:
                return a
            """,
        )
        # Resolver skips self_pin when param_name == consumer.name, so simulate direct self-edge.
        cfg = PinoutConfig()
        modules = index_project(tmp_path, cfg)
        mod = modules[(tmp_path / "conftest.py").resolve()]
        pin_a = mod.fixtures[0]
        consumer_a = mod.consumers[0]
        graph = ProjectGraph(
            root=tmp_path.resolve(),
            modules=modules,
            edges=[
                BindingEdge(
                    consumer=consumer_a,
                    param_name="a",
                    param_annotation="int",
                    provider=pin_a,
                    resolution="module",
                )
            ],
            fixtures_by_key={(pin_a.file, pin_a.class_name, pin_a.name, pin_a.lineno): pin_a},
        )
        violations = check_cycles(graph)
        assert len(violations) == 1
        assert violations[0].code == "PIN006"
        assert "a -> a" in violations[0].message

    def test_cross_layer_cycle_flagged(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def a(b: int) -> int:
                return b

            @pytest.fixture
            def b() -> int:
                return 1
            """,
        )
        _write(
            tmp_path / "sub" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def b(a: int) -> int:
                return a
            """,
        )
        cfg = PinoutConfig()
        modules = index_project(tmp_path, cfg)
        root_cf = (tmp_path / "conftest.py").resolve()
        sub_cf = (tmp_path / "sub" / "conftest.py").resolve()
        root_a = next(p for p in modules[root_cf].fixtures if p.name == "a")
        root_a_consumer = next(c for c in modules[root_cf].consumers if c.name == "a")
        sub_b = next(p for p in modules[sub_cf].fixtures if p.name == "b")
        sub_b_consumer = next(c for c in modules[sub_cf].consumers if c.name == "b")

        graph = ProjectGraph(
            root=tmp_path.resolve(),
            modules=modules,
            edges=[
                BindingEdge(
                    consumer=root_a_consumer,
                    param_name="b",
                    param_annotation="int",
                    provider=sub_b,
                    resolution="conftest",
                ),
                BindingEdge(
                    consumer=sub_b_consumer,
                    param_name="a",
                    param_annotation="int",
                    provider=root_a,
                    resolution="conftest",
                ),
            ],
            fixtures_by_key={
                (root_a.file, root_a.class_name, root_a.name, root_a.lineno): root_a,
                (sub_b.file, sub_b.class_name, sub_b.name, sub_b.lineno): sub_b,
            },
        )
        violations = check_cycles(graph)
        assert len(violations) == 1
        assert violations[0].code == "PIN006"
        assert "a -> b -> a" in violations[0].message

    def test_super_style_self_shadowing_no_cycle(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def db() -> str:
                return "root"
            """,
        )
        _write(
            tmp_path / "sub" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def db(db: str) -> str:
                return f"{db}+sub"
            """,
        )
        graph = self._build_graph_from_files(tmp_path)
        assert check_cycles(graph) == []

    def test_diamond_dag_no_cycle(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def base() -> int:
                return 1

            @pytest.fixture
            def left(base: int) -> int:
                return base

            @pytest.fixture
            def right(base: int) -> int:
                return base

            @pytest.fixture
            def top(left: int, right: int) -> int:
                return left + right
            """,
        )
        graph = self._build_graph_from_files(tmp_path)
        assert check_cycles(graph) == []

    def test_two_overlapping_cycles_both_reported(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def a(b: int, c: int) -> int:
                return b + c

            @pytest.fixture
            def b(a: int) -> int:
                return a

            @pytest.fixture
            def c(a: int) -> int:
                return a
            """,
        )
        graph = self._build_graph_from_files(tmp_path)
        violations = check_cycles(graph)
        assert len(violations) == 2
        messages = {v.message for v in violations}
        assert any("a -> b -> a" in m for m in messages)
        assert any("a -> c -> a" in m for m in messages)

    def test_cycle_via_dynamic_edge_flagged(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def a(request: pytest.FixtureRequest) -> int:
                return request.getfixturevalue("b")

            @pytest.fixture
            def b(a: int) -> int:
                return a
            """,
        )
        graph = self._build_graph_from_files(tmp_path)
        violations = check_cycles(graph)
        assert len(violations) == 1
        assert violations[0].code == "PIN006"

    def test_ignore_code_suppresses_cycle(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            # pinout: ignore=PIN006
            @pytest.fixture
            def a(b: int) -> int:
                return b

            @pytest.fixture
            def b(a: int) -> int:
                return a
            """,
        )
        graph = self._build_graph_from_files(tmp_path)
        assert check_cycles(graph) == []

    def test_disjoint_subdir_overrides_do_not_fabricate_phantom_cycle(self, tmp_path: Path) -> None:
        """Repro A: acyclic overrides in separate subdirs must not be stitched together."""
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def a(b: int) -> int:
                return b

            @pytest.fixture
            def b() -> int:
                return 1

            @pytest.fixture
            def c(d: int) -> int:
                return d

            @pytest.fixture
            def d() -> int:
                return 2
            """,
        )
        _write(
            tmp_path / "dir_one" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def b(c: int) -> int:
                return c
            """,
        )
        _write(
            tmp_path / "dir_two" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def d(a: int) -> int:
                return a
            """,
        )
        graph = self._build_graph_from_files(tmp_path)
        assert check_cycles(graph) == []

    def test_sibling_test_module_overrides_do_not_fabricate_phantom_cycle(
        self, tmp_path: Path
    ) -> None:
        """Repro B: acyclic overrides in sibling test modules must not be stitched together."""
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def a(b: int) -> int:
                return b

            @pytest.fixture
            def b() -> int:
                return 1

            @pytest.fixture
            def c(d: int) -> int:
                return d

            @pytest.fixture
            def d() -> int:
                return 2
            """,
        )
        _write(
            tmp_path / "test_one.py",
            """
            import pytest

            @pytest.fixture
            def b(c: int) -> int:
                return c

            def test_one(a: int) -> None:
                assert a == 2
            """,
        )
        _write(
            tmp_path / "test_two.py",
            """
            import pytest

            @pytest.fixture
            def d(a: int) -> int:
                return a

            def test_two(c: int) -> None:
                assert c == 1
            """,
        )
        graph = self._build_graph_from_files(tmp_path)
        assert check_cycles(graph) == []

    def test_multilevel_shadow_cycle_detected_regardless_of_shadow_pairs_order(
        self, tmp_path: Path
    ) -> None:
        """Deep override b(a) below intermediate super-shadow b(b) cycles with root a(b)."""
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def a(b: int) -> int:
                return b

            @pytest.fixture
            def b() -> int:
                return 1
            """,
        )
        _write(
            tmp_path / "mid" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def b(b: int) -> int:
                return b + 1
            """,
        )
        _write(
            tmp_path / "mid" / "alpha" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def b(a: int) -> int:
                return a
            """,
        )
        graph = self._build_graph_from_files(tmp_path)
        violations = check_cycles(graph)
        assert len(violations) == 1
        assert violations[0].code == "PIN006"
        assert "a -> b -> a" in violations[0].message

        graph.shadow_pairs.reverse()
        reversed_violations = check_cycles(graph)
        assert len(reversed_violations) == 1
        assert reversed_violations[0].code == "PIN006"
        assert "a -> b -> a" in reversed_violations[0].message


class TestCheckUntypedAndOrphaned:
    def test_fixture_annotation_policy_and_boundary_override(self, tmp_path: Path) -> None:
        root_cf = _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def root_untyped():
                return 1
            """,
        )
        strict_cf = _write(
            tmp_path / "strict" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def strict_untyped():
                return 2
            """,
        )
        legacy_cf = _write(
            tmp_path / "legacy" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def legacy_untyped():
                return 3
            """,
        )
        base_cfg = PinoutConfig(
            require_fixture_annotations="warn",
            boundaries=(
                BoundaryPolicy(path="strict", require_fixture_annotations="error"),
                BoundaryPolicy(path="legacy", require_fixture_annotations="off"),
            ),
        )
        modules = index_project(tmp_path, base_cfg)
        graph = resolve_graph(modules, get_all_manifest_fixtures(tmp_path), tmp_path, base_cfg)

        violations = check_untyped_and_orphaned(graph, base_cfg)
        by_file = {v.file: v for v in violations}
        assert set(by_file) == {root_cf.resolve(), strict_cf.resolve()}
        assert by_file[root_cf.resolve()].code == "PIN007"
        assert by_file[root_cf.resolve()].severity == "warning"
        assert by_file[strict_cf.resolve()].code == "PIN007"
        assert by_file[strict_cf.resolve()].severity == "error"
        assert legacy_cf.resolve() not in by_file

        off_cfg = PinoutConfig(require_fixture_annotations="off")
        assert check_untyped_and_orphaned(graph, off_cfg) == []

    def test_test_param_annotations_policy_and_exclusions(self, tmp_path: Path) -> None:
        test_file = _write(
            tmp_path / "test_params.py",
            """
            import pytest

            @pytest.fixture
            def db() -> str:
                return "pg"

            @pytest.fixture
            def setup() -> None:
                return None

            @pytest.fixture
            def ind(request: pytest.FixtureRequest) -> str:
                return str(request.param)

            @pytest.mark.usefixtures("setup")
            @pytest.mark.parametrize("x", [1, 2])
            @pytest.mark.parametrize("ind", ["a"], indirect=True)
            def test_mix(db, x, ind, request: pytest.FixtureRequest):
                _ = request.getfixturevalue("db")
                assert db and x and ind

            # pinout: ignore=PIN007
            def test_ignored(db):
                assert db
            """,
        )
        cfg = PinoutConfig(
            require_fixture_annotations="off",
            require_test_param_annotations="error",
        )
        modules = index_project(tmp_path, cfg)
        graph = resolve_graph(modules, get_all_manifest_fixtures(tmp_path), tmp_path, cfg)

        violations = check_untyped_and_orphaned(graph, cfg)
        assert all(v.code == "PIN007" and v.severity == "error" for v in violations)
        assert all(v.file == test_file.resolve() for v in violations)
        flagged_params = {v.message for v in violations}
        assert any("'db'" in msg for msg in flagged_params)
        assert any("'ind'" in msg for msg in flagged_params)
        assert not any("'x'" in msg for msg in flagged_params)
        assert not any("'setup'" in msg for msg in flagged_params)
        assert not any("test_ignored" in msg for msg in flagged_params)
        assert len(violations) == 2

        warn_cfg = PinoutConfig(
            require_fixture_annotations="off",
            require_test_param_annotations="warn",
        )
        warn_violations = check_untyped_and_orphaned(graph, warn_cfg)
        assert len(warn_violations) == 2
        assert all(v.severity == "warning" for v in warn_violations)

    def test_test_param_annotations_on_synthetic_graph_without_edges(self, tmp_path: Path) -> None:
        test_path = tmp_path / "test_synth.py"
        consumer = ConsumerSocket(
            name="test_one",
            qualname="test_one",
            kind="test",
            file=test_path,
            lineno=1,
            params=(
                ParamSpec("db", annotation=None),
                ParamSpec("x", annotation=None),
                ParamSpec("ind", annotation=None),
            ),
            parametrize=(
                ParametrizeBinding(argnames=("x",), indirect=False),
                ParametrizeBinding(argnames=("ind",), indirect=True),
            ),
        )
        graph = ProjectGraph(
            root=tmp_path,
            modules={
                test_path: ModuleIndex(file=test_path, is_conftest=False, consumers=[consumer])
            },
            edges=[],
        )
        cfg = PinoutConfig(require_fixture_annotations="off", require_test_param_annotations="warn")
        violations = check_untyped_and_orphaned(graph, cfg)
        assert len(violations) == 2
        assert all(v.code == "PIN007" and v.severity == "warning" for v in violations)

    def test_fixture_pin007_ignore_does_not_silence_untyped_test_param(
        self, tmp_path: Path
    ) -> None:
        _write(
            tmp_path / "test_ignore_scope.py",
            """
            import pytest

            # pinout: ignore=PIN007
            @pytest.fixture
            def raw():
                return 1

            def test_consumer(raw):
                assert raw == 1
            """,
        )
        cfg = PinoutConfig(
            require_fixture_annotations="error",
            require_test_param_annotations="error",
        )
        modules = index_project(tmp_path, cfg)
        graph = resolve_graph(modules, get_all_manifest_fixtures(tmp_path), tmp_path, cfg)
        violations = check_untyped_and_orphaned(graph, cfg)
        assert len(violations) == 1
        assert "'raw'" in violations[0].message
        assert "test_consumer" in violations[0].message

    def test_fail_on_unused_exclusions(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def unused_fix() -> int:
                return 0

            # pinout: ignore=PIN007
            @pytest.fixture
            def ignored_unused() -> int:
                return 0

            @pytest.fixture(autouse=True)
            def auto_fix() -> None:
                return None

            @pytest.fixture
            def used_by_marker() -> None:
                return None

            @pytest.fixture
            def used_dynamically() -> str:
                return "dyn"

            @pytest.fixture
            def shadowed_parent() -> str:
                return "parent"

            @pytest.fixture
            def indirect_fix(request: pytest.FixtureRequest) -> str:
                return str(request.param)
            """,
        )
        _write(
            tmp_path / "sub" / "conftest.py",
            """
            import pytest

            # pinout: override
            @pytest.fixture
            def shadowed_parent() -> str:
                return "child"
            """,
        )
        _write(
            tmp_path / "sub" / "test_use.py",
            """
            import pytest

            @pytest.mark.usefixtures("used_by_marker")
            @pytest.mark.parametrize("indirect_fix", ["v"], indirect=True)
            def test_all(
                shadowed_parent: str,
                indirect_fix: str,
                request: pytest.FixtureRequest,
            ) -> None:
                _ = request.getfixturevalue("used_dynamically")
                assert shadowed_parent and indirect_fix
            """,
        )
        cfg_off = PinoutConfig(require_fixture_annotations="off", fail_on_unused=False)
        modules = index_project(tmp_path, cfg_off)
        graph = resolve_graph(modules, get_all_manifest_fixtures(tmp_path), tmp_path, cfg_off)
        assert check_untyped_and_orphaned(graph, cfg_off) == []

        cfg_on = PinoutConfig(require_fixture_annotations="off", fail_on_unused=True)
        violations = check_untyped_and_orphaned(graph, cfg_on)
        assert len(violations) == 1
        assert violations[0].code == "PIN007"
        assert violations[0].severity == "error"
        assert "unused_fix" in violations[0].message


class TestAuditProject:
    def test_audit_project_end_to_end_and_deterministic_order(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "pyproject.toml",
            """
            [tool.pinout]
            type_checker = "fast-ast"
            strict_shadowing = true
            enforce_liskov_overrides = true
            require_fixture_annotations = "warn"
            require_test_param_annotations = "off"
            fail_on_unused = false
            """,
        )
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture(scope="session")
            def bad_scope(func_dep: int) -> int:
                return func_dep

            @pytest.fixture
            def func_dep() -> int:
                return 1

            @pytest.fixture
            def db() -> dict[str, int]:
                return {"a": 1}

            @pytest.fixture
            def _private() -> str:
                return "secret"

            @pytest.fixture
            def untyped():
                return 42

            @pytest.fixture
            def cyc_a(cyc_b: int) -> int:
                return cyc_b

            @pytest.fixture
            def cyc_b(cyc_a: int) -> int:
                return cyc_a
            """,
        )
        _write(
            tmp_path / "sub" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def db() -> str:
                return "broken"
            """,
        )
        _write(
            tmp_path / "sub" / "test_suite.py",
            """
            def test_contracts(db: int, _private: str, untyped: int, bad_scope: int) -> None:
                assert db and _private and untyped and bad_scope
            """,
        )

        result, graph = audit_project(tmp_path, fast=True)
        assert isinstance(result, AuditResult)
        assert isinstance(graph, ProjectGraph)
        assert result.indexed_conftests == 2
        assert result.indexed_fixtures == 8
        assert result.indexed_tests == 1
        assert result.backend_used == "fast-ast"
        assert result.typecheck_seconds >= 0.0
        assert result.total_seconds >= result.typecheck_seconds

        codes = {v.code for v in result.violations}
        assert {"PIN001", "PIN002", "PIN003", "PIN004", "PIN005", "PIN006", "PIN007"}.issubset(
            codes
        )
        sort_keys = [(str(v.file), v.lineno, v.code, v.message) for v in result.violations]
        assert sort_keys == sorted(sort_keys)

        # Repeated run produces identical ordering and violations.
        second, _ = audit_project(tmp_path, config=load_config(tmp_path), fast=True)
        assert second.violations == result.violations

    def test_audit_project_paths_includes_ancestor_conftest(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def root_val() -> int:
                return 1
            """,
        )
        _write(
            tmp_path / "pkg" / "sub" / "test_leaf.py",
            """
            def test_mismatch(root_val: str) -> None:
                assert root_val
            """,
        )
        _write(
            tmp_path / "other" / "test_ignored.py",
            """
            def test_ignored(root_val: str) -> None:
                assert root_val
            """,
        )

        result, _graph = audit_project(
            tmp_path,
            paths=[tmp_path / "pkg" / "sub"],
            fast=True,
        )
        assert result.indexed_conftests == 1
        assert result.indexed_tests == 1
        assert len(result.violations) == 1
        assert result.violations[0].code == "PIN001"
        assert result.violations[0].file == (tmp_path / "pkg" / "sub" / "test_leaf.py").resolve()

    def test_audit_project_forwards_type_checker_argument(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write(tmp_path / "test_ok.py", "def test_ok() -> None:\n    assert True\n")
        captured: list[str | None] = []

        def fake_check(
            graph: ProjectGraph, config: PinoutConfig, backend: str | None = None
        ) -> tuple[list[ContractViolation], str, float]:
            captured.append(backend)
            return [], str(backend), 0.01

        monkeypatch.setattr("pytest_pinout.auditor.check_type_contracts", fake_check)

        res_explicit, _ = audit_project(tmp_path, type_checker="mypy")
        assert captured[-1] == "mypy"
        assert res_explicit.backend_used == "mypy"

        res_fast, _ = audit_project(tmp_path, fast=True, type_checker="mypy")
        assert captured[-1] == "fast-ast"
        assert res_fast.backend_used == "fast-ast"

    def test_audit_project_respects_consumer_and_provider_ignore_codes(
        self, tmp_path: Path
    ) -> None:
        _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def _secret() -> str:
                return "s"

            @pytest.fixture
            def func_dep() -> int:
                return 1

            # pinout: ignore=PIN005
            @pytest.fixture(scope="session")
            def allowed_scope(func_dep: int) -> int:
                return func_dep
            """,
        )
        _write(
            tmp_path / "test_ign.py",
            """
            # pinout: ignore=PIN004
            def test_uses_secret(_secret: str, allowed_scope: int) -> None:
                assert _secret and allowed_scope
            """,
        )
        result, _ = audit_project(tmp_path, fast=True)
        assert result.violations == []

    def test_audit_project_scoped_paths_skips_ancestor_pin007(self, tmp_path: Path) -> None:
        _write(
            tmp_path / "tests" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def sibling_only() -> str:
                return "used-by-other"

            @pytest.fixture
            def ancestor_untyped():
                return 1
            """,
        )
        _write(
            tmp_path / "tests" / "other" / "test_other.py",
            """
            def test_other(sibling_only: str) -> None:
                assert sibling_only
            """,
        )
        _write(
            tmp_path / "tests" / "sub" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def local_unused() -> int:
                return 0
            """,
        )
        _write(
            tmp_path / "tests" / "sub" / "test_sub.py",
            """
            def test_sub(ancestor_untyped: int) -> None:
                assert ancestor_untyped == 1
            """,
        )

        cfg = PinoutConfig(
            require_fixture_annotations="warn",
            fail_on_unused=True,
        )
        result, _ = audit_project(
            tmp_path,
            config=cfg,
            paths=[tmp_path / "tests" / "sub"],
            fast=True,
        )
        assert len(result.violations) == 1
        violation = result.violations[0]
        assert violation.code == "PIN007"
        assert violation.file == (tmp_path / "tests" / "sub" / "conftest.py").resolve()
        assert "local_unused" in violation.message

    def test_audit_project_nonexistent_path_does_not_audit_ancestor_conftest(
        self, tmp_path: Path
    ) -> None:
        _write(
            tmp_path / "tests" / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def ancestor_untyped():
                return 1
            """,
        )
        cfg = PinoutConfig(
            require_fixture_annotations="error",
            fail_on_unused=True,
        )
        result, graph = audit_project(
            tmp_path,
            config=cfg,
            paths=[tmp_path / "tests" / "does_not_exist"],
            fast=True,
        )
        assert result.violations == []
        assert result.indexed_conftests == 0
        assert result.indexed_fixtures == 0
        assert result.indexed_tests == 0
        assert graph.modules == {}
