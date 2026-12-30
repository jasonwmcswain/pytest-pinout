"""Tests for pytest_pinout.indexer."""

from __future__ import annotations

import textwrap
from pathlib import Path

from pytest_pinout.indexer import (
    discover_files,
    index_file,
    index_project,
    parse_pinout_directives,
)
from pytest_pinout.model import BoundaryPolicy, PinoutConfig


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")
    return path


def _default_config(**overrides: object) -> PinoutConfig:
    return PinoutConfig(**overrides)  # type: ignore[arg-type]


class TestParsePinoutDirectives:
    def test_override_and_visibility_and_deprecated(self) -> None:
        assert parse_pinout_directives(["# pinout: override"]) == (True, None, frozenset())
        assert parse_pinout_directives(["# pinout: visibility=public"]) == (
            False,
            "public",
            frozenset(),
        )
        assert parse_pinout_directives(["# pinout: visibility=subtree"]) == (
            False,
            "subtree",
            frozenset(),
        )
        assert parse_pinout_directives(["# pinout: visibility=local"]) == (
            False,
            "local",
            frozenset(),
        )
        assert parse_pinout_directives(["# pinout: visibility=deprecated"]) == (
            False,
            "deprecated",
            frozenset(),
        )
        assert parse_pinout_directives(["# pinout: deprecated"]) == (
            False,
            "deprecated",
            frozenset(),
        )

    def test_ignore_codes_and_combined_directives(self) -> None:
        assert parse_pinout_directives(["# pinout: ignore=PIN001,PIN007"]) == (
            False,
            None,
            frozenset({"PIN001", "PIN007"}),
        )
        assert parse_pinout_directives(["# pinout: ignore=PIN001, PIN007"]) == (
            False,
            None,
            frozenset({"PIN001", "PIN007"}),
        )
        assert parse_pinout_directives(
            ["# pinout: override, visibility=public, ignore=pin001,pin007"]
        ) == (True, "public", frozenset({"PIN001", "PIN007"}))
        assert parse_pinout_directives(
            [
                "# pinout: override",
                "# pinout: visibility=local",
                "# pinout: ignore=PIN002; PIN009",
            ]
        ) == (True, "local", frozenset({"PIN002", "PIN009"}))

    def test_ignore_followed_by_other_directive_and_trailing_prose(self) -> None:
        assert parse_pinout_directives(
            ["# pinout: ignore=PIN001,PIN007, override  # reason for override"]
        ) == (True, None, frozenset({"PIN001", "PIN007"}))
        assert parse_pinout_directives(["# pinout: override # visibility=public ignored"]) == (
            True,
            None,
            frozenset(),
        )

    def test_unrelated_and_invalid_comments_ignored(self) -> None:
        assert parse_pinout_directives(
            [
                "# regular comment",
                "# not a pinout: override",
                "# type: ignore[arg-type]",
                "# noqa: E501",
                "# pinout: visibility=unknown",
            ]
        ) == (False, None, frozenset())


class TestFixtureDetection:
    def test_fixture_decorator_variants_and_aliases(self, tmp_path: Path) -> None:
        file = _write(
            tmp_path / "conftest.py",
            """
            import pytest
            import pytest as pt
            import pytest_asyncio
            from pytest import fixture
            from pytest import fixture as fx

            @pytest.fixture
            def plain_fix() -> int:
                return 1

            @pytest.fixture()
            def called_fix() -> str:
                return "ok"

            @fixture
            def bare_fix() -> float:
                return 1.5

            @fx()
            def alias_import_fix() -> bytes:
                return b"x"

            @pytest_asyncio.fixture
            async def async_fix() -> int:
                return 2

            @pytest.yield_fixture
            def yield_fix():
                yield 3

            @pt.fixture(name="alias", scope="module", autouse=True, params=[1, 2])
            def aliased_func(plain_fix: int) -> dict[str, int]:
                return {"a": plain_fix}

            def get_scope() -> str:
                return "session"

            @pytest.fixture(scope=get_scope)
            def dynamic_scope_fix() -> bool:
                return True
            """,
        )

        mod = index_file(file, tmp_path, _default_config())
        assert mod is not None
        assert mod.is_conftest is True
        by_name = {pin.name: pin for pin in mod.fixtures}
        assert set(by_name) == {
            "plain_fix",
            "called_fix",
            "bare_fix",
            "alias_import_fix",
            "async_fix",
            "yield_fix",
            "alias",
            "dynamic_scope_fix",
        }

        assert by_name["plain_fix"].scope == "function"
        assert by_name["plain_fix"].return_annotation == "int"
        assert by_name["plain_fix"].is_async is False
        assert by_name["plain_fix"].owner_dir == tmp_path.resolve()

        assert by_name["async_fix"].is_async is True
        assert by_name["async_fix"].return_annotation == "int"

        assert by_name["yield_fix"].is_generator is True
        assert by_name["yield_fix"].return_annotation is None

        aliased = by_name["alias"]
        assert aliased.func_name == "aliased_func"
        assert aliased.scope == "module"
        assert aliased.autouse is True
        assert aliased.has_params is True
        assert aliased.dynamic_scope is False
        assert aliased.params == ("plain_fix",)
        assert aliased.param_specs[0].annotation == "int"
        assert aliased.return_annotation == "dict[str, int]"

        dyn = by_name["dynamic_scope_fix"]
        assert dyn.scope == "function"
        assert dyn.dynamic_scope is True

    def test_bare_fixture_shadowed_by_non_pytest_import_or_def_is_ignored(
        self, tmp_path: Path
    ) -> None:
        other = _write(
            tmp_path / "test_other.py",
            """
            from custom_lib import fixture

            @fixture
            def not_pytest_fix():
                return 1
            """,
        )
        local_def = _write(
            tmp_path / "test_local.py",
            """
            def fixture(fn):
                return fn

            @fixture
            def also_not_pytest():
                return 2
            """,
        )
        mod1 = index_file(other, tmp_path, _default_config())
        mod2 = index_file(local_def, tmp_path, _default_config())
        assert mod1 is not None and mod1.fixtures == []
        assert mod2 is not None and mod2.fixtures == []

    def test_pinout_decorators_and_comment_directives_on_fixtures(self, tmp_path: Path) -> None:
        file = _write(
            tmp_path / "conftest.py",
            """
            import pytest
            import pytest_pinout as pinout
            from pytest_pinout import deprecated, override, visibility

            @pinout.override
            @pinout.visibility("public")
            @pytest.fixture
            def dec_fix() -> int:
                return 1

            @pinout.deprecated
            @pytest.fixture
            def dep_fix() -> int:
                return 2

            @override
            @visibility("local")
            @pytest.fixture
            def direct_dec_fix() -> int:
                return 3

            @deprecated
            @pytest.fixture
            def direct_dep_fix() -> int:
                return 4

            # pinout: override
            @pytest.fixture  # pinout: visibility=public
            def comment_above_and_inline(
                x: int,  # pinout: ignore=PIN001,PIN007
            ) -> int:
                return x

            @pytest.fixture
            def comment_on_def():  # pinout: deprecated
                # pinout: override
                return 1

            @pytest.fixture  # pinout: override
            def one_liner(): return 1
            """,
        )

        mod = index_file(file, tmp_path, _default_config())
        assert mod is not None
        by_name = {pin.name: pin for pin in mod.fixtures}

        assert by_name["dec_fix"].explicit_override is True
        assert by_name["dec_fix"].visibility == "public"
        assert by_name["dec_fix"].visibility_explicit is True

        assert by_name["dep_fix"].visibility == "deprecated"
        assert by_name["dep_fix"].visibility_explicit is True

        assert by_name["direct_dec_fix"].explicit_override is True
        assert by_name["direct_dec_fix"].visibility == "local"
        assert by_name["direct_dec_fix"].visibility_explicit is True

        assert by_name["direct_dep_fix"].visibility == "deprecated"
        assert by_name["direct_dep_fix"].visibility_explicit is True

        combo = by_name["comment_above_and_inline"]
        assert combo.explicit_override is True
        assert combo.visibility == "public"
        assert combo.visibility_explicit is True
        assert combo.ignore_codes == frozenset({"PIN001", "PIN007"})

        on_def = by_name["comment_on_def"]
        assert on_def.visibility == "deprecated"
        assert on_def.visibility_explicit is True
        # Comment inside the function body after the header colon is ignored.
        assert on_def.explicit_override is False

        assert by_name["one_liner"].explicit_override is True

    def test_generator_detection_ignores_nested_scopes(self, tmp_path: Path) -> None:
        file = _write(
            tmp_path / "conftest.py",
            """
            import pytest

            @pytest.fixture
            def direct_yield():
                if True:
                    yield 1

            @pytest.fixture
            def direct_yield_from():
                yield from [1, 2]

            @pytest.fixture
            def nested_gen():
                def inner():
                    yield 1
                async def async_inner():
                    yield 2
                class Helper:
                    def gen(self):
                        yield 3
                return (x for x in [1, 2])
            """,
        )

        mod = index_file(file, tmp_path, _default_config())
        assert mod is not None
        by_name = {pin.name: pin for pin in mod.fixtures}
        assert by_name["direct_yield"].is_generator is True
        assert by_name["direct_yield_from"].is_generator is True
        assert by_name["nested_gen"].is_generator is False

    def test_boundary_default_visibility(self, tmp_path: Path) -> None:
        config = _default_config(
            boundaries=(
                BoundaryPolicy(path="tests/public/", default_visibility="public"),
                BoundaryPolicy(path="tests/internal/", default_visibility="local"),
            )
        )
        pub_file = _write(
            tmp_path / "tests/public/conftest.py",
            """
            import pytest

            @pytest.fixture
            def implicit_pub():
                return 1

            @pytest.fixture  # pinout: visibility=local
            def explicit_local():
                return 2
            """,
        )
        int_file = _write(
            tmp_path / "tests/internal/conftest.py",
            """
            import pytest

            @pytest.fixture
            def implicit_local():
                return 1
            """,
        )

        pub_mod = index_file(pub_file, tmp_path, config)
        int_mod = index_file(int_file, tmp_path, config)
        assert pub_mod is not None and int_mod is not None
        pub_by_name = {p.name: p for p in pub_mod.fixtures}
        assert pub_by_name["implicit_pub"].visibility == "public"
        assert pub_by_name["implicit_pub"].visibility_explicit is False
        assert pub_by_name["explicit_local"].visibility == "local"
        assert pub_by_name["explicit_local"].visibility_explicit is True

        assert int_mod.fixtures[0].visibility == "local"
        assert int_mod.fixtures[0].visibility_explicit is False


class TestConsumersAndParamStripping:
    def test_consumer_extraction_and_class_exclusions(self, tmp_path: Path) -> None:
        file = _write(
            tmp_path / "test_consumers.py",
            """
            import unittest
            from unittest import TestCase
            import pytest

            def test_sync(db: int) -> None:
                pass

            async def test_async(client: str) -> None:
                pass

            @pytest.fixture(name="aliased_fix")
            def _make_fix(dep: int) -> int:
                return dep

            class TestSuite:
                @pytest.fixture
                def local_fix(self, db: int) -> int:
                    return db

                def test_method(self, local_fix: int) -> None:
                    pass

                @classmethod
                def test_cls_method(cls, db: int) -> None:
                    pass

                @staticmethod
                def test_static_method(self: int) -> None:
                    pass

            class TestUnittestQualified(unittest.TestCase):
                def test_ignored(self, db):
                    pass

            class TestUnittestDirect(TestCase):
                def test_ignored(self, db):
                    pass

            class BaseLocal(TestCase):
                pass

            class TestDerivedFromLocal(BaseLocal):
                def test_ignored(self, db):
                    pass

            class TestWithInit:
                def __init__(self) -> None:
                    pass

                def test_ignored(self, db):
                    pass

            class Helper:
                def test_not_collected(self, db):
                    pass
            """,
        )

        mod = index_file(file, tmp_path, _default_config())
        assert mod is not None
        assert [p.name for p in mod.fixtures] == ["aliased_fix", "local_fix"]
        assert mod.fixtures[1].class_name == "TestSuite"

        consumers = {c.qualname: c for c in mod.consumers}
        assert set(consumers) == {
            "test_sync",
            "test_async",
            "_make_fix",
            "TestSuite.local_fix",
            "TestSuite.test_method",
            "TestSuite.test_cls_method",
            "TestSuite.test_static_method",
        }
        assert consumers["test_sync"].kind == "test"
        assert consumers["test_sync"].is_async is False
        assert consumers["test_async"].is_async is True
        assert consumers["_make_fix"].kind == "fixture"
        assert consumers["_make_fix"].name == "aliased_fix"
        assert [p.name for p in consumers["_make_fix"].params] == ["dep"]
        assert consumers["TestSuite.local_fix"].kind == "fixture"
        assert [p.name for p in consumers["TestSuite.local_fix"].params] == ["db"]
        assert [p.name for p in consumers["TestSuite.test_method"].params] == ["local_fix"]
        assert [p.name for p in consumers["TestSuite.test_cls_method"].params] == ["db"]
        # @staticmethod does not strip first argument even when named self.
        assert [p.name for p in consumers["TestSuite.test_static_method"].params] == ["self"]

    def test_param_stripping_for_varargs_patch_and_hypothesis(self, tmp_path: Path) -> None:
        file = _write(
            tmp_path / "test_stripping.py",
            """
            import unittest.mock
            import unittest.mock as m
            from unittest.mock import patch
            import hypothesis
            from hypothesis import given, strategies as st

            def test_varargs(db, *args, **kwargs):
                pass

            @unittest.mock.patch("mod.a")
            @m.patch.object(object, "b")
            @patch("mod.c")
            @patch("mod.d", new=object())
            @patch.object(object, "e", new=object())
            @patch.dict("os.environ", {"K": "V"})
            def test_patches(mock_c, mock_b, mock_a, real_fixture):
                pass

            @hypothesis.given(x=st.integers(), y=st.text())
            def test_given_kwargs(db, x, y):
                pass

            @given(st.integers(), st.text())
            def test_given_pos(a, b, db):
                pass

            @patch("mod.target")
            @given(x=st.integers())
            def test_patch_then_given(mock_target, x, db):
                pass

            @given(x=st.integers())
            @patch("mod.target")
            def test_given_then_patch(x, mock_target, db):
                pass

            def test_module_self(self, db):
                pass
            """,
        )

        mod = index_file(file, tmp_path, _default_config())
        assert mod is not None
        by_name = {c.name: [p.name for p in c.params] for c in mod.consumers}
        assert by_name["test_varargs"] == ["db"]
        assert by_name["test_patches"] == ["real_fixture"]
        assert by_name["test_given_kwargs"] == ["db"]
        assert by_name["test_given_pos"] == ["db"]
        assert by_name["test_patch_then_given"] == ["db"]
        assert by_name["test_given_then_patch"] == ["db"]
        assert by_name["test_module_self"] == ["self", "db"]


class TestMarkersDynamicAndPlugins:
    def test_parametrize_usefixtures_getfixturevalue_and_pytest_plugins(
        self, tmp_path: Path
    ) -> None:
        file = _write(
            tmp_path / "test_marks.py",
            """
            import pytest

            pytest_plugins = ["pkg.plugin_a", "pkg.plugin_b"]
            pytestmark = [
                pytest.mark.parametrize("env", ["dev", "prod"], indirect=True),
                pytest.mark.usefixtures("mod_setup"),
            ]

            @pytest.mark.parametrize("a, b", [(1, 2)])
            @pytest.mark.parametrize(["c", "d"], [(3, 4)], indirect=["c"])
            @pytest.mark.usefixtures("fn_setup", "other_setup")
            def test_func(env, a, b, c, d, request, dynamic_var):
                request.getfixturevalue("dyn_fix")
                request.getfixturevalue(argname="kw_dyn_fix")
                request.getfixturevalue(dynamic_var)
                def inner():
                    request.getfixturevalue("inner_ignored")

            @pytest.mark.parametrize(("k", "v"), [("x", 1)])
            @pytest.mark.usefixtures("cls_setup")
            class TestMarked:
                @pytest.fixture
                def cls_fix(self, request):
                    request.getfixturevalue("fix_dyn")
                    return 1

                def test_in_class(self, env, k, v):
                    pass
            """,
        )

        mod = index_file(file, tmp_path, _default_config())
        assert mod is not None
        assert mod.pytest_plugins == ["pkg.plugin_a", "pkg.plugin_b"]

        consumers = {c.qualname: c for c in mod.consumers}
        fn = consumers["test_func"]
        assert [(b.argnames, b.indirect) for b in fn.parametrize] == [
            (("env",), True),
            (("a", "b"), False),
            (("c", "d"), ("c",)),
        ]
        assert fn.usefixtures == ("mod_setup", "fn_setup", "other_setup")
        assert fn.dynamic_fixtures == ("dyn_fix", "kw_dyn_fix")

        cls_test = consumers["TestMarked.test_in_class"]
        assert [(b.argnames, b.indirect) for b in cls_test.parametrize] == [
            (("env",), True),
            (("k", "v"), False),
        ]
        assert cls_test.usefixtures == ("mod_setup", "cls_setup")

        cls_fix = consumers["TestMarked.cls_fix"]
        assert cls_fix.parametrize == ()
        assert cls_fix.usefixtures == ()
        assert cls_fix.dynamic_fixtures == ("fix_dyn",)

    def test_pytest_plugins_string_and_tuple(self, tmp_path: Path) -> None:
        s_file = _write(tmp_path / "conftest.py", 'pytest_plugins = "single.plugin"\n')
        t_file = _write(
            tmp_path / "tests/conftest.py",
            'pytest_plugins: tuple[str, ...] = ("p1", "p2")\n',
        )
        s_mod = index_file(s_file, tmp_path, _default_config())
        t_mod = index_file(t_file, tmp_path, _default_config())
        assert s_mod is not None and s_mod.pytest_plugins == ["single.plugin"]
        assert t_mod is not None and t_mod.pytest_plugins == ["p1", "p2"]


class TestErrorHandlingAndMetadata:
    def test_invalid_files_return_none(self, tmp_path: Path) -> None:
        syntax_bad = _write(tmp_path / "test_syntax.py", "def broken(:\n    pass\n")
        utf8_bad = tmp_path / "test_bytes.py"
        utf8_bad.write_bytes(b"\xff\xfe\x00invalid")
        null_bad = tmp_path / "test_null.py"
        null_bad.write_bytes(b"def test_x(): pass\x00")
        missing = tmp_path / "test_missing.py"

        cfg = _default_config()
        assert index_file(syntax_bad, tmp_path, cfg) is None
        assert index_file(utf8_bad, tmp_path, cfg) is None
        assert index_file(null_bad, tmp_path, cfg) is None
        assert index_file(missing, tmp_path, cfg) is None

    def test_imports_type_checking_class_bases_and_local_classes(self, tmp_path: Path) -> None:
        source = textwrap.dedent(
            """
            from __future__ import annotations

            import typing
            from typing import TYPE_CHECKING, NewType, TypeAlias, TypeVar

            if TYPE_CHECKING:
                from pkg.types import Service

            if typing.TYPE_CHECKING:
                from pkg.other import Repo

            T = TypeVar("T")
            UserId = NewType("UserId", int)
            AliasMap: TypeAlias = dict[str, int]
            SimpleAlias = list[str]
            UnionAlias = int | str
            DATA = mapping["key"]

            class Base:
                pass

            class Child(Base):
                pass
            """
        ).lstrip("\n")
        file = _write(tmp_path / "conftest.py", source)

        mod = index_file(file, tmp_path, _default_config())
        assert mod is not None
        assert mod.module_source == source
        assert mod.local_classes == ["Base", "Child"]
        assert mod.class_bases == {"Base": (), "Child": ("Base",)}
        assert "from __future__ import annotations" in mod.imports_source
        assert "import typing" in mod.imports_source
        assert "from typing import TYPE_CHECKING, NewType, TypeAlias, TypeVar" in mod.imports_source
        assert "T = TypeVar('T')" in mod.imports_source
        assert "UserId = NewType('UserId', int)" in mod.imports_source
        assert "AliasMap: TypeAlias = dict[str, int]" in mod.imports_source
        assert "SimpleAlias = list[str]" in mod.imports_source
        assert "UnionAlias = int | str" in mod.imports_source
        assert all("mapping" not in stmt for stmt in mod.imports_source)
        assert mod.type_checking_source == [
            "from pkg.types import Service",
            "from pkg.other import Repo",
        ]


class TestDiscoverAndIndexProject:
    def test_discover_and_index_respects_testpaths_ignores_and_local_plugins(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / ".worktrees" / "repo"
        root.mkdir(parents=True)

        root_conftest = _write(
            root / "conftest.py",
            """
            pytest_plugins = ["local_plugins.shared", "src_plugin", "external_nonexistent"]
            """,
        )
        test_a = _write(root / "tests/test_alpha.py", "def test_a(): pass\n")
        test_b = _write(root / "tests/sub/beta_test.py", "def test_b(): pass\n")
        sub_conftest = _write(
            root / "tests/sub/conftest.py",
            """
            pytest_plugins = ["sibling_plug"]
            """,
        )
        sibling_plug = _write(
            root / "tests/sub/sibling_plug.py",
            """
            import pytest
            @pytest.fixture
            def sib_fix() -> int:
                return 1
            """,
        )
        local_plug = _write(
            root / "local_plugins/shared.py",
            """
            pytest_plugins = ["local_plugins.nested"]
            import pytest
            @pytest.fixture
            def shared_fix() -> str:
                return "s"
            """,
        )
        nested_plug = _write(
            root / "local_plugins/nested.py",
            """
            pytest_plugins = ["local_plugins.shared"]
            import pytest
            @pytest.fixture
            def nested_fix() -> float:
                return 1.0
            """,
        )
        src_plug = _write(
            root / "src/src_plugin/__init__.py",
            """
            import pytest
            @pytest.fixture
            def src_fix() -> bool:
                return True
            """,
        )

        # Should all be ignored during discovery.
        _write(root / "tests/helper.py", "def helper(): pass\n")
        _write(root / "other/test_outside_testpaths.py", "def test_no(): pass\n")
        _write(root / "tests/.pinout_cache/test_bad.py", "def test_bad(): pass\n")
        _write(root / "tests/.venv/test_bad.py", "def test_bad(): pass\n")
        _write(root / "tests/.git/test_bad.py", "def test_bad(): pass\n")
        _write(root / "tests/.worktrees/test_bad.py", "def test_bad(): pass\n")

        cfg = _default_config(testpaths=("tests",))
        discovered = discover_files(root, cfg)
        assert discovered == sorted(
            [root_conftest.resolve(), test_a.resolve(), sub_conftest.resolve(), test_b.resolve()]
        )

        indexed = index_project(root, cfg)
        assert set(indexed) == {
            root_conftest.resolve(),
            test_a.resolve(),
            sub_conftest.resolve(),
            test_b.resolve(),
            local_plug.resolve(),
            nested_plug.resolve(),
            src_plug.resolve(),
            sibling_plug.resolve(),
        }
        assert [p.name for p in indexed[local_plug.resolve()].fixtures] == ["shared_fix"]
        assert [p.name for p in indexed[nested_plug.resolve()].fixtures] == ["nested_fix"]
        assert [p.name for p in indexed[src_plug.resolve()].fixtures] == ["src_fix"]
        assert [p.name for p in indexed[sibling_plug.resolve()].fixtures] == ["sib_fix"]

    def test_discover_explicit_paths(self, tmp_path: Path) -> None:
        t1 = _write(tmp_path / "pkg/test_one.py", "def test_1(): pass\n")
        t2 = _write(tmp_path / "pkg/custom.py", "def test_2(): pass\n")
        _write(tmp_path / "pkg/test_other.py", "def test_3(): pass\n")

        cfg = _default_config()
        assert discover_files(tmp_path, cfg, paths=[t1, t2]) == sorted([t1.resolve(), t2.resolve()])
