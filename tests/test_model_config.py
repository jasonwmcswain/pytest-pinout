"""Tests for package metadata, decorators, data model, and config loading."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import pytest_pinout
from pytest_pinout import __version__, deprecated, override, visibility
from pytest_pinout.config import load_config, match_boundary
from pytest_pinout.model import (
    SCOPE_RANK,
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
)


def test_version_and_decorators_preserve_identity() -> None:
    assert __version__ == "1.0.1"
    assert pytest_pinout.__version__ == "1.0.1"

    def fn_override() -> int:
        return 1

    decorated_override = override(fn_override)
    assert decorated_override is fn_override
    assert decorated_override._pinout_override is True  # type: ignore[attr-defined]

    def fn_public() -> int:
        return 2

    decorated_public = visibility("public")(fn_public)
    assert decorated_public is fn_public
    assert decorated_public._pinout_visibility == "public"  # type: ignore[attr-defined]

    def fn_deprecated() -> int:
        return 3

    decorated_deprecated = deprecated(fn_deprecated)
    assert decorated_deprecated is fn_deprecated
    assert decorated_deprecated._pinout_visibility == "deprecated"  # type: ignore[attr-defined]


def test_visibility_decorator_rejects_invalid_level() -> None:
    with pytest.raises(ValueError, match="visibility"):
        visibility("internal")  # type: ignore[arg-type]


def test_scope_rank_ordering() -> None:
    assert (
        SCOPE_RANK["function"]
        < SCOPE_RANK["class"]
        < SCOPE_RANK["module"]
        < SCOPE_RANK["package"]
        < SCOPE_RANK["session"]
    )


def test_parametrize_binding_is_indirect() -> None:
    direct = ParametrizeBinding(argnames=("a", "b"), indirect=False)
    assert direct.is_indirect("a") is False
    assert direct.is_indirect("b") is False

    all_indirect = ParametrizeBinding(argnames=("a", "b"), indirect=True)
    assert all_indirect.is_indirect("a") is True
    assert all_indirect.is_indirect("b") is True
    assert all_indirect.is_indirect("c") is False

    partial = ParametrizeBinding(argnames=("a", "b"), indirect=("a",))
    assert partial.is_indirect("a") is True
    assert partial.is_indirect("b") is False


def test_value_objects_immutability_and_defaults() -> None:
    spec = ParamSpec(name="db", annotation="str", default=None)
    assert spec.has_default is False

    pin = FixturePin(
        name="db",
        func_name="db",
        file=Path("tests/conftest.py"),
        lineno=10,
        scope="session",
        return_annotation="str",
        is_generator=False,
        is_async=False,
    )
    assert pin.autouse is False
    assert pin.visibility == "subtree"
    assert pin.visibility_explicit is False
    assert pin.explicit_override is False
    assert pin.params == ()
    assert pin.param_specs == ()
    assert pin.owner_dir == Path()
    assert pin.class_name is None
    assert pin.is_builtin is False
    assert pin.plugin_name is None
    assert pin.dynamic_scope is False
    assert pin.has_params is False
    assert pin.ignore_codes == frozenset()

    consumer = ConsumerSocket(
        name="test_x",
        qualname="test_x",
        kind="test",
        file=Path("tests/test_x.py"),
        lineno=5,
    )
    assert consumer.params == ()
    assert consumer.class_name is None
    assert consumer.parametrize == ()
    assert consumer.usefixtures == ()
    assert consumer.dynamic_fixtures == ()
    assert consumer.ignore_codes == frozenset()
    assert consumer.is_async is False

    edge = BindingEdge(
        consumer=consumer,
        param_name="db",
        param_annotation="str",
        provider=pin,
        resolution="conftest",
    )
    assert edge.shadow_chain == ()

    violation = ContractViolation(
        code="PIN001",
        severity="error",
        file=Path("tests/test_x.py"),
        lineno=5,
        message="mismatch",
    )
    assert violation.provider_ref is None
    assert violation.remediation is None
    assert violation.consumer_ref is None

    policy = BoundaryPolicy(path="tests/conftest.py")
    assert policy.default_visibility is None
    assert policy.require_fixture_annotations is None

    for obj, attr, val in [
        (spec, "name", "other"),
        (ParametrizeBinding(argnames=("a",)), "indirect", True),
        (pin, "scope", "function"),
        (consumer, "kind", "fixture"),
        (edge, "resolution", "unresolved"),
        (violation, "severity", "warning"),
        (policy, "path", "other"),
    ]:
        with pytest.raises(FrozenInstanceError):
            setattr(obj, attr, val)


def test_mutable_container_defaults_are_isolated() -> None:
    m1 = ModuleIndex(file=Path("a.py"), is_conftest=False)
    m2 = ModuleIndex(file=Path("b.py"), is_conftest=True)
    m1.fixtures.append(
        FixturePin(
            name="f",
            func_name="f",
            file=Path("a.py"),
            lineno=1,
            scope="function",
            return_annotation=None,
            is_generator=False,
            is_async=False,
        )
    )
    assert m2.fixtures == []
    assert m1.consumers == []
    assert m1.pytest_plugins == []
    assert m1.class_bases == {}
    assert m1.local_classes == []
    assert m1.imports_source == []
    assert m1.type_checking_source == []
    assert m1.module_source == ""

    g1 = ProjectGraph(root=Path("."))
    g2 = ProjectGraph(root=Path("."))
    g1.edges.clear()
    assert g1.modules == {}
    assert g1.shadow_pairs == []
    assert g1.plugin_fixtures == {}
    assert g1.fixtures_by_key == {}
    assert g1.modules is not g2.modules
    assert g1.edges is not g2.edges


def test_load_config_defaults_when_missing(tmp_path: Path) -> None:
    cfg = load_config(tmp_path)
    assert cfg == PinoutConfig()
    assert cfg.type_checker == "auto"
    assert cfg.strict_shadowing is True
    assert cfg.enforce_liskov_overrides is True
    assert cfg.require_fixture_annotations == "warn"
    assert cfg.require_test_param_annotations == "off"
    assert cfg.fail_on_unused is False
    assert cfg.runtime_mode == "off"
    assert cfg.runtime_sample_size == 5
    assert cfg.use_beartype is False
    assert cfg.testpaths == ()
    assert cfg.python_files == ("test_*.py", "*_test.py")
    assert cfg.boundaries == ()


def test_load_config_parses_full_pyproject(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[tool.pytest.ini_options]
testpaths = ["tests", "integration"]
python_files = ["check_*.py", "test_*.py"]
pinout_runtime_mode = "strict"
pinout_runtime_sample_size = 12
pinout_use_beartype = true

[tool.pinout]
type_checker = "pyright"
strict_shadowing = false
enforce_liskov_overrides = false
require_fixture_annotations = "error"
require_test_param_annotations = "warn"
fail_on_unused = true

[[tool.pinout.boundaries]]
path = "tests/conftest.py"
default_visibility = "public"
require_fixture_annotations = "error"

[[tool.pinout.boundaries]]
path = "tests/unit"
default_visibility = "local"
""",
        encoding="utf-8",
    )

    cfg = load_config(tmp_path)
    assert cfg.testpaths == ("tests", "integration")
    assert cfg.python_files == ("check_*.py", "test_*.py")
    assert cfg.runtime_mode == "strict"
    assert cfg.runtime_sample_size == 12
    assert cfg.use_beartype is True
    assert cfg.type_checker == "pyright"
    assert cfg.strict_shadowing is False
    assert cfg.enforce_liskov_overrides is False
    assert cfg.require_fixture_annotations == "error"
    assert cfg.require_test_param_annotations == "warn"
    assert cfg.fail_on_unused is True
    assert cfg.boundaries == (
        BoundaryPolicy(
            path="tests/conftest.py",
            default_visibility="public",
            require_fixture_annotations="error",
        ),
        BoundaryPolicy(
            path="tests/unit",
            default_visibility="local",
            require_fixture_annotations=None,
        ),
    )


def test_load_config_explicit_pyproject_path_and_string_ini_values(tmp_path: Path) -> None:
    custom = tmp_path / "custom.toml"
    custom.write_text(
        """
[tool.pytest.ini_options]
testpaths = "tests extra_tests"
python_files = "test_*.py"
""",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path, pyproject_path=custom)
    assert cfg.testpaths == ("tests", "extra_tests")
    assert cfg.python_files == ("test_*.py",)


@pytest.mark.parametrize(
    ("toml_text", "match"),
    [
        ('[tool.pinout]\ntype_checker = "bogus"\n', "type_checker"),
        ('[tool.pinout]\nrequire_fixture_annotations = "strict"\n', "require_fixture_annotations"),
        (
            '[tool.pinout]\nrequire_test_param_annotations = "maybe"\n',
            "require_test_param_annotations",
        ),
        ('[tool.pytest.ini_options]\npinout_runtime_mode = "always"\n', "pinout_runtime_mode"),
        ("[tool.pytest.ini_options]\npinout_runtime_sample_size = 0\n", "sample_size"),
        ("[tool.pytest.ini_options]\npinout_runtime_sample_size = true\n", "sample_size"),
        (
            '[[tool.pinout.boundaries]]\npath = "tests"\ndefault_visibility = "secret"\n',
            "default_visibility",
        ),
        (
            '[[tool.pinout.boundaries]]\npath = "tests"\nrequire_fixture_annotations = "nope"\n',
            "require_fixture_annotations",
        ),
        ("[[tool.pinout.boundaries]]\ndefault_visibility = 'public'\n", "path"),
        ('[[tool.pinout.boundaries]]\npath = ""\n', "path"),
        ('[[tool.pinout.boundaries]]\npath = "   "\n', "path"),
        ('[[tool.pinout.boundaries]]\npath = "/"\n', "path"),
        ("[tool.pinout]\nboundaries = 'oops'\n", "boundaries"),
        ("[tool.pytest.ini_options]\ntestpaths = 123\n", "testpaths"),
        ('[tool.pinout]\nstrict_shadowing = "false"\n', "strict_shadowing"),
        ('[tool.pinout]\nenforce_liskov_overrides = "false"\n', "enforce_liskov_overrides"),
        ('[tool.pinout]\nfail_on_unused = "false"\n', "fail_on_unused"),
        ('[tool.pytest.ini_options]\npinout_use_beartype = "false"\n', "pinout_use_beartype"),
        ("[tool.pinout]\nstrict_shadowing = 1\n", "strict_shadowing"),
    ],
)
def test_load_config_validation_errors(tmp_path: Path, toml_text: str, match: str) -> None:
    (tmp_path / "pyproject.toml").write_text(toml_text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_config(tmp_path)


def test_load_config_handles_non_table_sections(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("tool = 'invalid'\n", encoding="utf-8")
    assert load_config(tmp_path) == PinoutConfig()

    (tmp_path / "pyproject.toml").write_text(
        "[tool]\npinout = 'invalid'\n[tool.pytest]\nini_options = 'invalid'\n",
        encoding="utf-8",
    )
    assert load_config(tmp_path) == PinoutConfig()


def test_match_boundary_first_match_wins(tmp_path: Path) -> None:
    exact = BoundaryPolicy(path="./tests/api/conftest.py", default_visibility="public")
    dir_prefix = BoundaryPolicy(path="tests/api/", default_visibility="subtree")
    glob_pat = BoundaryPolicy(path="tests/**/test_*.py", default_visibility="local")
    fallback = BoundaryPolicy(path="tests", default_visibility="deprecated")

    cfg = PinoutConfig(boundaries=(exact, dir_prefix, glob_pat, fallback))

    assert match_boundary(tmp_path / "tests/api/conftest.py", tmp_path, cfg) == exact
    assert match_boundary(tmp_path / "tests/api/test_users.py", tmp_path, cfg) == dir_prefix
    assert match_boundary(tmp_path / "tests/unit/test_math.py", tmp_path, cfg) == glob_pat
    assert match_boundary(tmp_path / "tests/test_top.py", tmp_path, cfg) == glob_pat
    assert match_boundary(tmp_path / "tests/unit/helpers.py", tmp_path, cfg) == fallback
    assert match_boundary(tmp_path / "src/app.py", tmp_path, cfg) is None
    assert match_boundary(Path("tests/api/conftest.py"), tmp_path, cfg) == exact
    assert match_boundary(tmp_path.parent / "outside.py", tmp_path, cfg) is None

    catch_all = BoundaryPolicy(path=".", default_visibility="public")
    assert (
        match_boundary(tmp_path / "src/app.py", tmp_path, PinoutConfig(boundaries=(catch_all,)))
        == catch_all
    )
    dot_slash = BoundaryPolicy(path="./", default_visibility="public")
    assert (
        match_boundary(tmp_path / "src/app.py", tmp_path, PinoutConfig(boundaries=(dot_slash,)))
        == dot_slash
    )
    root_only = BoundaryPolicy(path="/", default_visibility="public")
    assert (
        match_boundary(tmp_path / "src/app.py", tmp_path, PinoutConfig(boundaries=(root_only,)))
        is None
    )
    empty_path = BoundaryPolicy(path="", default_visibility="public")
    assert (
        match_boundary(tmp_path / "src/app.py", tmp_path, PinoutConfig(boundaries=(empty_path,)))
        is None
    )
