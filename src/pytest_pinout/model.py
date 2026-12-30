"""Core data model for the pytest-pinout fixture contract graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Visibility = Literal["public", "subtree", "local", "deprecated"]
ScopeName = Literal["function", "class", "module", "package", "session"]
PolicyLevel = Literal["off", "warn", "error"]
TypeChecker = Literal["auto", "pyright", "mypy", "fast-ast"]
RuntimeMode = Literal["off", "warn", "strict"]
ResolutionKind = Literal[
    "direct_parametrize",
    "indirect_parametrize",
    "class",
    "module",
    "conftest",
    "plugin",
    "builtin",
    "usefixtures",
    "dynamic_getfixturevalue",
    "unresolved",
]

SCOPE_RANK: dict[ScopeName, int] = {
    "function": 1,
    "class": 2,
    "module": 3,
    "package": 4,
    "session": 5,
}


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """Parameter signature extracted from a fixture or test callable."""

    name: str
    annotation: str | None = None
    default: str | None = None
    has_default: bool = False


@dataclass(frozen=True, slots=True)
class ParametrizeBinding:
    """Metadata describing a `@pytest.mark.parametrize` declaration."""

    argnames: tuple[str, ...]
    indirect: bool | tuple[str, ...] = False

    def is_indirect(self, param: str) -> bool:
        """Return True if ``param`` is supplied via indirect fixture parametrization."""
        if param not in self.argnames:
            return False
        if isinstance(self.indirect, bool):
            return self.indirect
        return param in self.indirect


@dataclass(frozen=True, slots=True)
class FixturePin:
    """Provider contract representing a single pytest fixture definition."""

    name: str
    func_name: str
    file: Path
    lineno: int
    scope: ScopeName
    return_annotation: str | None
    is_generator: bool
    is_async: bool
    autouse: bool = False
    visibility: Visibility = "subtree"
    visibility_explicit: bool = False
    explicit_override: bool = False
    params: tuple[str, ...] = ()
    param_specs: tuple[ParamSpec, ...] = ()
    owner_dir: Path = field(default_factory=Path)
    class_name: str | None = None
    is_builtin: bool = False
    plugin_name: str | None = None
    dynamic_scope: bool = False
    has_params: bool = False
    ignore_codes: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ConsumerSocket:
    """Consumer site (test function/method or fixture) requesting fixtures."""

    name: str
    qualname: str
    kind: Literal["test", "fixture"]
    file: Path
    lineno: int
    params: tuple[ParamSpec, ...] = ()
    class_name: str | None = None
    parametrize: tuple[ParametrizeBinding, ...] = ()
    usefixtures: tuple[str, ...] = ()
    dynamic_fixtures: tuple[str, ...] = ()
    ignore_codes: frozenset[str] = frozenset()
    is_async: bool = False


@dataclass(frozen=True, slots=True)
class BindingEdge:
    """Resolved (or unresolved) wiring edge between a consumer socket and a fixture pin."""

    consumer: ConsumerSocket
    param_name: str
    param_annotation: str | None
    provider: FixturePin | None
    resolution: ResolutionKind
    shadow_chain: tuple[FixturePin, ...] = ()


@dataclass(frozen=True, slots=True)
class ContractViolation:
    """Single static or runtime contract diagnostic."""

    code: str
    severity: Literal["error", "warning"]
    file: Path
    lineno: int
    message: str
    provider_ref: str | None = None
    remediation: str | None = None
    consumer_ref: str | None = None


@dataclass(frozen=True, slots=True)
class BoundaryPolicy:
    """Directory, file, or glob policy overriding default pinout rules."""

    path: str
    default_visibility: Visibility | None = None
    require_fixture_annotations: PolicyLevel | None = None


@dataclass
class ModuleIndex:
    """AST-indexed fixture, consumer, and import metadata for one Python file."""

    file: Path
    is_conftest: bool
    fixtures: list[FixturePin] = field(default_factory=list)
    consumers: list[ConsumerSocket] = field(default_factory=list)
    pytest_plugins: list[str] = field(default_factory=list)
    class_bases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    local_classes: list[str] = field(default_factory=list)
    imports_source: list[str] = field(default_factory=list)
    type_checking_source: list[str] = field(default_factory=list)
    module_source: str = ""


@dataclass
class ProjectGraph:
    """Resolved project-wide fixture dependency graph."""

    root: Path
    modules: dict[Path, ModuleIndex] = field(default_factory=dict)
    edges: list[BindingEdge] = field(default_factory=list)
    shadow_pairs: list[tuple[FixturePin, FixturePin]] = field(default_factory=list)
    plugin_fixtures: dict[str, FixturePin] = field(default_factory=dict)
    fixtures_by_key: dict[tuple[Path, str | None, str, int], FixturePin] = field(
        default_factory=dict
    )


@dataclass
class PinoutConfig:
    """Configuration loaded from `[tool.pinout]` and `[tool.pytest.ini_options]`."""

    type_checker: TypeChecker = "auto"
    strict_shadowing: bool = True
    enforce_liskov_overrides: bool = True
    require_fixture_annotations: PolicyLevel = "warn"
    require_test_param_annotations: PolicyLevel = "off"
    fail_on_unused: bool = False
    runtime_mode: RuntimeMode = "off"
    runtime_sample_size: int = 5
    use_beartype: bool = False
    testpaths: tuple[str, ...] = ()
    python_files: tuple[str, ...] = ("test_*.py", "*_test.py")
    boundaries: tuple[BoundaryPolicy, ...] = ()
