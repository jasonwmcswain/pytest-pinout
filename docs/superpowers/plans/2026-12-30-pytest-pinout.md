# pytest-pinout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, validate, document, and publish `pytest-pinout` v1.0.1 — a static and runtime fixture contract verifier and DAG auditor for pytest 8/9+ (Python 3.10+).

**Architecture:** A dual-engine verifier backed by a single fixture-graph model (`model.py`, `config.py`, `manifests.py`, `indexer.py`, `resolver.py`). The static engine (`type_bridge.py`, `auditor.py`, `cli.py`) synthesizes collision-free `.pyi` mirror stubs and delegates full type checking to `pyright` or `mypy` (with a `fast-ast` fallback) while auditing DAG rules `PIN002`–`PIN007`; the runtime engine (`runtime.py`, `plugin.py`, `reporters.py`) validates live provider/consumer values in pytest hooks with O(1) container sampling, optional `beartype`, and `TYPE_CHECKING`-safe deferral.

**Tech Stack:** Python 3.10+, pytest 8/9+, Hatchling, `uv`, `ruff` (with Bandit `S` rules), `ty`, `mypy`, `pyright`, `beartype` (optional), `coverage.py`, `pytest-xdist`.

**Spec:** `docs/superpowers/specs/2026-12-30-pytest-pinout-design.md`

## Global Constraints

- Version: `1.0.1`, `Development Status :: 5 - Production/Stable`, Apache-2.0 license, Python `>=3.10`, `pytest>=8.0`.
- Minimal runtime deps only: `pytest>=8.0` and `tomli>=2.0; python_version < '3.11'`. Optional extra `beartype = ["beartype>=0.18"]`.
- Dev extras: `pytest-cov>=5.0`, `coverage[toml]>=7.6`, `pytest-xdist>=3.5`, `ruff>=0.8`, `ty>=0.0.1a1`, `mypy>=1.10`, `pyright>=1.1.380`, `beartype>=0.18`, `build>=1.2`, `twine>=5.0`.
- Quality gates: `uv run ruff check src tests`, `uv run ruff format --check src tests`, `uv run ty check src`, `uv run coverage run --source=src/pytest_pinout -m pytest -v`, `uv run coverage report --show-missing --fail-under=90`.
- Ruff config: `target-version = "py310"`, `line-length = 100`, `select = ["E", "F", "I", "UP", "B", "SIM", "W", "S"]`, per-file-ignores `"tests/**" = ["S101", "S603", "S607"]`.
- No `eval()` anywhere in `src/pytest_pinout/` (Bandit `S307`-clean).
- Follow strict TDD: failing test first, watch it fail, minimal implementation, verify passing, commit.

## Review Focus

1. **Async generator fixtures in `.pyi` stubs (Task 5):** Emitting `async def fix() -> AsyncGenerator[T, None]: ...` causes type checkers to see `Coroutine[Any, Any, AsyncGenerator[T, None]]`; emit `def` (no `async`) when `is_generator=True` or outer annotation is `AsyncGenerator`/`AsyncIterator`, and `async def` only for async non-generator fixtures.
2. **Nominal class identity across `conftest.py` and tests (Task 5):** Package-importable modules (every parent up to `root` has `__init__.py`) must re-import classes/Protocols/TypedDicts from their dotted module path rather than re-declaring duplicate nominal classes; rewrite bare `from conftest import X` in descendant stubs to the nearest ancestor `_pinout_cf_N` stub.
3. **Pytest 8.0–8.3 vs 8.4+/9.x fixture wrappers (Tasks 2 & 7):** Support both `_pytest.fixtures.FixtureFunctionDefinition` (`_fixture_function_marker` + `_get_wrapped_function()`/`_fixture_function`) and legacy `_pytestfixturefunction`, and call `inspect.unwrap()` to peel `functools.wraps` / `pytest-asyncio` decorators.
4. **Scope polymorphism & real-world non-fixture params (Tasks 3, 4, 6):** `request` in session/module fixtures and dynamic callable scopes must never trigger `PIN005`; super-style self-shadowing (`child.db(db)`) must resolve to parent and never trigger `PIN005` or `PIN006`; `unittest.TestCase` methods, `@mock.patch` / `@patch.object` (without `new=`, ignoring `patch.dict`), `@hypothesis.given`, and syntax-error/non-UTF-8 files must be handled cleanly.
5. **Runtime per-parameter `TYPE_CHECKING` deferral & type-checker bridge quirks (Tasks 5 & 7):** Resolve individual annotations via `types.FunctionType` + `get_type_hints` when whole-function `get_type_hints` hits `NameError`; emit real stub bodies (`raise NotImplementedError` / `pass`) in `_pinout_contracts.py`; parse `mypy --output=json` as 1-indexed NDJSON and `pyright --outputjson` with `range.start.line + 1`; check `PIN003` with `_Expect(Generic[_T])` + `_expect_of(_unwrap(ancestor())).accept(_unwrap(override()))`.

---

### Task 1: Project Scaffolding, Packaging, Data Model, & Config

**Files:**
- Create: `pyproject.toml`
- Create: `src/pytest_pinout/__init__.py`
- Create: `src/pytest_pinout/py.typed`
- Create: `src/pytest_pinout/model.py`
- Create: `src/pytest_pinout/config.py`
- Test: `tests/test_model_config.py`

**Interfaces:**
- Consumes: none (foundation layer).
- Produces:
  - `pytest_pinout.__version__: str` (`"1.0.1"`), `override(fn)`, `visibility(level)`, `deprecated(fn)`
  - `model.py`: `Visibility`, `ScopeName`, `SCOPE_RANK`, `ParamSpec`, `ParametrizeBinding` (`.is_indirect(param: str) -> bool`), `FixturePin`, `ConsumerSocket`, `BindingEdge`, `ContractViolation`, `ModuleIndex`, `ProjectGraph`, `BoundaryPolicy`, `PinoutConfig`
  - `config.py`: `load_config(root: Path, pyproject_path: Path | None = None) -> PinoutConfig`, `match_boundary(file_path: Path, root: Path, config: PinoutConfig) -> BoundaryPolicy | None`

- [ ] **Step 1: Create `pyproject.toml`, `src/pytest_pinout/py.typed`, and minimal package skeleton**
  Configure `hatchling`, `name = "pytest-pinout"`, `version = "1.0.1"`, `license = { text = "Apache-2.0" }`, `requires-python = ">=3.10"`, classifiers including `Development Status :: 5 - Production/Stable`, `Framework :: Pytest`, `Typing :: Typed`, `[project.urls]` for `https://github.com/jasonwmcswain/pytest-pinout`, entry points `pytest11: pinout = "pytest_pinout.plugin"` and `scripts: pinout = "pytest_pinout.cli:main"`, runtime deps (`pytest>=8.0`, `tomli>=2.0; python_version < '3.11'`), optional `beartype`, dev extras, `[tool.ruff]`, `[tool.pytest.ini_options]`, and `[tool.coverage.run]` (`source = ["src/pytest_pinout"]`, `branch = false`). Run `uv sync --all-extras` (verify whether `pyright` and `ty` install cleanly; if `pyright` fails to install, stop and report immediately).

- [ ] **Step 2: Write failing tests in `tests/test_model_config.py`**
  Test:
  - `__version__ == "1.0.1"` and `@override`, `@visibility("public")`, `@deprecated` set `_pinout_override` / `_pinout_visibility` without wrapping the callable identity.
  - `SCOPE_RANK` ordering (`function < class < module < package < session`).
  - `ParametrizeBinding.is_indirect()` for `indirect=False`, `indirect=True`, and `indirect=("a",)`.
  - `FixturePin`, `ConsumerSocket`, `BindingEdge`, `ContractViolation`, `ModuleIndex`, `ProjectGraph` immutability / defaults.
  - `load_config()` returns defaults when `pyproject.toml` is missing.
  - `load_config()` parses `[tool.pinout]`, `[[tool.pinout.boundaries]]`, and `[tool.pytest.ini_options]` (`testpaths`, `python_files`, `pinout_runtime_mode`, `pinout_runtime_sample_size`, `pinout_use_beartype`).
  - `match_boundary()` applies first-match-wins across exact file path, directory prefix, and glob patterns, returning `None` when unmatched.

- [ ] **Step 3: Run tests to verify failure**
  Run: `uv run pytest tests/test_model_config.py -v`
  Expected: FAIL (missing modules/symbols).

- [ ] **Step 4: Implement `__init__.py`, `model.py`, and `config.py`**
  - In `model.py`: use `@dataclass(frozen=True, slots=True)` for value objects (`ParamSpec`, `ParametrizeBinding`, `FixturePin`, `ConsumerSocket`, `BindingEdge`, `ContractViolation`, `BoundaryPolicy`) and `@dataclass` for `ModuleIndex`, `ProjectGraph`, `PinoutConfig`. Include `visibility_explicit: bool = False`, `param_specs: tuple[ParamSpec, ...] = ()`, `class_name: str | None = None`, `is_builtin: bool = False`, `plugin_name: str | None = None`, `dynamic_scope: bool = False`, `has_params: bool = False`, `ignore_codes: frozenset[str] = frozenset()` on `FixturePin`; `qualname`, `kind: Literal["test", "fixture"]`, `params`, `class_name`, `parametrize`, `usefixtures`, `dynamic_fixtures`, `ignore_codes` on `ConsumerSocket`; `class_bases: dict[str, tuple[str, ...]]`, `local_classes: list[str]`, `imports_source: list[str]` on `ModuleIndex`; `shadow_pairs: list[tuple[FixturePin, FixturePin]]` and `plugin_fixtures: dict[str, FixturePin]` on `ProjectGraph`.
  - In `config.py`: use `tomllib` with `tomli` fallback on Python < 3.11. Normalize paths relative to `root` cleanly in `match_boundary()`. Validate `runtime_mode`, `type_checker`, and policy severity literals cleanly.

- [ ] **Step 5: Run verification and commit**
  Run: `uv run pytest tests/test_model_config.py -v && uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src`
  Expected: All passing, zero lint/format/type errors.
  Commit: `git add pyproject.toml uv.lock src/pytest_pinout/__init__.py src/pytest_pinout/py.typed src/pytest_pinout/model.py src/pytest_pinout/config.py tests/test_model_config.py && git commit -m "feat: scaffold package, data model, and config loader"`

---

### Task 2: Built-in & Third-Party Plugin Manifests

**Files:**
- Create: `src/pytest_pinout/manifests.py`
- Test: `tests/test_manifests.py`

**Interfaces:**
- Consumes: `pytest_pinout.model.FixturePin`, `pytest_pinout.model.ScopeName`
- Produces:
  - `BUILTIN_FIXTURES: dict[str, FixturePin]`
  - `KNOWN_PLUGIN_FIXTURES: dict[str, FixturePin]`
  - `MANIFEST_IMPORTS: dict[str, tuple[str, ...]]`
  - `extract_fixture_pin_from_obj(name: str, obj: Any, plugin_name: str) -> FixturePin | None`
  - `introspect_installed_plugins() -> dict[str, FixturePin]`
  - `write_plugin_manifests(output_path: Path, fixtures: dict[str, FixturePin] | None = None) -> Path`
  - `load_plugin_manifests(cache_path: Path) -> dict[str, FixturePin]`
  - `get_all_manifest_fixtures(root: Path) -> dict[str, FixturePin]`

- [ ] **Step 1: Write failing tests in `tests/test_manifests.py`**
  Test:
  - `BUILTIN_FIXTURES` contains all pytest 8/9 built-ins (`request`, `tmp_path`, `tmp_path_factory`, `tmpdir`, `tmpdir_factory`, `monkeypatch`, `caplog`, `capsys`, `capsysbinary`, `capfd`, `capfdbinary`, `capteesys`, `pytestconfig`, `cache`, `record_property`, `record_xml_attribute`, `record_testsuite_property`, `recwarn`, `doctest_namespace`, `pytester`, `testdir`, `subtests`) with `is_builtin=True`, `visibility="public"`, and accurate scopes/annotations.
  - `KNOWN_PLUGIN_FIXTURES` includes fixtures from `pytest-mock`, `pytest-django`, `pytest-playwright`, `pytest-asyncio`/`anyio`, `pytest-httpx`, `pytest-xdist`, `pytest-benchmark`, `time-machine`/`freezegun`, and `pytest-responses`.
  - `extract_fixture_pin_from_obj()` extracts real `@pytest.fixture(scope="module", name="alias")` objects in pytest 9.x (`FixtureFunctionDefinition` + `_fixture_function_marker` + `_get_wrapped_function()`) AND synthetic legacy pytest 8.0–8.3 objects (`_pytestfixturefunction` attribute), unwrapping `functools.wraps` decorators and generator/async return annotations.
  - `introspect_installed_plugins()` discovers entry points cleanly and survives broken plugins that raise on load.
  - `write_plugin_manifests()` + `load_plugin_manifests()` round-trip JSON cleanly, and missing/corrupt cache returns `{}`.
  - `get_all_manifest_fixtures(root)` merges with precedence `KNOWN_PLUGIN_FIXTURES < cached plugin_manifests.json < BUILTIN_FIXTURES`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/test_manifests.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/pytest_pinout/manifests.py`**
  Follow the interface above verbatim. Use `importlib.metadata.entry_points(group="pytest11")` and detect both pytest 8.4+/9.x `FixtureFunctionDefinition` (`_fixture_function_marker`, `_get_wrapped_function()` / `_fixture_function`) and legacy `_pytestfixturefunction`. Format annotations safely via `inspect.signature` / `__annotations__` strings without crashing on forward refs.

- [ ] **Step 4: Run verification and commit**
  Run: `uv run pytest tests/test_manifests.py -v && uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src`
  Expected: PASS, clean.
  Commit: `git add src/pytest_pinout/manifests.py tests/test_manifests.py && git commit -m "feat: add built-in and plugin fixture manifests with pytest11 introspection"`

---

### Task 3: AST Indexer (`src/pytest_pinout/indexer.py`)

**Files:**
- Create: `src/pytest_pinout/indexer.py`
- Test: `tests/test_indexer.py`

**Interfaces:**
- Consumes: `model.py` (`FixturePin`, `ConsumerSocket`, `ParamSpec`, `ParametrizeBinding`, `ModuleIndex`, `PinoutConfig`, `Visibility`, `ScopeName`), `config.py` (`match_boundary`)
- Produces:
  - `parse_pinout_directives(comments: list[str]) -> tuple[bool, Visibility | None, frozenset[str]]`
  - `index_file(path: Path, root: Path, config: PinoutConfig) -> ModuleIndex | None`
  - `discover_files(root: Path, config: PinoutConfig, paths: Sequence[Path] | None = None) -> list[Path]`
  - `index_project(root: Path, config: PinoutConfig, paths: Sequence[Path] | None = None) -> dict[Path, ModuleIndex]`

- [ ] **Step 1: Write failing tests in `tests/test_indexer.py`**
  Test:
  - `parse_pinout_directives()` parses `# pinout: override`, `# pinout: visibility=public|subtree|local|deprecated`, `# pinout: deprecated`, `# pinout: ignore=PIN001,PIN007`, combined directives, and ignores unrelated comments.
  - Fixture detection: `@pytest.fixture`, `@pytest.fixture()`, `@fixture`, `@pytest_asyncio.fixture`, `@pytest.yield_fixture`, `import pytest as pt` -> `@pt.fixture`, `@pytest.fixture(name="alias", scope="module", autouse=True, params=[1, 2])`, callable dynamic scope (`scope=get_scope` sets `dynamic_scope=True`), `@pinout.override`, `@pinout.visibility("public")`, `@pinout.deprecated`.
  - Generator detection: direct `yield` / `yield from` sets `is_generator=True`; nested `def inner(): yield 1` inside a non-generator fixture keeps `is_generator=False`.
  - Consumer extraction: `test_*`, `async def test_*`, methods in `class Test*` (excluding `unittest.TestCase` subclasses and classes with `__init__`), AND fixtures emitting `ConsumerSocket(kind="fixture")`.
  - Non-fixture param stripping: `self`/`cls` (unless `@staticmethod`), `*args`, `**kwargs`, `@mock.patch`/`@patch`/`@patch.object` (skipped when `new=` kwarg present; `patch.dict` ignored), `@hypothesis.given(...)` args.
  - `@pytest.mark.parametrize` on function, class, and `pytestmark` (string comma-separated and list/tuple argnames; `indirect=True` and `indirect=["p"]`), `@pytest.mark.usefixtures(...)`, `request.getfixturevalue("literal")`, and `pytest_plugins` (string or list/tuple).
  - Boundary `default_visibility` applied when fixture has no explicit directive (`visibility_explicit=False`), while explicit directive/decorator sets `visibility_explicit=True`.
  - `SyntaxError` / non-UTF-8 files return `None` cleanly without raising.
  - `imports_source`, `class_bases`, `local_classes` extracted accurately; `index_project()` discovers `conftest.py`, `test_*.py`, `*_test.py`, respects `testpaths`, ignores `.pinout_cache`/`.venv`/`.git`/`.worktrees`, and indexes local `pytest_plugins` modules.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/test_indexer.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/pytest_pinout/indexer.py`**
  Use `ast` + `tokenize.generate_tokens` over decorator-to-colon line ranges for directive comments. Handle `ast.unparse` cleanly for annotations and handle `pytest_plugins` module-to-file resolution relative to `root` (and `src/` if present) while preventing duplicate indexing.

- [ ] **Step 4: Run verification and commit**
  Run: `uv run pytest tests/test_indexer.py -v && uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src`
  Expected: PASS, clean.
  Commit: `git add src/pytest_pinout/indexer.py tests/test_indexer.py && git commit -m "feat: add AST and comment-directive fixture indexer"`

---

### Task 4: Exact Pytest Fixture Resolver (`src/pytest_pinout/resolver.py`)

**Files:**
- Create: `src/pytest_pinout/resolver.py`
- Test: `tests/test_resolver.py`

**Interfaces:**
- Consumes: `model.py` (`ModuleIndex`, `FixturePin`, `ConsumerSocket`, `BindingEdge`, `ProjectGraph`, `PinoutConfig`)
- Produces:
  - `load_dynamic_edges(root: Path) -> dict[str, set[str]]`
  - `resolve_graph(modules: dict[Path, ModuleIndex], manifests: dict[str, FixturePin], root: Path, config: PinoutConfig, extra_dynamic_edges: dict[str, set[str]] | None = None) -> ProjectGraph`

- [ ] **Step 1: Write failing tests in `tests/test_resolver.py`**
  Test all 6 precedence levels:
  1. Direct `@pytest.mark.parametrize("x", ...)` shadows a fixture named `x` (`resolution="direct_parametrize"`).
  2. Indirect `@pytest.mark.parametrize("x", ..., indirect=True)` and `indirect=["x"]` still resolve to fixture `x` (`resolution="indirect_parametrize"`).
  3. Class-scoped fixture beats module-scoped fixture, which beats `conftest.py`.
  4. Nested `conftest.py` beats ancestor `conftest.py`, recording full `shadow_chain` nearest-first.
  5. `pytest_plugins` fixtures beat manifests and are beaten by local `conftest.py`/module/class.
  6. Built-in and third-party manifests resolve last.
  Also test:
  - Super-style self-shadowing (`child.db_session(db_session)` resolves to `parent.db_session` across conftest layers and module->conftest and class->module!).
  - `usefixtures` and literal `request.getfixturevalue("...")` plus persisted `.pinout_cache/dynamic_edges.json` (`extra_dynamic_edges`) produce `BindingEdge` entries.
  - `shadow_pairs` records `(override, immediate_ancestor)` for every user override (including overriding a plugin/builtin fixture).

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/test_resolver.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/pytest_pinout/resolver.py`**
  Implement exact 6-step lookup, self-skip for super-shadowing (`skip_pin`), `shadow_chain` builder, `pytest_plugins` dotted-module resolution to indexed `ModuleIndex`, `usefixtures` / `dynamic_getfixturevalue` edges, and `shadow_pairs`.

- [ ] **Step 4: Run verification and commit**
  Run: `uv run pytest tests/test_resolver.py -v && uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src`
  Expected: PASS, clean.
  Commit: `git add src/pytest_pinout/resolver.py tests/test_resolver.py && git commit -m "feat: add exact 6-level pytest fixture resolver and shadow-chain builder"`

---

### Task 5: Static Type-Contract Bridge (`src/pytest_pinout/type_bridge.py`)

**Files:**
- Create: `src/pytest_pinout/type_bridge.py`
- Test: `tests/test_type_bridge.py`

**Interfaces:**
- Consumes: `model.py` (`ProjectGraph`, `FixturePin`, `ConsumerSocket`, `ContractViolation`, `PinoutConfig`), `manifests.py` (`MANIFEST_IMPORTS`)
- Produces:
  - `unwrap_annotation_str(ann: str | None) -> str | None`
  - `synthesize_bridge(graph: ProjectGraph, cache_dir: Path) -> tuple[Path, Path, dict[int, dict[str, Any]]]`
  - `run_pyright(contracts_path: Path, cache_dir: Path, root: Path) -> list[tuple[int, str]]`
  - `run_mypy(contracts_path: Path, cache_dir: Path, root: Path) -> list[tuple[int, str]]`
  - `fast_ast_type_check(graph: ProjectGraph, config: PinoutConfig) -> list[ContractViolation]`
  - `check_type_contracts(graph: ProjectGraph, config: PinoutConfig, backend: str | None = None) -> tuple[list[ContractViolation], str, float]`

- [ ] **Step 1: Write failing tests in `tests/test_type_bridge.py`**
  Test:
  - `unwrap_annotation_str()` unwraps `Generator[Session, None, None]`, `Iterator[Session]`, `AsyncGenerator[Client, None]`, `AsyncIterator[Client]`, `Coroutine[Any, Any, Client]`, `Annotated[Iterator[Session], "meta"]`, nested `Iterator[Iterator[int]]` (strips only ONE layer), and leaves `Session` / `None` untouched.
  - `synthesize_bridge()`:
    - Duplicate `conftest.py` files without `__init__.py` emit unique stub module names (`_pinout_m_0_conftest.pyi`, `_pinout_m_1_conftest.pyi`, etc.).
    - Async generator fixture (`is_generator=True` or outer `AsyncGenerator`/`AsyncIterator`) is emitted as `def` (NO `async`), whereas async non-generator fixture is emitted as `async def`.
    - Package-importable modules (every parent up to `root` has `__init__.py`) re-import their classes (`from pkg.conftest import AuthenticatedUser`) instead of re-declaring duplicate nominal classes; non-package modules emit stub class definitions and descendant stubs rewrite bare `from conftest import X` to the nearest ancestor stub.
    - `_pinout_contracts.py` uses `raise NotImplementedError` / `pass` stub bodies (no bare `...` empty bodies), emits `_unwrap`, `_Expect(Generic[_T])`, `_expect_of`, `_check_<id>()`, and `_liskov_<id>()`, and writes valid `sourcemap.json`.
    - `_pinout_builtins.pyi` handles built-in & third-party manifest fixtures, falling back to `Any` for unimportable third-party plugin types.
  - `check_type_contracts()` catches `PIN001` (including `Generator`/`AsyncGenerator`/`Coroutine`, `Protocol`, `TypedDict`, `NewType`, `TYPE_CHECKING` imports, and built-in `tmp_path: str` mismatch) AND `PIN003` (Liskov override violation vs valid subclass override) on:
    - `backend="fast-ast"`
    - `backend="mypy"` (NDJSON 1-indexed parsing, mapping back to exact consumer/provider file:line and ancestor consumer count!)
    - `backend="pyright"` (JSON 0-indexed `line + 1` mapping back accurately; test both real `pyright` if executable in environment and mocked JSON output to guarantee parser coverage).
  - `fast_ast_type_check()` handles `int -> float`, `T -> T | None`, `list[X] -> Sequence[X]`, `dict[K, V] -> Mapping[K, V]`, `Any`, class inheritance via `class_bases`, and ignores `ignore_codes` containing `"PIN001"` / `"PIN003"`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/test_type_bridge.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/pytest_pinout/type_bridge.py`**
  Implement all 6 public functions cleanly. Avoid shell injection (`subprocess.run` with list args, `check=False`, `capture_output=True`, `text=True`, Bandit-clean with narrow `# noqa: S603` where justified). Handle missing `pyright` / `mypy` cleanly in `auto` selection (`pyright` -> `mypy` -> `fast-ast`). Always ensure `cache_dir` and `cache_dir / "stubs"` are freshly rebuilt on synthesis so stale stubs never linger.

- [ ] **Step 4: Run verification and commit**
  Run: `uv run pytest tests/test_type_bridge.py -v && uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src`
  Expected: PASS, clean.
  Commit: `git add src/pytest_pinout/type_bridge.py tests/test_type_bridge.py && git commit -m "feat: add type-contract bridge synthesizer, pyright/mypy runners, and fast-ast matcher"`

---

### Task 6: DAG, Shadowing, Visibility, Scope, Cycle, & Hygiene Auditor (`src/pytest_pinout/auditor.py`)

**Files:**
- Create: `src/pytest_pinout/auditor.py`
- Test: `tests/test_auditor.py`

**Interfaces:**
- Consumes: `model.py`, `config.py` (`load_config`, `match_boundary`), `manifests.py` (`get_all_manifest_fixtures`), `indexer.py` (`index_project`), `resolver.py` (`load_dynamic_edges`, `resolve_graph`), `type_bridge.py` (`check_type_contracts`)
- Produces:
  - `AuditResult` dataclass (`violations`, `indexed_conftests`, `indexed_fixtures`, `indexed_tests`, `backend_used`, `typecheck_seconds`, `total_seconds`)
  - `check_visibility(consumer_file: Path, pin: FixturePin, lineno: int = 0) -> ContractViolation | None`
  - `check_scope_inversion(consumer: FixturePin, provider: FixturePin) -> ContractViolation | None`
  - `check_shadowing(graph: ProjectGraph, config: PinoutConfig) -> list[ContractViolation]`
  - `check_cycles(graph: ProjectGraph) -> list[ContractViolation]`
  - `check_untyped_and_orphaned(graph: ProjectGraph, config: PinoutConfig) -> list[ContractViolation]`
  - `audit_project(root: Path, config: PinoutConfig | None = None, paths: Sequence[Path] | None = None, fast: bool = False, type_checker: str | None = None) -> tuple[AuditResult, ProjectGraph]`

- [ ] **Step 1: Write failing tests in `tests/test_auditor.py`**
  Test:
  - `check_visibility()`: leading `_` auto-local (fails cross-file, passes same-file); leading `_` with `visibility_explicit=True` and `visibility="subtree"` allows within subtree; `subtree` outside `owner_dir` fails `PIN004` error; `public` allowed anywhere; `deprecated` emits `PIN004` warning.
  - `check_scope_inversion()`: `session -> function` flags `PIN005`; `function -> session` ok; `session -> request` ok; `dynamic_scope=True` skipped; super-shadowing (`consumer.name == provider.name`) ok.
  - `check_shadowing()`: `strict_shadowing=True` flags unopted override as `PIN002`; `explicit_override=True` passes; `strict_shadowing=False` passes.
  - `check_cycles()`: direct `a -> b -> a` flags `PIN006`; self-cycle with no parent flags `PIN006`; indirect cross-layer cycle `root.a -> sub.b -> root.a` flags `PIN006`; super-style self-shadowing `sub.db -> root.db` passes cleanly!
  - `check_untyped_and_orphaned()`: missing fixture return annotation respects `require_fixture_annotations` (`off`/`warn`/`error`) AND per-directory `BoundaryPolicy` override; `require_test_param_annotations` flags untyped test params when enabled; `fail_on_unused=True` flags unused fixtures while excluding `autouse=True`, `usefixtures`, `dynamic_getfixturevalue`, and shadowed parents.
  - Respects `ignore_codes` on fixtures and consumers (`PIN002`, `PIN004`, `PIN005`, `PIN006`, `PIN007`).
  - `audit_project()` end-to-end returns populated `AuditResult` and `ProjectGraph` with deterministic violation ordering.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/test_auditor.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/pytest_pinout/auditor.py`**
  Implement all public functions cleanly, keying DAG nodes by `(pin.file, pin.class_name, pin.name, pin.lineno)` so cross-layer shadowed fixtures never collide in cycle detection.

- [ ] **Step 4: Run verification and commit**
  Run: `uv run pytest tests/test_auditor.py -v && uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src`
  Expected: PASS, clean.
  Commit: `git add src/pytest_pinout/auditor.py tests/test_auditor.py && git commit -m "feat: add DAG, shadowing, visibility, scope, cycle, and hygiene auditor"`

---

### Task 7: Runtime Contract Validator (`src/pytest_pinout/runtime.py`)

**Files:**
- Create: `src/pytest_pinout/runtime.py`
- Test: `tests/test_runtime.py`

**Interfaces:**
- Consumes: `model.py` (`ContractViolation`)
- Produces:
  - `PinoutContractError(AssertionError)`
  - `unwrap_fixture_return_type(annotation: Any) -> Any`
  - `safe_get_type_hints(func: Any) -> dict[str, Any]`
  - `safe_get_type_hints_with_deferred(func: Any) -> tuple[dict[str, Any], int]`
  - `check_value_against_type(value: Any, expected_type: Any, sample_size: int = 5, use_beartype: bool = False) -> str | None`
  - `RuntimeValidator` (`.mode`, `.enabled`, `.sample_size`, `.use_beartype`, `.violations`, `.checked_providers`, `.checked_consumers`, `.deferred_to_static`, `.dynamic_edges`, `.check_provider_value(...)`, `.check_consumer_value(...)`, `.record_dynamic_edge(nodeid, fixture_name)`, `.to_dict()`, `.merge_worker_data(data)`, `.persist_dynamic_edges(root)`)

- [ ] **Step 1: Write failing tests in `tests/test_runtime.py`**
  Test:
  - `unwrap_fixture_return_type()` unwraps `Generator`, `Iterator`, `AsyncGenerator`, `AsyncIterator`, `Coroutine`, `Annotated`, and preserves normal types.
  - `safe_get_type_hints_with_deferred()` peels `functools.wraps`, handles valid hints, and when ONE parameter references an undefined `TYPE_CHECKING`-only name, validates sibling concrete parameters while incrementing `deferred == 1` (never crashing and never using `eval()`).
  - `check_value_against_type()` covers `Any`, `object`, `None`, `int | str`, `Optional[int]`, `Annotated`, `Literal`, `TypeVar`, `NewType`, `Final`/`ClassVar`, `Callable`, `type[T]`, fixed & variadic `tuple`, `list`/`set`/`frozenset`/`Sequence`/`Mapping`/`dict`, `TypedDict` (total & non-total), `@runtime_checkable` & non-runtime-checkable `Protocol`, `bool` vs `int` edge case, `int -> float`, normal classes, AND `beartype` backend (`use_beartype=True`).
  - O(1) container sampling: on a 50,000-element `list[int]` with a bad string at index `25_000`, default `sample_size=5` passes (samples first 5 + last 1); with a bad string at index `0` or index `-1`, it fails immediately!
  - `RuntimeValidator`: `warn` records violation without raising; `strict` records AND raises `PinoutContractError`; `off` is disabled; `to_dict()` + `merge_worker_data()` round-trip accurately; `persist_dynamic_edges(root)` writes merged sorted JSON to `.pinout_cache/dynamic_edges.json`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/test_runtime.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/pytest_pinout/runtime.py`**
  Build individual single-annotation dummy functions via `types.FunctionType` + `typing.get_type_hints` for the per-parameter deferral fallback (zero `eval()`). Ensure sampling on sequences indexes `0..sample_size-1` and `-1` directly in O(1), and on sets/mappings uses `itertools.islice`.

- [ ] **Step 4: Run verification and commit**
  Run: `uv run pytest tests/test_runtime.py -v && uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src`
  Expected: PASS, clean.
  Commit: `git add src/pytest_pinout/runtime.py tests/test_runtime.py && git commit -m "feat: add runtime contract validator with O(1) sampling, beartype, and safe forward-ref deferral"`

---

### Task 8: Reporters & Pytest Plugin (`src/pytest_pinout/reporters.py`, `src/pytest_pinout/plugin.py`)

**Files:**
- Create: `src/pytest_pinout/reporters.py`
- Create: `src/pytest_pinout/plugin.py`
- Test: `tests/test_reporters.py`
- Test: `tests/test_plugin.py`

**Interfaces:**
- Consumes: `model.py`, `config.py`, `auditor.py` (`AuditResult`), `runtime.py` (`RuntimeValidator`, `PinoutContractError`, `safe_get_type_hints_with_deferred`, `unwrap_fixture_return_type`), `__init__.py` (`__version__`)
- Produces:
  - `reporters.py`: `RULE_METADATA`, `format_text(result, root)`, `format_json(result, root)`, `format_sarif(violations, root)`, `format_graph_text(graph, target, root)`, `format_graph_json(graph, target, root)`
  - `plugin.py`: pytest11 plugin hooks (`pytest_addoption`, `pytest_configure`, `pytest_unconfigure`, `pytest_fixture_setup`, `pytest_pyfunc_call`, `pytest_testnodedown`, `pytest_sessionfinish`, `pytest_terminal_summary`) and `RUNTIME_VALIDATOR_KEY`

- [ ] **Step 1: Write failing tests in `tests/test_reporters.py` and `tests/test_plugin.py`**
  - `test_reporters.py`:
    - `format_text()` includes index header, rule code + severity, Consumer/Override/Provider/Ancestor/Detail/Remediation labels, and summary line.
    - `format_json()` returns valid JSON with `schema_version`, `tool`, `version == "1.0.1"`, `summary`, and `violations`.
    - `format_sarif()` returns SARIF v2.1.0 (`$schema`, `version == "2.1.0"`, `runs[0].tool.driver.rules` covering `PIN001`–`PIN007`, `runs[0].results` with `locations` and `relatedLocations` when `provider_ref` is set).
    - `format_graph_text()` and `format_graph_json()` render targeted file/node and full-project graphs showing provider file/line and unwrapped types.
  - `test_plugin.py` (enable `pytester`):
    - `--pinout` (bare) enables strict mode and fails provider mismatch (fixture yielding `None` for `Iterator[int]`) and consumer mismatch (unannotated fixture returning `"bad"` into `test_fn(x: int)`).
    - `--pinout=warn` passes tests while printing summary and recording violations.
    - `--pinout=off` performs zero checks.
    - INI options `pinout_runtime_mode`, `pinout_runtime_sample_size`, `pinout_use_beartype` respected.
    - `request.getfixturevalue("dyn")` intercepts, persists `.pinout_cache/dynamic_edges.json`, and cleanly restores `FixtureRequest.getfixturevalue` on unconfigure.
    - `--pinout-json` and `--pinout-sarif` emit valid files.
    - `TYPE_CHECKING`-only annotation increments `deferred_to_static` without crashing.
    - Simulated `pytest_testnodedown` worker payload merges cleanly into controller validator.
    - Subprocess smoke test (`pytester.runpytest_subprocess("--pinout=strict")`) verifies real wheel/entry-point loading.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/test_reporters.py tests/test_plugin.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/pytest_pinout/reporters.py` and `src/pytest_pinout/plugin.py`**
  Use `pytest.StashKey[RuntimeValidator]`. Guard `pytest_testnodedown` cleanly (xdist-optional: no import of `xdist`). Support `pytest_fixture_setup` and `pytest_pyfunc_call` with `@pytest.hookimpl(wrapper=True)`. Handle `workeroutput` cleanly if running as an xdist worker (`hasattr(config, "workeroutput")`).

- [ ] **Step 4: Run verification and commit**
  Run: `uv run pytest tests/test_reporters.py tests/test_plugin.py -v && uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src`
  Expected: PASS, clean.
  Commit: `git add src/pytest_pinout/reporters.py src/pytest_pinout/plugin.py tests/test_reporters.py tests/test_plugin.py && git commit -m "feat: add text/JSON/SARIF reporters and pytest runtime plugin"`

---

### Task 9: Standalone CLI (`src/pytest_pinout/cli.py`) & Bespoke Scenario Suite (`tests/test_scenarios.py`)

**Files:**
- Create: `src/pytest_pinout/cli.py`
- Test: `tests/test_cli.py`
- Test: `tests/test_scenarios.py`

**Interfaces:**
- Consumes: `auditor.py` (`audit_project`), `config.py` (`load_config`), `manifests.py` (`introspect_installed_plugins`, `write_plugin_manifests`), `reporters.py` (`format_text`, `format_json`, `format_sarif`, `format_graph_text`, `format_graph_json`), `__init__.py` (`__version__`)
- Produces:
  - `build_parser() -> argparse.ArgumentParser`
  - `main(argv: Sequence[str] | None = None) -> int`

- [ ] **Step 1: Write failing tests in `tests/test_cli.py` and `tests/test_scenarios.py`**
  - `test_cli.py`:
    - `--version` prints `pytest-pinout 1.0.1` and exits 0.
    - `pinout check` exits 0 when clean, 1 on errors, 0 on warnings unless `--fail-on-warnings` (exits 1).
    - `pinout check --fast`, `--type-checker mypy|pyright|fast-ast`, `--format text|json|sarif`, `--output <file>`, `--root`, `--config`.
    - `pinout graph [TARGET]` in `text` and `json` formats.
    - `pinout init-manifests --root <dir>` writes `.pinout_cache/plugin_manifests.json`.
  - `test_scenarios.py`: comprehensive multi-file bespoke projects exercising EVERY rule and edge case end-to-end:
    - `PIN001` static (`mypy`, `pyright`, `fast-ast`) with duplicate `conftest.py` without `__init__.py`, `Protocol`, `TypedDict`, `NewType`, `TypeAlias`, `TYPE_CHECKING`, `Generator`/`AsyncGenerator`/`Coroutine`, `@pytest.fixture(name=...)`, `pytest_plugins`, direct vs indirect `@pytest.mark.parametrize`.
    - `PIN001` runtime (`strict`, `warn`, `beartype`, 50k list O(1) sampling, `TYPE_CHECKING` deferral, dynamic `request.getfixturevalue` feeding back into static orphan detection).
    - `PIN002` accidental shadow vs `# pinout: override` vs `@pinout.override`.
    - `PIN003` Liskov override mismatch vs valid subclass override (with ancestor fixture consumer count).
    - `PIN004` private `_` fixture, `visibility=local`, `visibility=subtree` cross-directory breach, `deprecated` warning, `visibility=public` allowed.
    - `PIN005` scope inversion vs `request` polymorphism vs dynamic scope vs super-shadowing.
    - `PIN006` direct cycle, indirect cross-layer shadowing cycle, and valid super-shadowing.
    - `PIN007` per-directory `require_fixture_annotations`, `require_test_param_annotations`, orphaned fixture vs `autouse`, `usefixtures`, shadowed parent, and dynamic edge.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run pytest tests/test_cli.py tests/test_scenarios.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/pytest_pinout/cli.py`**
  Implement `build_parser()` and `main(argv)` supporting `check`, `graph`, `init-manifests`, and `--version`. Handle `--config` override cleanly.

- [ ] **Step 4: Run full suite verification and commit**
  Run: `uv run pytest -v && uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src`
  Expected: PASS, clean.
  Commit: `git add src/pytest_pinout/cli.py tests/test_cli.py tests/test_scenarios.py && git commit -m "feat: add pinout CLI and comprehensive bespoke scenario suite"`

---

### Task 10: Real-World Validation, Coverage >=90%, Docs/Badges, CI/Publish Workflows, Release

**Files:**
- Create: `.github/workflows/ci.yml`
- Create: `.github/workflows/publish.yml`
- Create: `CHANGELOG.md`
- Modify: `README.md`
- Modify (only if real-world validation or coverage reveals bugs/gaps): targeted files in `src/pytest_pinout/` and `tests/`

- [ ] **Step 1: Real-world repository validation in `/tmp/pinout-realworld/`**
  Shallow-clone `jasonwmcswain/pytest-async-diag`, `pallets/itsdangerous`, and `pallets/click` into `/tmp/pinout-realworld/`. Run `pinout check --fast`, `pinout check --type-checker mypy`, `pinout check --type-checker pyright` (if available), `pinout check --fast --format sarif`, `pinout graph <sample-test>`, `pinout init-manifests`, and `pytest --pinout=warn` on at least one repo. Fix any crashes or clear false positives found, add regression tests, re-verify, and remove `/tmp/pinout-realworld/`.

- [ ] **Step 2: Full coverage & quality gate**
  Run:
  `uv run ruff check src tests && uv run ruff format --check src tests && uv run ty check src && uv run coverage run --source=src/pytest_pinout -m pytest -v && uv run coverage report --show-missing --fail-under=90`
  If coverage < 90%, add targeted tests and re-run until >= 90%. Record exact coverage % and total passed test count.

- [ ] **Step 3: Create `.github/workflows/ci.yml`, `.github/workflows/publish.yml`, `CHANGELOG.md`, and update `README.md`**
  - `ci.yml`: `lint-and-typecheck` (`uv sync --all-extras`, `ruff check`, `ruff format --check`, `ty check src`, `uv build`, `uvx twine check --strict dist/*`), `test` matrix (Python `3.10`–`3.13` + `(3.12, pytest 8.x)`), and `coverage` (`>=90%` floor).
  - `publish.yml`: OIDC Trusted Publishing (`on: release: types: [published]` + `workflow_dispatch`, `uv build`, `uvx twine check --strict dist/*`, `pypa/gh-action-pypi-publish@release/v1`).
  - `README.md`: full badges matching `pytest-async-diag` & `pytest-strata` with exact measured `<!-- METRICS-BADGES:START -->` Coverage / Pass Rate / Tests `<!-- METRICS-BADGES:END -->`, complete docs covering architecture, rules `PIN001`–`PIN007`, config, directives, CLI, SARIF, Safety & Verification Guarantees, and Real-World Validation Summary.
  - `CHANGELOG.md`: Keep a Changelog `## [1.0.1] - 2026-12-30`.

- [ ] **Step 4: Build check and commit**
  Run: `rm -rf dist && uv build && uvx twine check --strict dist/*`
  Commit: `git add .github/workflows/ci.yml .github/workflows/publish.yml CHANGELOG.md README.md && git commit -m "docs: add README with badges, changelog, and CI/PyPI workflows"`

- [ ] **Step 5: Note — final whole-branch review, merge, push, CI check, and `v1.0.1` release are executed by the controller after Task 10 review passes.**
