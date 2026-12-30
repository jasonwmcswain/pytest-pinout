# pytest-pinout Design Specification

**Date:** 2026-12-30
**Version:** 1.0.1
**Status:** Auto-approved per user instruction

## 1. Intent & Positioning

`pytest-pinout` is a static and runtime fixture contract verifier and DAG auditor for `pytest` 8/9+ (Python 3.10+).

In hardware engineering, a pinout defines the exact contract of every pin on a connector—its name, signal type, direction, and isolation rules—so incompatible signals cannot be wired into a socket. In `pytest`, fixtures are implicitly wired into tests and other fixtures by parameter name across nested `conftest.py` trees. `pytest-pinout` treats every fixture definition as a **pin** and every test or fixture parameter as a **socket**, verifying that every implicit connection is type-safe, scope-valid, properly encapsulated, acyclic, and intentionally overridden.

## 2. Goals, Non-Goals, & Anti-Goals

### Goals
- Catch implicit fixture contract mismatches (`PIN001`), accidental shadowing (`PIN002`), Liskov override violations (`PIN003`), visibility boundary breaches (`PIN004`), static scope inversions (`PIN005`), circular dependencies (`PIN006`), and untyped/orphaned fixtures (`PIN007`).
- Provide a **dual-engine architecture** backed by a single fixture-graph model:
  1. **Static Verification Engine (`pinout check`)**: Parses `conftest.py`, test modules, `pytest_plugins`, and plugin manifests without executing test code; synthesizes collision-free `.pyi` mirror stubs + `_pinout_contracts.py` for `pyright` or `mypy`, with a fast pure-AST structural fallback (`--fast` / `fast-ast`).
  2. **Runtime Verification Engine (`pytest --pinout`)**: Validates live objects at `pytest_fixture_setup` (provider boundary) and `pytest_pyfunc_call` (consumer boundary), with O(1) container sampling, optional `beartype` backend, per-parameter `TYPE_CHECKING` deferral, `request.getfixturevalue` interception, and `pytest-xdist` aggregation.
- Support zero-coupling comment directives (`# pinout: override`, `# pinout: visibility=public|subtree|local|deprecated`, `# pinout: deprecated`, `# pinout: ignore=PIN001,PIN007`) and optional lightweight decorators (`@pinout.override`, `@pinout.visibility(...)`, `@pinout.deprecated`).
- Output text, versioned JSON, and SARIF v2.1.0 diagnostics.
- Maintain `>=90%` line coverage on `src/pytest_pinout`, strict `ruff` (`E`, `F`, `I`, `UP`, `B`, `SIM`, `W`, `S`) and `ty check src` compliance, and Apache-2.0 licensing.

### Non-Goals
- Reimplementing Python's full gradual type system inside AST code (delegated to `pyright` or `mypy`).
- Modifying user test files automatically.
- Supporting pytest < 8.0 or Python < 3.10.

### Anti-Goals
- False positives on valid pytest idioms: `request` in session/module fixtures, dynamic callable scopes, super-style self-shadowing (`sub.db(db)` wrapping `root.db`), `unittest.TestCase` methods, `@mock.patch` / `@hypothesis.given` injected arguments, `direct` `@pytest.mark.parametrize`, `autouse=True`, `usefixtures`, and dynamic `request.getfixturevalue`.
- Crashing on `TYPE_CHECKING`-only forward references at runtime or on non-UTF-8 / syntax-error fixture data files during static scanning.
- O(N) runtime inspection overhead on large containers (e.g., 50,000-element lists).

## 3. Architecture & Module Layout

| Module | Responsibility |
|--------|---------------|
| `src/pytest_pinout/__init__.py` | Package version (`1.0.1`) and zero-overhead decorators (`override`, `visibility`, `deprecated`). |
| `src/pytest_pinout/model.py` | Frozen dataclasses (`FixturePin`, `ConsumerSocket`, `BindingEdge`, `ContractViolation`, `ModuleIndex`, `ProjectGraph`, `BoundaryPolicy`, `PinoutConfig`, `ParamSpec`, `ParametrizeBinding`) and `Visibility` / `ScopeName` / `SCOPE_RANK`. |
| `src/pytest_pinout/config.py` | `pyproject.toml` loader (`tomllib` / `tomli` fallback) for `[tool.pinout]`, `[[tool.pinout.boundaries]]`, and `[tool.pytest.ini_options]`; first-match-wins boundary matcher. |
| `src/pytest_pinout/manifests.py` | Typed manifests for pytest 8/9 built-ins and popular third-party plugins (`pytest-mock`, `pytest-django`, `pytest-playwright`, `pytest-asyncio`/`anyio`, `pytest-httpx`, `pytest-xdist`, `pytest-benchmark`, `time-machine`/`freezegun`, `pytest-responses`), plus `pytest11` introspection supporting pytest 8.0–8.3 and 8.4+/9.x internals. |
| `src/pytest_pinout/indexer.py` | AST + `tokenize` scanner for `conftest.py`, test files, `pytest_plugins`, `@pytest.fixture(name=...)`, `@pytest.mark.parametrize`, `@pytest.mark.usefixtures`, `request.getfixturevalue("...")`, mock/hypothesis parameter stripping, comment directives, imports, and class bases. |
| `src/pytest_pinout/resolver.py` | Exact 6-step pytest fixture lookup precedence, shadow-chain builder, `shadow_pairs`, `usefixtures`, and dynamic edge integration. |
| `src/pytest_pinout/type_bridge.py` | AST yield/async type unwrapper, collision-free `.pyi` mirror stub synthesizer, `_pinout_contracts.py` emitter (`_unwrap`, `_Expect`/`_expect_of`), `sourcemap.json`, `pyright`/`mypy` runners and diagnostic mappers, and `fast-ast` structural matcher. |
| `src/pytest_pinout/auditor.py` | DAG rule engine (`PIN002`, `PIN004`, `PIN005`, `PIN006`, `PIN007`) and `audit_project()` orchestrator. |
| `src/pytest_pinout/runtime.py` | `PinoutContractError`, `unwrap_fixture_return_type`, per-parameter `TYPE_CHECKING`-safe hint resolution, O(1) sampled validator with optional `beartype`, and `RuntimeValidator` state + xdist merge + dynamic edge persistence. |
| `src/pytest_pinout/reporters.py` | Text, JSON, SARIF v2.1.0, and graph formatters plus `RULE_METADATA`. |
| `src/pytest_pinout/plugin.py` | Pytest CLI flags, INI options, `pytest_fixture_setup`, `pytest_pyfunc_call`, `FixtureRequest.getfixturevalue` wrapper, `pytest_testnodedown`, `pytest_sessionfinish`, `pytest_terminal_summary`. |
| `src/pytest_pinout/cli.py` | Standalone `pinout` CLI (`check`, `graph`, `init-manifests`, `--version`). |

## 4. Core Technical Rules

### 4.1 Exact 6-Step Fixture Resolution (`resolver.py`)
1. **Direct parametrization**: `@pytest.mark.parametrize("p", ...)` where `indirect` is False or does not include `"p"`.
2. **Indirect parametrization**: When `indirect=True` or `"p" in indirect`, resolve via steps 3–6 and mark `resolution="indirect_parametrize"`.
3. **Class and module scope**: Enclosing test class, then enclosing module. When a fixture requests its own name (`super`-style self-shadowing), skip self and continue outward.
4. **Ancestor `conftest.py` chain**: Nearest directory walking upward to `root`, building `shadow_chain`.
5. **Explicit `pytest_plugins`**: Modules declared in consumer file or ancestor `conftest.py` files.
6. **Built-in & third-party manifests**: Merged with precedence `KNOWN_PLUGIN_FIXTURES < plugin_manifests.json < BUILTIN_FIXTURES`.

### 4.2 Type-Contract Bridge (`type_bridge.py`)
- Emit deterministic unique `.pyi` mirror stubs under `<cache_dir>/stubs/_pinout_m_<idx>_<stem>.pyi` (plus `_pinout_builtins.pyi` for manifest fixtures used in edges).
- **Async generator rule**: Any fixture with `is_generator=True` or outer return annotation `AsyncGenerator`/`AsyncIterator` MUST be emitted as `def` (NOT `async def`) in `.pyi` stubs; only async non-generator fixtures are emitted as `async def`.
- **Nominal identity rule**: When a class/Protocol/TypedDict is defined in a package-importable module (every parent directory up to `root` has `__init__.py`), re-import it from its dotted module path in the stub instead of re-declaring it. Rewrite bare `from conftest import X` imports in descendant stubs to the nearest ancestor `_pinout_cf_N` stub.
- **Liskov check (`PIN003`)**: Emit `_Expect(Generic[_T])` with `accept(self, value: _T) -> None: pass` and `_expect_of(sample: _T) -> _Expect[_T]: raise NotImplementedError`, checking `_expect_of(_unwrap(ancestor())).accept(_unwrap(override()))` so `_T` is fixed to the ancestor type without union widening.
- **Real stub bodies in `_pinout_contracts.py`**: Use `raise NotImplementedError` / `pass` so `mypy` never reports `[empty-body]`.
- **JSON indexing**: `mypy --output=json` emits 1-indexed NDJSON lines; `pyright --outputjson` emits a single JSON document with 0-indexed `range.start.line` (add `+1`).

### 4.3 Rule Catalog (`PIN001`–`PIN007`)
- `PIN001` (error): Type contract mismatch (static via `pyright`/`mypy`/`fast-ast`, or runtime provider/consumer).
- `PIN002` (error): Accidental fixture shadowing without `# pinout: override` or `@pinout.override`.
- `PIN003` (error): Liskov override violation when overriding fixture type is not assignable to ancestor fixture type.
- `PIN004` (error/warning): Visibility boundary breach (`_private` / `local` cross-file, `subtree` outside `owner_dir`, or `deprecated` warning).
- `PIN005` (error): Static scope inversion (wider fixture depending on narrower fixture; excludes `request`, dynamic scopes, and self-shadowing).
- `PIN006` (error): Circular dependency in fixture DAG including indirect cross-layer cycles (allows super-style self-shadowing).
- `PIN007` (warning/error): Missing fixture/test annotations (configurable per directory) or unused fixtures (excluding `autouse`, `usefixtures`, `dynamic_getfixturevalue`, and shadowed parents).

### 4.4 Runtime Enforcement (`runtime.py` & `plugin.py`)
- Modes: `off` (default), `warn`, `strict` (CLI `--pinout` defaults to `strict` when passed bare).
- Per-parameter safe hint resolution: call `inspect.unwrap(func)` first; if `get_type_hints(func, include_extras=True)` fails with `NameError`/`TypeError`, resolve each annotation individually via `types.FunctionType` + `get_type_hints` (no `eval()`), deferring only the unresolvable parameter(s) and incrementing `deferred_to_static`.
- O(1) container sampling: check container type + first `sample_size` (default 5) and last 1 elements without materializing iterators or scanning full sequences.
- Optional `beartype.door.is_bearable` delegation when `use_beartype=True` and `beartype` is installed.
- `pytest-xdist` aggregation via `pytest_testnodedown` and dynamic edge persistence to `.pinout_cache/dynamic_edges.json`.

## 5. Configuration Schema

```toml
[tool.pytest.ini_options]
pinout_runtime_mode = "off"          # "off" | "warn" | "strict"
pinout_runtime_sample_size = 5
pinout_use_beartype = false

[tool.pinout]
type_checker = "auto"                # "auto" | "pyright" | "mypy" | "fast-ast"
strict_shadowing = true
enforce_liskov_overrides = true
require_fixture_annotations = "warn" # "off" | "warn" | "error"
require_test_param_annotations = "off"
fail_on_unused = false

[[tool.pinout.boundaries]]
path = "tests/conftest.py"
default_visibility = "public"
require_fixture_annotations = "error"
```

## 6. Verification & Delivery
- Unit tests per module plus comprehensive bespoke scenario tests (`tests/test_scenarios.py`).
- Real-world validation against 3 shallow-cloned public GitHub repositories in `/tmp/pinout-realworld/` (not committed).
- `ruff check src tests`, `ruff format --check src tests`, `ty check src`, `coverage` `>=90%` floor, `uv build`, and `uvx twine check --strict dist/*`.
- CI matrix across Python `3.10`–`3.13` and `pytest` `8.x` & latest `9.x`.
- Release `v1.0.1` via GitHub Actions `.github/workflows/publish.yml` (OIDC Trusted Publishing).
