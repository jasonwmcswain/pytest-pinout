# `pytest-pinout`

[![CI](https://github.com/jasonwmcswain/pytest-pinout/actions/workflows/ci.yml/badge.svg)](https://github.com/jasonwmcswain/pytest-pinout/actions/workflows/ci.yml)
[![Publish to PyPI](https://github.com/jasonwmcswain/pytest-pinout/actions/workflows/publish.yml/badge.svg)](https://github.com/jasonwmcswain/pytest-pinout/actions/workflows/publish.yml)
[![PyPI version](https://img.shields.io/pypi/v/pytest-pinout)](https://pypi.org/project/pytest-pinout/)
[![Python Versions](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://pypi.org/project/pytest-pinout/)
[![Pytest Compatibility](https://img.shields.io/badge/pytest-%3E%3D8.0%20(8%20%26%209%2B)-blue)](https://docs.pytest.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

<!-- METRICS-BADGES:START -->
[![Coverage](https://img.shields.io/badge/coverage-93.2%25-brightgreen)](https://github.com/jasonwmcswain/pytest-pinout/actions/workflows/ci.yml)
[![Pass Rate](https://img.shields.io/badge/pass%20rate-100%25-brightgreen)](https://github.com/jasonwmcswain/pytest-pinout/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-363%20passed-brightgreen)](https://github.com/jasonwmcswain/pytest-pinout/actions/workflows/ci.yml)
<!-- METRICS-BADGES:END -->
[![Type Check](https://img.shields.io/badge/type%20check-ty-blue)](https://github.com/jasonwmcswain/pytest-pinout/actions/workflows/ci.yml)
[![Code Style & Security](https://img.shields.io/badge/ruff-lint%20%2B%20bandit-261230?logo=ruff)](https://github.com/jasonwmcswain/pytest-pinout/actions/workflows/ci.yml)
[![Typing](https://img.shields.io/badge/typing-PEP%20561-blue)](src/pytest_pinout/py.typed)
[![Runtime Dependencies](https://img.shields.io/badge/runtime%20deps-pytest%20%2B%20tomli%3C3.11-brightgreen)](pyproject.toml)
[![CI Reporting](https://img.shields.io/badge/SARIF-2.1.0-blue)](https://sarifweb.azurewebsites.net/)
[![Parallelism](https://img.shields.io/badge/pytest--xdist-compatible-brightgreen)](https://pytest-xdist.readthedocs.io/)

**Static and runtime fixture contract verifier and DAG auditor for `pytest` 8/9+ (Python 3.10+).**

`pytest-pinout` treats `pytest` fixtures like typed hardware pinouts: every provider declares what it supplies, every consumer socket declares what it expects, and every dependency edge is verified both **statically** (without executing your tests) and optionally **at runtime** inside `pytest`.

---

## Why `pytest-pinout`?

Large `pytest` suites suffer from a class of bugs that standard type checkers (`mypy`, `pyright`, `ty`) cannot see because fixture wiring happens dynamically by parameter name:

- **Silent type mismatches (`PIN001`)** — a fixture's return type (including `yield` / async-generator yields) drifts out of sync with what downstream fixtures or tests expect.
- **Accidental shadowing across `conftest.py` hierarchies (`PIN002`)** — a new local fixture quietly hides a shared ancestor fixture without an explicit override marker.
- **Breaking fixture overrides (`PIN003`)** — an intentional override returns a type that is incompatible with the ancestor fixture contract (Liskov violation).
- **Broken encapsulation & stale fixtures (`PIN004`)** — tests reach across directory boundaries for private/subtree-local fixtures or continue using deprecated fixtures.
- **Scope inversions (`PIN005`)** — a wider-scoped fixture (e.g., `session`) depends on a narrower-scoped fixture (e.g., `function`) before runtime fails with `ScopeMismatch`.
- **Circular fixture dependencies (`PIN006`)** — dependency cycles (checked accurately per active scope, without false cycles across sibling overrides or valid `super`-shadowing).
- **Untyped or orphaned fixtures (`PIN007`)** — missing return annotations, optional test-parameter annotation enforcement, and dead-fixture detection.

---

## Safety & Verification Guarantees

Every push and pull request is verified in [GitHub Actions CI](.github/workflows/ci.yml):

- **Enforced coverage floor (`>=90%`):** Measured from interpreter start via `coverage.py` across the full suite (`93.2%` line coverage — 3,492 / 3,747 statements — with `100%` pass rate across `363` tests).
- **Cross-version matrix:** Tested against Python `3.10`, `3.11`, `3.12`, and `3.13`, plus `pytest 8.x` and latest `pytest 9.x`.
- **Static & security checks:** `ty check src`, PEP 561 `py.typed` marker, `ruff check src tests` (including Bandit `S` security rules), and `ruff format --check src tests`.
- **Minimal runtime dependencies:** Requires only `pytest>=8.0` (plus `tomli>=2.0` on Python `<3.11`). Optional `beartype>=0.18` enables delegated runtime checks.
- **Isolated type-checker invocations:** Subprocess `mypy` and `pyright` runs use synthesized stub files isolated from target-repository type-checker configuration quirks.
- **Trusted PyPI Publishing & distribution checks:** Built with `hatchling`, validated with `twine check --strict`, and published via GitHub OIDC Trusted Publishing ([publish.yml](.github/workflows/publish.yml)).
- **Spec-compliant CI telemetry:** Exports schema-versioned JSON and SARIF v2.1.0 diagnostics, and aggregates runtime metrics cleanly on the `pytest-xdist` controller without worker file races.

---

## Installation

With `uv`:

```bash
uv add --dev pytest-pinout
```

With `pip`:

```bash
pip install pytest-pinout
```

With optional [`beartype`](https://github.com/beartype/beartype) delegation for runtime checking:

```bash
uv add --dev "pytest-pinout[beartype]"
# or
pip install "pytest-pinout[beartype]"
```

The runtime plugin registers automatically via the `pytest11` entry point (`pinout`) and stays dormant (`off`) unless enabled via CLI flags or `pyproject.toml`.

---

## Quick Start

### Static Verification (CLI)

```bash
# Audit the entire repository (auto-selects pyright, mypy, or fast-ast)
pinout check

# Fast zero-subprocess AST check (ideal for pre-commit and tight dev loops)
pinout check --fast

# Force a specific backend and emit warnings as failures
pinout check --type-checker mypy --fail-on-warnings

# Audit specific paths while automatically expanding ancestor conftest.py files
pinout check tests/unit/test_auth.py

# Inspect resolved fixture wiring for a file or nodeid
pinout graph tests/test_api.py

# Cache installed pytest11 plugin fixture manifests for faster/richer static resolution
pinout init-manifests
```

### Runtime Verification (`pytest` Plugin)

> **Tip:** Because `--pinout` uses `argparse` `nargs="?"`, pass an explicit value when placing it before a test path (`pytest --pinout=strict tests/`) or place the flag after the path (`pytest tests/ --pinout`). Otherwise `argparse` attempts to consume the path as the `--pinout` mode value.

```bash
# Warn on runtime contract mismatches without failing the suite (great for adoption)
pytest --pinout=warn tests/

# Fail on runtime contract mismatches (equivalent to bare --pinout after paths)
pytest --pinout=strict tests/
pytest tests/ --pinout

# Tune O(1) bounded container sampling or delegate checks to beartype
pytest --pinout=strict --pinout-sample-size=10 --pinout-beartype tests/

# Export runtime diagnostics as JSON or SARIF v2.1.0
pytest --pinout=warn --pinout-json=reports/pinout.json --pinout-sarif=reports/pinout.sarif tests/
```

---

## Dual-Engine Architecture

```mermaid
flowchart LR
    A["pytest Source Tree<br/>(conftest.py + test_*.py)"] --> B["AST Indexer<br/>(indexer.py)"]
    M["Builtins & Plugin Manifests<br/>(manifests.py)"] --> C["6-Level Fixture Resolver<br/>(resolver.py)"]
    D[".pinout_cache/dynamic_edges.json"] --> C
    B --> C
    C --> E["DAG & Hygiene Auditor<br/>(PIN002, PIN004-PIN007)"]
    C --> F["Static Type Bridge<br/>(type_bridge.py: PIN001, PIN003)"]
    F --> F1["pyright / mypy<br/>(synthesized stubs)"]
    F --> F2["fast-ast<br/>(zero-subprocess matcher)"]
    R["pytest Runtime Plugin<br/>(plugin.py + runtime.py)"] --> D
    R --> G["Reporters<br/>(Text / JSON / SARIF 2.1.0)"]
    E --> G
    F --> G
```

### 1. Static Type Bridge & DAG Auditor
- **Indexer (`indexer.py`):** Parses `conftest.py` files, test modules, sync/async generator fixtures, `@pytest.mark.parametrize` (direct & indirect), `@pytest.mark.usefixtures`, `pytest_plugins`, class bases, `TYPE_CHECKING` blocks, and `# pinout:` directives without importing test modules.
- **6-Level Resolver (`resolver.py`):** Mirrors pytest's exact shadowing precedence (`direct_parametrize` → `indirect_parametrize` → `class` → `module` → `conftest` → `plugin` → `builtin`), tracks full shadow chains, and merges runtime-observed `request.getfixturevalue()` edges from `.pinout_cache/dynamic_edges.json`.
- **Static Type Bridge (`type_bridge.py`):** Synthesizes isolated typing stubs for `pyright` and `mypy` (unwrapping `Generator`, `Iterator`, `AsyncGenerator`, `AsyncIterator`, `Coroutine`, and `Annotated`), or runs the pure-AST `fast-ast` matcher with dict invariance, unions, generics, `Literal`, `TypedDict`, and subclass checks.

### 2. Runtime Engine
- **Hooked into `pytest_fixture_setup` and `pytest_pyfunc_call` (`plugin.py`, `runtime.py`):** Verifies yielded/returned fixture values against provider return annotations and injected values against test parameter annotations.
- **O(1) bounded sampling:** Samples at most `--pinout-sample-size` elements per container (default `5`) so large lists/dicts/sets stay fast.
- **Safe forward-ref deferral:** Unresolvable forward references and `TYPE_CHECKING`-only annotations are counted (`deferred_to_static`) and skipped cleanly rather than crashing runtime execution.
- **Dynamic edge discovery:** Wraps `FixtureRequest.getfixturevalue` (ignoring internal `_pytest.` and `pluggy.` callers) to record dynamic fixture lookups into `.pinout_cache/dynamic_edges.json` so subsequent static runs see them as `[dynamic_getfixturevalue]` edges.
- **`pytest-xdist` compatible:** Workers serialize metrics, violations, and dynamic edges via `workeroutput["pinout"]`; the controller merges them in `pytest_testnodedown` and writes reports once.

---

## Rules Reference

| Rule | Severity | Description |
| :--- | :--- | :--- |
| `PIN001` | `error` | Provider return type is incompatible with consumer parameter expectation. |
| `PIN002` | `error` | Fixture shadows an ancestor fixture without an explicit override marker. |
| `PIN003` | `error` | Overriding fixture return type is not assignable to the ancestor fixture type. |
| `PIN004` | `error` / `warning` | Consumer violates fixture visibility boundary (`error`) or uses a deprecated fixture (`warning`). |
| `PIN005` | `error` | Wider-scoped fixture depends on a narrower-scoped fixture. |
| `PIN006` | `error` | Circular dependency detected in the resolved fixture DAG. |
| `PIN007` | `warning` / `error` | Fixture or test parameter is missing a type annotation, or fixture appears unused. |

### PIN001: Type contract mismatch
Triggered statically (via `pyright`, `mypy`, or `fast-ast`) or at runtime (`--pinout=warn|strict`) when a provider's yielded/returned type is not assignable to a consumer socket's parameter annotation. Generator/async-generator fixtures are unwrapped automatically (e.g., `Iterator[Session]` → `Session`, `AsyncGenerator[Client, None]` → `Client`).

### PIN002: Accidental fixture shadowing
Triggered when `strict_shadowing = true` (default) and a fixture redefines an ancestor fixture with the same name without `@pinout.override` or `# pinout: override`. Bundled fallback plugin fixtures are excluded from accidental-shadow checks unless explicitly verified via builtins or cached manifests.

### PIN003: Liskov override violation
Triggered when `enforce_liskov_overrides = true` (default) and an overriding fixture's unwrapped return type is not assignable to the ancestor fixture's unwrapped return type.

### PIN004: Visibility boundary breach
Fixtures default to `subtree` visibility (or `local` for leading-underscore fixtures, unless overridden by a `[[tool.pinout.boundaries]]` policy or explicit decorator/comment). Consuming a `local` fixture from another file or a `subtree` fixture outside its directory tree emits an `error`. Using a `deprecated` fixture emits a `warning` (even in the same file).

### PIN005: Static scope inversion
Triggered when a broader-scoped fixture depends on a narrower-scoped fixture (`function < class < module < package < session`).

### PIN006: Circular fixture dependency
Detects cycles across the resolved fixture dependency graph evaluated per active scope, preventing false-positive cycles across disjoint sibling overrides or valid self-shadowing (`super`-fixture) chains.

### PIN007: Untyped or orphaned fixture
Flags fixtures missing return annotations (default: `warn`), test parameters missing annotations (default: `off`), and unused fixtures when `fail_on_unused = true` (default: `false`). Scoped `pinout check <paths>` runs restrict `PIN007` reporting to the requested paths while still expanding ancestor `conftest.py` files for accurate resolution.

---

## Comment Directives & Decorators

### Comment Directives

Place `# pinout: ...` comments on or directly above a fixture or test definition:

| Directive | Effect |
| :--- | :--- |
| `# pinout: override` | Marks a fixture as an intentional override of an ancestor fixture (suppresses `PIN002`). |
| `# pinout: deprecated` | Marks a fixture as deprecated (emits `PIN004` warning on use). |
| `# pinout: visibility=public\|subtree\|local\|deprecated` | Declares visibility boundary for the fixture. |
| `# pinout: ignore=PIN002` (or comma/space-separated codes) | Suppresses one or more specific rule codes on that fixture or consumer (e.g., `# pinout: ignore=PIN002, PIN007`). |

### Zero-Overhead Decorators

`pytest_pinout` exports metadata-only decorators that attach marker attributes without wrapping your function signature or altering runtime behavior:

```python
import pytest
import pytest_pinout as pinout


@pinout.visibility("public")
@pytest.fixture
def api_client() -> Client:
    return Client()


@pinout.override
@pytest.fixture
def db_session() -> ReadOnlySession:
    return ReadOnlySession()


@pinout.deprecated
@pytest.fixture
def legacy_token() -> str:
    return "deprecated"
```

---

## Configuration (`pyproject.toml`)

All settings are optional and fall back to safe defaults:

```toml
[tool.pinout]
# "auto" (pyright -> mypy -> fast-ast), "pyright", "mypy", or "fast-ast"
type_checker = "auto"
strict_shadowing = true
enforce_liskov_overrides = true
# "off", "warn", or "error"
require_fixture_annotations = "warn"
require_test_param_annotations = "off"
fail_on_unused = false

[[tool.pinout.boundaries]]
path = "tests/unit/**"
default_visibility = "local"
require_fixture_annotations = "error"

[[tool.pinout.boundaries]]
path = "tests/shared/"
default_visibility = "public"

[tool.pytest.ini_options]
# Runtime plugin defaults (off | warn | strict)
pinout_runtime_mode = "off"
# Must be >= 1 in pyproject.toml (CLI --pinout-sample-size accepts >= 0)
pinout_runtime_sample_size = 5
pinout_use_beartype = false
```

`pytest-pinout` also respects existing `testpaths` and `python_files` settings from `[tool.pytest.ini_options]`.

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `pinout --version` | Print `pytest-pinout <version>`. |
| `pinout check [PATHS...] [--fast] [--type-checker {auto,pyright,mypy,fast-ast}] [--format {text,json,sarif}] [--output/-o FILE] [--root DIR] [--config FILE] [--fail-on-warnings]` | Run static fixture contract verification. Exits `0` on clean/warnings-only (unless `--fail-on-warnings`), `1` on errors, `2` on usage/config/IO errors. |
| `pinout graph [TARGET] [--format {text,json}] [--root DIR] [--config FILE]` | Render the resolved fixture dependency graph for the whole project, a file/path prefix, or a pytest nodeid. |
| `pinout init-manifests [--root DIR] [--output FILE]` | Introspect installed `pytest11` plugins and write fixture manifests (default: `<root>/.pinout_cache/plugin_manifests.json`). |

---

## CI / GitHub Code Scanning (SARIF)

Generate SARIF v2.1.0 output and upload it with `github/codeql-action/upload-sarif`:

```yaml
- name: Run pytest-pinout static audit
  run: pinout check --format sarif -o pinout.sarif

- name: Upload SARIF to GitHub Code Scanning
  if: always()
  uses: github/codeql-action/upload-sarif@v3
  with:
    sarif_file: pinout.sarif
```

---

## Real-World Validation Summary

Validated against three real-world repositories (shallow clones, zero crashes, zero false positives):

| Repository | Indexed | `fast-ast` | `mypy` | `pyright` | SARIF v2.1.0 | Findings |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`jasonwmcswain/pytest-async-diag`](https://github.com/jasonwmcswain/pytest-async-diag) | 0 conftests, 0 top-level fixtures¹, 33 tests | 0.05s (0.01s check) | 3.42s (3.38s check) | 1.58s (1.54s check) | Valid (0 results) | 0 errors, 0 warnings |
| [`pallets/itsdangerous`](https://github.com/pallets/itsdangerous) | 0 conftests, 12 fixtures, 37 tests | 0.07s (0.01s check) | 3.39s (3.33s check) | 1.43s (1.36s check) | Valid (12 results) | 0 errors, 12 genuine `PIN007` warnings² |
| [`pallets/click`](https://github.com/pallets/click) | 1 conftest, 3 fixtures, 645 tests | 1.68s (0.19s check) | 5.43s cold / 2.22s cached | 4.05s (2.51s check) | Valid (3 results) | 0 errors, 3 genuine `PIN007` warnings² |

¹ `pytest-async-diag` defines fixtures inline inside `pytester.makepyfile(...)` strings and loads `pytest_plugins = ["pytester"]` (resolved cleanly to `pytest.Pytester`).  
² Every `PIN007` warning corresponds to a real fixture missing a return type annotation (`itsdangerous`: 12 fixtures across test classes; `click`: `runner`, `_patch_for_completion`, and `_restore_available_shells`). Private `_`-prefixed fixtures triggered zero false `PIN004` errors.

Runtime validation (`pytest --pinout=warn`) and CLI extras:
- **`pallets/itsdangerous`:** `297 passed in 1.43s` — `checked_providers=142`, `checked_consumers=406`, `deferred_to_static=0`, `dynamic_edges=0`, `violations=0`.
- **`pallets/click`:** `checked_providers=7022`, `checked_consumers=221`, `deferred_to_static=0`, `dynamic_edges=4`, `violations=0` (`2,698 passed`, `24 skipped`, `31,000 deselected`, `2 xfailed`, plus 1 cwd-dependent test `test_expand_args` passing when run from the `click` repo root). The runtime hook automatically captured all 4 dynamic `request.getfixturevalue(pytest_fixture)` edges (`capfd`, `capsys`), persisted them to `.pinout_cache/dynamic_edges.json`, and `pinout graph` rendered them as `[dynamic_getfixturevalue]`. Re-running `mypy`, `pyright`, and `SARIF` with those dynamic edges loaded completed cleanly with `0 errors, 3 warnings`.
- **`pinout init-manifests`:** Succeeded on all three repositories, writing 4 installed `pytest11` plugin fixture manifests (`pytest-cov`: `cov`, `no_cover`; `pytest-xdist`: `testrun_uid`, `worker_id`).

---

## License

Licensed under the [Apache License 2.0](LICENSE).
