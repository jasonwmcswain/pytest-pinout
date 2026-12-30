# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1] - 2026-12-30

### Added

- **AST fixture & consumer indexer** (`indexer.py`) supporting `conftest.py` hierarchies, module/class fixtures, sync/async generators, `@pytest.mark.parametrize` (direct and indirect), `@pytest.mark.usefixtures`, `pytest_plugins`, class inheritance bases, `TYPE_CHECKING` imports, and `# pinout:` comment directives (`override`, `deprecated`, `visibility=...`, `ignore=...`).
- **Exact 6-level pytest fixture resolver** (`resolver.py`) modeling pytest's shadowing hierarchy (`direct_parametrize`, `indirect_parametrize`, `class`, `module`, `conftest`, `plugin`, `builtin`, `usefixtures`, `dynamic_getfixturevalue`), shadow chains, override pairs, and dynamic edge merging from `.pinout_cache/dynamic_edges.json`.
- **Bundled plugin & builtin manifest registry** (`manifests.py`) with curated pytest builtin contracts, fallback plugin fixture manifests, and live `pytest11` plugin introspection persisted to `.pinout_cache/plugin_manifests.json`.
- **Dual-engine static type contract bridge** (`type_bridge.py`) synthesizing isolated verification stubs for `pyright` and `mypy`, plus a zero-subprocess pure-AST `fast-ast` matcher with dict invariance, generics, unions, `Literal`, `Annotated`, `TypedDict`, protocols, and generator/async-generator unwrapping.
- **DAG & contract auditor** (`auditor.py`) enforcing rules `PIN001`–`PIN007`:
  - `PIN001`: Type contract mismatch
  - `PIN002`: Accidental fixture shadowing
  - `PIN003`: Liskov override violation
  - `PIN004`: Visibility boundary breach & deprecation warnings
  - `PIN005`: Static scope inversion
  - `PIN006`: Circular fixture dependency (checked per active scope without mutating global shadow edges)
  - `PIN007`: Untyped or orphaned fixture (scoped cleanly to requested paths with ancestor `conftest.py` expansion)
- **Runtime contract verifier & `pytest11` plugin** (`runtime.py`, `plugin.py`) with `--pinout[=off|warn|strict]`, O(1) bounded container sampling (`--pinout-sample-size`), optional `beartype` delegation (`--pinout-beartype`), safe forward-ref deferral to static analysis, dynamic `request.getfixturevalue()` edge discovery, `pytest-xdist` worker aggregation, and `--pinout-json` / `--pinout-sarif` report outputs.
- **Standalone CLI** (`cli.py`) exposing `pinout check`, `pinout graph`, and `pinout init-manifests`.
- **Multi-format reporters** (`reporters.py`) producing aligned terminal text, schema-versioned JSON, and SARIF v2.1.0 output for GitHub Code Scanning.
- **Zero-overhead public decorators** (`@override`, `@visibility`, `@deprecated`) and PEP 561 `py.typed` marker.
- **Configuration support** (`config.py`) for `[tool.pinout]`, `[[tool.pinout.boundaries]]`, and `[tool.pytest.ini_options]` in `pyproject.toml`.
- **CI & publishing workflows** (`.github/workflows/ci.yml`, `.github/workflows/publish.yml`) with ruff (including Bandit `S` rules), ruff format check, `ty` typecheck, Python 3.10–3.13 + pytest 8.x matrix, `>=90%` coverage gate, and PyPI OIDC Trusted Publishing.
