"""DAG, shadowing, visibility, scope, cycle, and hygiene auditor for pytest-pinout."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pytest_pinout.config import load_config, match_boundary
from pytest_pinout.indexer import discover_files, index_project
from pytest_pinout.manifests import get_all_manifest_fixtures, is_bundled_plugin_fallback
from pytest_pinout.model import (
    SCOPE_RANK,
    BindingEdge,
    ConsumerSocket,
    ContractViolation,
    FixturePin,
    ModuleIndex,
    PinoutConfig,
    PolicyLevel,
    ProjectGraph,
)
from pytest_pinout.resolver import (
    _ancestor_conftests,
    _iter_plugin_modules,
    load_dynamic_edges,
    resolve_graph,
)
from pytest_pinout.type_bridge import check_type_contracts

_PinKey = tuple[Path, str | None, str, int]


@dataclass
class AuditResult:
    """Summary and diagnostics returned by :func:`audit_project`."""

    violations: list[ContractViolation]
    indexed_conftests: int
    indexed_fixtures: int
    indexed_tests: int
    backend_used: str
    typecheck_seconds: float
    total_seconds: float


def _pin_key(pin: FixturePin) -> _PinKey:
    return (pin.file, pin.class_name, pin.name, pin.lineno)


def _consumer_pin_key(consumer: ConsumerSocket) -> _PinKey:
    return (consumer.file, consumer.class_name, consumer.name, consumer.lineno)


def _pin_sort_key(key: _PinKey) -> tuple[str, str, str, int]:
    return (str(key[0]), key[1] or "", key[2], key[3])


def _format_ref(file: Path, lineno: int) -> str:
    return f"{file}:{lineno}" if lineno > 0 else str(file)


def _all_pins_by_key(graph: ProjectGraph) -> dict[_PinKey, FixturePin]:
    pins: dict[_PinKey, FixturePin] = dict(graph.fixtures_by_key)
    for mod in graph.modules.values():
        for pin in mod.fixtures:
            pins.setdefault(_pin_key(pin), pin)
    for edge in graph.edges:
        if edge.provider is not None:
            pins.setdefault(_pin_key(edge.provider), edge.provider)
    return pins


def _is_direct_parametrize(consumer: ConsumerSocket, param_name: str) -> bool:
    for binding in reversed(consumer.parametrize):
        if param_name in binding.argnames:
            return not binding.is_indirect(param_name)
    return False


def _canonicalize_cycle(cycle_keys: list[_PinKey]) -> tuple[_PinKey, ...]:
    min_idx = min(range(len(cycle_keys)), key=lambda idx: _pin_sort_key(cycle_keys[idx]))
    return tuple(cycle_keys[min_idx:] + cycle_keys[:min_idx])


def _expand_paths_with_ancestor_conftests(root: Path, paths: Sequence[Path]) -> list[Path]:
    """Include ancestor ``conftest.py`` files so scoped audits resolve parent fixtures."""
    expanded: list[Path] = []
    seen: set[Path] = set()
    for raw_path in paths:
        candidate = raw_path.resolve() if raw_path.is_absolute() else (root / raw_path).resolve()
        if not candidate.exists():
            continue
        start = candidate if candidate.is_dir() else candidate.parent
        if start.is_relative_to(root):
            current = root
            conftest_candidates = [current / "conftest.py"]
            for part in start.relative_to(root).parts:
                current = current / part
                conftest_candidates.append(current / "conftest.py")
            for cf in conftest_candidates:
                if cf.is_file():
                    resolved_cf = cf.resolve()
                    if resolved_cf not in seen:
                        seen.add(resolved_cf)
                        expanded.append(resolved_cf)
        if candidate not in seen:
            seen.add(candidate)
            expanded.append(candidate)
    return expanded


def check_visibility(
    consumer_file: Path,
    pin: FixturePin,
    lineno: int = 0,
) -> ContractViolation | None:
    """Enforce ``PIN004`` fixture visibility and deprecation boundaries."""
    if "PIN004" in pin.ignore_codes:
        return None
    if pin.is_builtin and pin.visibility != "deprecated":
        return None

    effective_vis = pin.visibility
    if not pin.visibility_explicit and pin.visibility == "subtree" and pin.name.startswith("_"):
        effective_vis = "local"

    if effective_vis == "public":
        return None

    if effective_vis == "deprecated":
        return ContractViolation(
            code="PIN004",
            severity="warning",
            file=consumer_file,
            lineno=lineno,
            message=f"Fixture '{pin.name}' is deprecated.",
            provider_ref=_format_ref(pin.file, pin.lineno),
            consumer_ref=_format_ref(consumer_file, lineno),
            remediation=(
                f"Replace usage of deprecated fixture '{pin.name}' "
                "or add '# pinout: ignore=PIN004'."
            ),
        )

    consumer_resolved = consumer_file.resolve()
    if effective_vis == "local":
        if consumer_resolved != pin.file.resolve():
            return ContractViolation(
                code="PIN004",
                severity="error",
                file=consumer_file,
                lineno=lineno,
                message=(
                    f"Fixture '{pin.name}' is local to '{pin.file}' and cannot be used "
                    f"from '{consumer_file}'."
                ),
                provider_ref=_format_ref(pin.file, pin.lineno),
                consumer_ref=_format_ref(consumer_file, lineno),
                remediation=(
                    f"Move '{pin.name}' or mark it with @pinout.visibility('subtree') "
                    "or @pinout.visibility('public')."
                ),
            )
        return None

    # Default Path() has empty parts; treat only explicit directories as subtree bounds.
    if pin.owner_dir.parts and not consumer_resolved.is_relative_to(pin.owner_dir.resolve()):
        return ContractViolation(
            code="PIN004",
            severity="error",
            file=consumer_file,
            lineno=lineno,
            message=(
                f"Fixture '{pin.name}' has subtree visibility under '{pin.owner_dir}' "
                f"and cannot be used from '{consumer_file}'."
            ),
            provider_ref=_format_ref(pin.file, pin.lineno),
            consumer_ref=_format_ref(consumer_file, lineno),
            remediation=(
                f"Move the consumer under '{pin.owner_dir}', mark '{pin.name}' with "
                "@pinout.visibility('public'), or add '# pinout: ignore=PIN004'."
            ),
        )
    return None


def check_scope_inversion(
    consumer: FixturePin,
    provider: FixturePin,
) -> ContractViolation | None:
    """Enforce ``PIN005`` scope monotonicity between fixture consumer and provider."""
    if "PIN005" in consumer.ignore_codes or "PIN005" in provider.ignore_codes:
        return None
    if consumer.name == provider.name:
        return None
    if provider.name == "request":
        return None
    if consumer.dynamic_scope or provider.dynamic_scope:
        return None

    if SCOPE_RANK[consumer.scope] > SCOPE_RANK[provider.scope]:
        return ContractViolation(
            code="PIN005",
            severity="error",
            file=consumer.file,
            lineno=consumer.lineno,
            message=(
                f"Scope inversion: {consumer.scope}-scoped fixture '{consumer.name}' depends on "
                f"narrower {provider.scope}-scoped fixture '{provider.name}'."
            ),
            provider_ref=_format_ref(provider.file, provider.lineno),
            consumer_ref=_format_ref(consumer.file, consumer.lineno),
            remediation=(
                f"Widen '{provider.name}' to '{consumer.scope}' scope, narrow '{consumer.name}' "
                f"to '{provider.scope}' scope, or add '# pinout: ignore=PIN005'."
            ),
        )
    return None


def check_shadowing(graph: ProjectGraph, config: PinoutConfig) -> list[ContractViolation]:
    """Enforce ``PIN002`` explicit override markers when ``strict_shadowing`` is enabled."""
    if not config.strict_shadowing:
        return []

    violations: list[ContractViolation] = []
    for override, ancestor in graph.shadow_pairs:
        if override.explicit_override:
            continue
        if is_bundled_plugin_fallback(ancestor):
            continue
        if "PIN002" in override.ignore_codes or "PIN002" in ancestor.ignore_codes:
            continue
        ancestor_ref = _format_ref(ancestor.file, ancestor.lineno)
        violations.append(
            ContractViolation(
                code="PIN002",
                severity="error",
                file=override.file,
                lineno=override.lineno,
                message=(
                    f"Fixture '{override.name}' shadows existing fixture from '{ancestor_ref}' "
                    "without @pinout.override."
                ),
                provider_ref=ancestor_ref,
                consumer_ref=_format_ref(override.file, override.lineno),
                remediation=(
                    f"Decorate '{override.name}' with @pinout.override, add '# pinout: override', "
                    "or add '# pinout: ignore=PIN002'."
                ),
            )
        )
    return violations


def _find_cycles_in_adj(
    adj_sets: dict[_PinKey, set[_PinKey]],
    pins_by_key: dict[_PinKey, FixturePin],
    seen_cycles: set[tuple[_PinKey, ...]],
    violations: list[ContractViolation],
) -> None:
    adj: dict[_PinKey, tuple[_PinKey, ...]] = {
        key: tuple(sorted(neighbors, key=_pin_sort_key)) for key, neighbors in adj_sets.items()
    }
    color: dict[_PinKey, int] = {}

    for start in sorted(adj, key=_pin_sort_key):
        if color.get(start, 0) != 0:
            continue
        color[start] = 1
        path: list[_PinKey] = [start]
        path_pos: dict[_PinKey, int] = {start: 0}
        stack: list[tuple[_PinKey, int]] = [(start, 0)]

        while stack:
            node, idx = stack[-1]
            neighbors = adj.get(node, ())
            if idx >= len(neighbors):
                stack.pop()
                path.pop()
                del path_pos[node]
                color[node] = 2
                continue

            stack[-1] = (node, idx + 1)
            nxt = neighbors[idx]
            nxt_color = color.get(nxt, 0)
            if nxt_color == 1:
                cycle_keys = path[path_pos[nxt] :]
                canonical = _canonicalize_cycle(cycle_keys)
                if canonical in seen_cycles:
                    continue
                seen_cycles.add(canonical)
                cycle_pins = [pins_by_key[key] for key in canonical]
                if any("PIN006" in pin.ignore_codes for pin in cycle_pins):
                    continue
                anchor = cycle_pins[0]
                target = cycle_pins[1] if len(cycle_pins) > 1 else anchor
                chain = " -> ".join(pin.name for pin in [*cycle_pins, anchor])
                violations.append(
                    ContractViolation(
                        code="PIN006",
                        severity="error",
                        file=anchor.file,
                        lineno=anchor.lineno,
                        message=f"Circular fixture dependency detected: {chain}.",
                        provider_ref=_format_ref(target.file, target.lineno),
                        consumer_ref=_format_ref(anchor.file, anchor.lineno),
                        remediation=(
                            f"Break the fixture cycle '{chain}' or add '# pinout: ignore=PIN006'."
                        ),
                    )
                )
            elif nxt_color == 0:
                color[nxt] = 1
                path_pos[nxt] = len(path)
                path.append(nxt)
                stack.append((nxt, 0))


def _active_fixtures_for_scope(
    mod: ModuleIndex,
    class_name: str | None,
    ancestor_cfs: Sequence[ModuleIndex],
    plugin_mods: Sequence[ModuleIndex],
) -> dict[str, FixturePin]:
    """Return the active fixture pin per name using pytest's scope precedence."""
    active_by_name: dict[str, FixturePin] = {}

    def _register(source_mod: ModuleIndex, cls: str | None) -> None:
        for pin in reversed(source_mod.fixtures):
            if pin.class_name != cls:
                continue
            if pin.name not in active_by_name:
                active_by_name[pin.name] = pin

    if class_name is not None:
        _register(mod, class_name)
    _register(mod, None)
    for cf_mod in ancestor_cfs:
        _register(cf_mod, None)
    mod_resolved = mod.file.resolve()
    for plugin_mod in plugin_mods:
        if plugin_mod.file.resolve() == mod_resolved:
            continue
        _register(plugin_mod, None)
    return active_by_name


def check_cycles(graph: ProjectGraph) -> list[ContractViolation]:
    """Detect ``PIN006`` circular dependencies on raw edges and per active scope."""
    pins_by_key = _all_pins_by_key(graph)
    raw_adj: dict[_PinKey, set[_PinKey]] = {}
    edges_by_src: dict[_PinKey, list[BindingEdge]] = {}
    for edge in graph.edges:
        if edge.consumer.kind != "fixture" or edge.provider is None:
            continue
        src_key = _consumer_pin_key(edge.consumer)
        if src_key not in pins_by_key:
            continue
        dst_key = _pin_key(edge.provider)
        raw_adj.setdefault(src_key, set()).add(dst_key)
        edges_by_src.setdefault(src_key, []).append(edge)

    seen_cycles: set[tuple[_PinKey, ...]] = set()
    violations: list[ContractViolation] = []
    # Check raw resolved edges first to catch direct cycles, self-loops, and synthetic graphs.
    _find_cycles_in_adj(raw_adj, pins_by_key, seen_cycles, violations)

    root_resolved = graph.root.resolve()
    modules_by_path: dict[Path, ModuleIndex] = {
        path.resolve(): mod for path, mod in graph.modules.items()
    }
    for path in sorted(graph.modules, key=lambda p: p.as_posix()):
        mod = graph.modules[path]
        if not mod.fixtures and not mod.consumers:
            continue
        ancestor_cfs = _ancestor_conftests(mod.file, root_resolved, modules_by_path)
        plugin_mods = _iter_plugin_modules(mod, ancestor_cfs, root_resolved, modules_by_path)
        class_names = sorted(
            {p.class_name for p in mod.fixtures if p.class_name is not None}
            | {c.class_name for c in mod.consumers if c.class_name is not None}
        )
        scopes: list[str | None] = [None, *class_names]
        for class_name in scopes:
            active_by_name = _active_fixtures_for_scope(mod, class_name, ancestor_cfs, plugin_mods)
            scope_adj: dict[_PinKey, set[_PinKey]] = {}
            worklist: list[FixturePin] = list(active_by_name.values())
            visited_src: set[_PinKey] = set()
            while worklist:
                src_pin = worklist.pop()
                src_key = _pin_key(src_pin)
                if src_key in visited_src:
                    continue
                visited_src.add(src_key)
                for edge in edges_by_src.get(src_key, ()):
                    if edge.provider is None:
                        continue
                    if edge.param_name == src_pin.name:
                        # Preserve explicit super-shadowing target instead of remapping to self.
                        dst_pin = edge.provider
                    else:
                        dst_pin = active_by_name.get(edge.param_name, edge.provider)
                    dst_key = _pin_key(dst_pin)
                    if dst_key not in pins_by_key:
                        continue
                    scope_adj.setdefault(src_key, set()).add(dst_key)
                    if dst_key not in visited_src:
                        worklist.append(dst_pin)
            _find_cycles_in_adj(scope_adj, pins_by_key, seen_cycles, violations)

    return violations


def check_untyped_and_orphaned(
    graph: ProjectGraph,
    config: PinoutConfig,
    target_files: set[Path] | None = None,
) -> list[ContractViolation]:
    """Enforce ``PIN007`` fixture/test annotation hygiene and orphaned fixture detection."""
    violations: list[ContractViolation] = []
    resolved_targets = {p.resolve() for p in target_files} if target_files is not None else None

    direct_parametrize_params: set[tuple[Path, str | None, str, int, str]] = {
        (
            edge.consumer.file,
            edge.consumer.class_name,
            edge.consumer.name,
            edge.consumer.lineno,
            edge.param_name,
        )
        for edge in graph.edges
        if edge.resolution == "direct_parametrize"
    }

    referenced_keys: set[_PinKey] = set()
    if config.fail_on_unused:
        for edge in graph.edges:
            if edge.provider is not None:
                referenced_keys.add(_pin_key(edge.provider))
        for _override, ancestor in graph.shadow_pairs:
            referenced_keys.add(_pin_key(ancestor))

    for path in sorted(graph.modules):
        if resolved_targets is not None and path.resolve() not in resolved_targets:
            continue
        mod = graph.modules[path]

        for pin in mod.fixtures:
            if pin.is_builtin or pin.plugin_name is not None:
                continue
            if "PIN007" in pin.ignore_codes:
                continue

            if not pin.return_annotation:
                boundary = match_boundary(pin.file, graph.root, config)
                level: PolicyLevel = (
                    boundary.require_fixture_annotations
                    if boundary is not None and boundary.require_fixture_annotations is not None
                    else config.require_fixture_annotations
                )
                if level != "off":
                    violations.append(
                        ContractViolation(
                            code="PIN007",
                            severity="error" if level == "error" else "warning",
                            file=pin.file,
                            lineno=pin.lineno,
                            message=f"Fixture '{pin.name}' is missing a return type annotation.",
                            remediation=(
                                f"Add a return annotation to fixture '{pin.name}' "
                                "or add '# pinout: ignore=PIN007'."
                            ),
                        )
                    )

            if config.fail_on_unused and not pin.autouse and _pin_key(pin) not in referenced_keys:
                violations.append(
                    ContractViolation(
                        code="PIN007",
                        severity="error",
                        file=pin.file,
                        lineno=pin.lineno,
                        message=f"Fixture '{pin.name}' appears unused (orphaned).",
                        remediation=(
                            f"Remove unused fixture '{pin.name}', mark it autouse=True, "
                            "or add '# pinout: ignore=PIN007'."
                        ),
                    )
                )

        if config.require_test_param_annotations != "off":
            param_severity: Literal["error", "warning"] = (
                "error" if config.require_test_param_annotations == "error" else "warning"
            )
            for consumer in mod.consumers:
                if consumer.kind != "test" or "PIN007" in consumer.ignore_codes:
                    continue
                for param in consumer.params:
                    param_key = (
                        consumer.file,
                        consumer.class_name,
                        consumer.name,
                        consumer.lineno,
                        param.name,
                    )
                    if param_key in direct_parametrize_params or _is_direct_parametrize(
                        consumer, param.name
                    ):
                        continue
                    if not param.annotation:
                        violations.append(
                            ContractViolation(
                                code="PIN007",
                                severity=param_severity,
                                file=consumer.file,
                                lineno=consumer.lineno,
                                message=(
                                    f"Test '{consumer.qualname}' parameter '{param.name}' "
                                    "is missing a type annotation."
                                ),
                                remediation=(
                                    f"Add a type annotation for parameter '{param.name}' in "
                                    f"'{consumer.qualname}' or add '# pinout: ignore=PIN007'."
                                ),
                            )
                        )

    return violations


def audit_project(
    root: Path,
    config: PinoutConfig | None = None,
    paths: Sequence[Path] | None = None,
    fast: bool = False,
    type_checker: str | None = None,
) -> tuple[AuditResult, ProjectGraph]:
    """Index, resolve, and run all static fixture contract checks on ``root``."""
    start = time.perf_counter()
    root_resolved = root.resolve()
    cfg = load_config(root_resolved) if config is None else config
    manifests = get_all_manifest_fixtures(root_resolved)
    target_files: set[Path] | None = None
    if paths is not None:
        discovered = discover_files(root_resolved, cfg, paths=paths)
        target_files = set(discovered)
        effective_paths: list[Path] | None = (
            _expand_paths_with_ancestor_conftests(root_resolved, discovered) if discovered else []
        )
    else:
        effective_paths = None
    modules = index_project(root_resolved, cfg, paths=effective_paths)
    dynamic_edges = load_dynamic_edges(root_resolved)
    graph = resolve_graph(
        modules,
        manifests,
        root_resolved,
        cfg,
        extra_dynamic_edges=dynamic_edges,
    )

    violations: list[ContractViolation] = []
    violations.extend(check_shadowing(graph, cfg))

    pins_by_key = _all_pins_by_key(graph)
    seen_vis: set[tuple[Path, int, Path, int, str]] = set()
    seen_scope: set[tuple[_PinKey, _PinKey]] = set()
    for edge in graph.edges:
        provider = edge.provider
        if provider is None or edge.resolution in ("direct_parametrize", "unresolved"):
            continue

        if "PIN004" not in edge.consumer.ignore_codes and "PIN004" not in provider.ignore_codes:
            vis_key = (
                edge.consumer.file,
                edge.consumer.lineno,
                provider.file,
                provider.lineno,
                provider.name,
            )
            if vis_key not in seen_vis:
                vis_violation = check_visibility(
                    edge.consumer.file, provider, lineno=edge.consumer.lineno
                )
                if vis_violation is not None:
                    seen_vis.add(vis_key)
                    violations.append(vis_violation)

        if edge.consumer.kind == "fixture":
            consumer_pin = pins_by_key.get(_consumer_pin_key(edge.consumer))
            if (
                consumer_pin is not None
                and "PIN005" not in edge.consumer.ignore_codes
                and "PIN005" not in consumer_pin.ignore_codes
                and "PIN005" not in provider.ignore_codes
            ):
                scope_key = (_pin_key(consumer_pin), _pin_key(provider))
                if scope_key not in seen_scope:
                    scope_violation = check_scope_inversion(consumer_pin, provider)
                    if scope_violation is not None:
                        seen_scope.add(scope_key)
                        violations.append(scope_violation)

    violations.extend(check_cycles(graph))
    violations.extend(check_untyped_and_orphaned(graph, cfg, target_files=target_files))

    selected_backend = "fast-ast" if fast else (type_checker or cfg.type_checker)
    type_violations, backend_used, typecheck_seconds = check_type_contracts(
        graph, cfg, backend=selected_backend
    )
    violations.extend(type_violations)
    violations.sort(key=lambda v: (str(v.file), v.lineno, v.code, v.message))

    indexed_conftests = sum(1 for mod in modules.values() if mod.is_conftest)
    indexed_fixtures = sum(len(mod.fixtures) for mod in modules.values())
    indexed_tests = sum(
        1 for mod in modules.values() for consumer in mod.consumers if consumer.kind == "test"
    )
    total_seconds = time.perf_counter() - start
    return (
        AuditResult(
            violations=violations,
            indexed_conftests=indexed_conftests,
            indexed_fixtures=indexed_fixtures,
            indexed_tests=indexed_tests,
            backend_used=backend_used,
            typecheck_seconds=typecheck_seconds,
            total_seconds=total_seconds,
        ),
        graph,
    )


__all__ = [
    "AuditResult",
    "audit_project",
    "check_cycles",
    "check_scope_inversion",
    "check_shadowing",
    "check_untyped_and_orphaned",
    "check_visibility",
]
