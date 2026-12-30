"""Exact 6-level pytest fixture resolver and shadow-chain builder."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pytest_pinout.model import (
    BindingEdge,
    ConsumerSocket,
    FixturePin,
    ModuleIndex,
    PinoutConfig,
    ProjectGraph,
    ResolutionKind,
)

_LOGGER = logging.getLogger(__name__)
_DYNAMIC_EDGES_REL_PATH = Path(".pinout_cache") / "dynamic_edges.json"
_PinKey = tuple[Path, str | None, str, int]
_ParametrizeState = Literal["none", "direct", "indirect"]


def _pin_key(pin: FixturePin) -> _PinKey:
    return (pin.file, pin.class_name, pin.name, pin.lineno)


def load_dynamic_edges(root: Path) -> dict[str, set[str]]:
    """Load persisted runtime ``request.getfixturevalue`` edges from cache JSON.

    Returns ``{}`` when the cache file is missing, unreadable, or corrupt.
    """
    cache_path = root / _DYNAMIC_EDGES_REL_PATH
    if not cache_path.is_file():
        return {}
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        _LOGGER.debug("Failed to read dynamic edges cache %s: %s", cache_path, exc)
        return {}

    if not isinstance(payload, dict):
        return {}

    result: dict[str, set[str]] = {}
    for nodeid, raw_names in payload.items():
        if not isinstance(nodeid, str) or not isinstance(raw_names, list):
            continue
        names = {name for name in raw_names if isinstance(name, str) and name}
        if names:
            result[nodeid] = names
    return result


def _normalize_nodeid(nodeid: str, root_resolved: Path) -> str:
    normalized = nodeid.replace("\\", "/")
    if "::" not in normalized:
        return normalized
    file_part, item_part = normalized.split("::", 1)
    bracket_idx = item_part.find("[")
    if bracket_idx != -1:
        item_part = item_part[:bracket_idx]

    file_path = Path(file_part)
    if file_path.is_absolute():
        try:
            file_part = file_path.resolve().relative_to(root_resolved).as_posix()
        except ValueError:
            file_part = file_path.as_posix()
    else:
        while file_part.startswith("./"):
            file_part = file_part[2:]
    return f"{file_part}::{item_part}"


def _build_dynamic_lookup(
    extra_dynamic_edges: dict[str, set[str]] | None, root_resolved: Path
) -> dict[str, set[str]]:
    if not extra_dynamic_edges:
        return {}
    lookup: dict[str, set[str]] = {}
    for nodeid, fixture_names in extra_dynamic_edges.items():
        key = _normalize_nodeid(nodeid, root_resolved)
        names = {name for name in fixture_names if name}
        if names:
            lookup.setdefault(key, set()).update(names)
    return lookup


def _consumer_dynamic_names(
    consumer: ConsumerSocket,
    dynamic_lookup: dict[str, set[str]],
    root_resolved: Path,
) -> tuple[str, ...]:
    ordered: list[str] = list(consumer.dynamic_fixtures)
    seen: set[str] = set(ordered)

    if dynamic_lookup:
        consumer_file = consumer.file.resolve()
        try:
            rel_path = consumer_file.relative_to(root_resolved).as_posix()
        except ValueError:
            rel_path = consumer_file.as_posix()

        candidate_keys = [f"{rel_path}::{consumer.qualname.replace('.', '::')}"]
        if consumer.kind == "fixture":
            leaf_name = consumer.qualname.rsplit(".", 1)[-1]
            if leaf_name != consumer.name:
                alias_item = (
                    f"{consumer.class_name}::{consumer.name}"
                    if consumer.class_name
                    else consumer.name
                )
                candidate_keys.append(f"{rel_path}::{alias_item}")

        matched: set[str] = set()
        for key in candidate_keys:
            matched.update(dynamic_lookup.get(key, ()))
        for name in sorted(matched):
            if name not in seen:
                seen.add(name)
                ordered.append(name)

    return tuple(ordered)


def _parametrize_state(consumer: ConsumerSocket, param_name: str) -> _ParametrizeState:
    for binding in reversed(consumer.parametrize):
        if param_name in binding.argnames:
            return "indirect" if binding.is_indirect(param_name) else "direct"
    return "none"


def _collect_ancestor_conftest_dirs(file_path: Path, root_resolved: Path) -> list[Path]:
    start = file_path.parent.resolve()
    if not start.is_relative_to(root_resolved):
        return [start]
    dirs: list[Path] = []
    current = start
    while True:
        dirs.append(current)
        if current == root_resolved:
            break
        current = current.parent
    return dirs


def _resolve_plugin_module(
    plugin_name: str,
    root_resolved: Path,
    caller_dir: Path,
    modules_by_path: dict[Path, ModuleIndex],
) -> ModuleIndex | None:
    parts = plugin_name.split(".")
    if not parts or not all(part.isidentifier() for part in parts):
        return None

    candidate_bases: list[Path] = []
    for base in (root_resolved, root_resolved / "src", caller_dir):
        resolved_base = base.resolve()
        if resolved_base not in candidate_bases:
            candidate_bases.append(resolved_base)

    for base in candidate_bases:
        module_file = base.joinpath(*parts).with_suffix(".py").resolve()
        mod = modules_by_path.get(module_file)
        if mod is not None:
            return mod
        package_init = base.joinpath(*parts, "__init__.py").resolve()
        mod = modules_by_path.get(package_init)
        if mod is not None:
            return mod
    return None


def _ancestor_conftests(
    file_path: Path,
    root_resolved: Path,
    modules_by_path: dict[Path, ModuleIndex],
) -> list[ModuleIndex]:
    file_resolved = file_path.resolve()
    conftests: list[ModuleIndex] = []
    for directory in _collect_ancestor_conftest_dirs(file_resolved, root_resolved):
        conftest_path = (directory / "conftest.py").resolve()
        if conftest_path == file_resolved:
            continue
        cf_mod = modules_by_path.get(conftest_path)
        if cf_mod is not None:
            conftests.append(cf_mod)
    return conftests


def _iter_plugin_modules(
    consumer_mod: ModuleIndex | None,
    ancestor_conftests: Sequence[ModuleIndex],
    root_resolved: Path,
    modules_by_path: dict[Path, ModuleIndex],
) -> list[ModuleIndex]:
    resolved_plugins: list[ModuleIndex] = []
    visited: set[Path] = set()
    sources: list[ModuleIndex] = []
    if consumer_mod is not None:
        sources.append(consumer_mod)
    sources.extend(ancestor_conftests)

    def _visit(declaring_mod: ModuleIndex) -> None:
        caller_dir = declaring_mod.file.parent.resolve()
        for plugin_name in declaring_mod.pytest_plugins:
            plugin_mod = _resolve_plugin_module(
                plugin_name, root_resolved, caller_dir, modules_by_path
            )
            if plugin_mod is None:
                continue
            plugin_key = plugin_mod.file.resolve()
            if plugin_key in visited:
                continue
            visited.add(plugin_key)
            resolved_plugins.append(plugin_mod)
            _visit(plugin_mod)

    for source in sources:
        _visit(source)
    return resolved_plugins


def _matching_pins(
    mod: ModuleIndex,
    name: str,
    class_name: str | None,
    skip_pin: FixturePin | None,
) -> list[FixturePin]:
    matches = [pin for pin in mod.fixtures if pin.class_name == class_name and pin.name == name]
    if (
        skip_pin is not None
        and mod.file.resolve() == skip_pin.file.resolve()
        and class_name == skip_pin.class_name
    ):
        skip_key = _pin_key(skip_pin)
        skip_idx = next((idx for idx, pin in enumerate(matches) if _pin_key(pin) == skip_key), None)
        if skip_idx is not None:
            matches = matches[:skip_idx]
    matches.reverse()
    return matches


def _collect_candidates(
    *,
    name: str,
    file_path: Path,
    class_name: str | None,
    consumer_mod: ModuleIndex | None,
    ancestor_conftests: Sequence[ModuleIndex],
    plugin_modules: Sequence[ModuleIndex],
    manifests: dict[str, FixturePin],
    skip_pin: FixturePin | None,
) -> list[tuple[FixturePin, ResolutionKind]]:
    candidates: list[tuple[FixturePin, ResolutionKind]] = []
    seen_keys: set[_PinKey] = set()
    skip_key = _pin_key(skip_pin) if skip_pin is not None else None
    file_resolved = file_path.resolve()

    def _add(pin: FixturePin, kind: ResolutionKind) -> None:
        key = _pin_key(pin)
        if key == skip_key or key in seen_keys:
            return
        seen_keys.add(key)
        candidates.append((pin, kind))

    if consumer_mod is not None:
        if class_name is not None:
            for pin in _matching_pins(consumer_mod, name, class_name, skip_pin):
                _add(pin, "class")
        for pin in _matching_pins(consumer_mod, name, None, skip_pin):
            _add(pin, "module")

    for cf_mod in ancestor_conftests:
        for pin in _matching_pins(cf_mod, name, None, skip_pin):
            _add(pin, "conftest")

    for plugin_mod in plugin_modules:
        if plugin_mod.file.resolve() == file_resolved:
            continue
        for pin in _matching_pins(plugin_mod, name, None, skip_pin):
            _add(pin, "plugin")

    manifest_pin = manifests.get(name)
    if manifest_pin is not None:
        manifest_kind: ResolutionKind = "builtin" if manifest_pin.is_builtin else "plugin"
        _add(manifest_pin, manifest_kind)

    return candidates


def _resolve_non_param_edge(
    *,
    consumer: ConsumerSocket,
    fixture_name: str,
    edge_kind: Literal["usefixtures", "dynamic_getfixturevalue"],
    consumer_mod: ModuleIndex | None,
    ancestor_conftests: Sequence[ModuleIndex],
    plugin_modules: Sequence[ModuleIndex],
    manifests: dict[str, FixturePin],
    skip_pin: FixturePin | None,
) -> BindingEdge:
    candidates = _collect_candidates(
        name=fixture_name,
        file_path=consumer.file,
        class_name=consumer.class_name,
        consumer_mod=consumer_mod,
        ancestor_conftests=ancestor_conftests,
        plugin_modules=plugin_modules,
        manifests=manifests,
        skip_pin=skip_pin,
    )
    if not candidates:
        return BindingEdge(
            consumer=consumer,
            param_name=fixture_name,
            param_annotation=None,
            provider=None,
            resolution="unresolved",
            shadow_chain=(),
        )
    provider = candidates[0][0]
    shadow_chain = tuple(pin for pin, _ in candidates[1:])
    return BindingEdge(
        consumer=consumer,
        param_name=fixture_name,
        param_annotation=None,
        provider=provider,
        resolution=edge_kind,
        shadow_chain=shadow_chain,
    )


def resolve_graph(
    modules: dict[Path, ModuleIndex],
    manifests: dict[str, FixturePin],
    root: Path,
    config: PinoutConfig,
    extra_dynamic_edges: dict[str, set[str]] | None = None,
) -> ProjectGraph:
    """Resolve all fixture bindings, shadow chains, and override pairs across ``modules``."""
    del config  # Reserved for resolver policy flags without altering public signature.
    root_resolved = root.resolve()
    modules_by_path: dict[Path, ModuleIndex] = {
        path.resolve(): mod for path, mod in modules.items()
    }
    dynamic_lookup = _build_dynamic_lookup(extra_dynamic_edges, root_resolved)

    fixtures_by_key: dict[_PinKey, FixturePin] = {}
    for path in sorted(modules):
        for pin in modules[path].fixtures:
            fixtures_by_key[_pin_key(pin)] = pin

    # Cache per-file conftest and pytest_plugins chains to avoid repeated directory walks.
    conftest_cache: dict[Path, list[ModuleIndex]] = {}
    plugin_cache: dict[Path, list[ModuleIndex]] = {}

    def _context_for(
        file_path: Path,
    ) -> tuple[ModuleIndex | None, list[ModuleIndex], list[ModuleIndex]]:
        resolved = file_path.resolve()
        mod = modules_by_path.get(resolved)
        if resolved not in conftest_cache:
            cf_list = _ancestor_conftests(resolved, root_resolved, modules_by_path)
            conftest_cache[resolved] = cf_list
            plugin_cache[resolved] = _iter_plugin_modules(
                mod, cf_list, root_resolved, modules_by_path
            )
        return mod, conftest_cache[resolved], plugin_cache[resolved]

    shadow_pairs: list[tuple[FixturePin, FixturePin]] = []
    seen_shadow_pairs: set[tuple[_PinKey, _PinKey]] = set()
    for path in sorted(modules):
        mod = modules[path]
        for pin in mod.fixtures:
            owner_mod, ancestor_cfs, plugin_mods = _context_for(pin.file)
            candidates = _collect_candidates(
                name=pin.name,
                file_path=pin.file,
                class_name=pin.class_name,
                consumer_mod=owner_mod,
                ancestor_conftests=ancestor_cfs,
                plugin_modules=plugin_mods,
                manifests=manifests,
                skip_pin=pin,
            )
            if candidates:
                ancestor = candidates[0][0]
                pair_key = (_pin_key(pin), _pin_key(ancestor))
                if pair_key not in seen_shadow_pairs:
                    seen_shadow_pairs.add(pair_key)
                    shadow_pairs.append((pin, ancestor))

    edges: list[BindingEdge] = []
    for path in sorted(modules):
        mod = modules[path]
        for consumer in mod.consumers:
            consumer_mod, ancestor_cfs, plugin_mods = _context_for(consumer.file)
            self_pin = (
                fixtures_by_key.get(
                    (consumer.file, consumer.class_name, consumer.name, consumer.lineno)
                )
                if consumer.kind == "fixture"
                else None
            )

            for param in consumer.params:
                skip_pin = (
                    self_pin if self_pin is not None and param.name == consumer.name else None
                )
                param_state = _parametrize_state(consumer, param.name)
                if param_state == "direct":
                    edges.append(
                        BindingEdge(
                            consumer=consumer,
                            param_name=param.name,
                            param_annotation=param.annotation,
                            provider=None,
                            resolution="direct_parametrize",
                            shadow_chain=(),
                        )
                    )
                    continue

                candidates = _collect_candidates(
                    name=param.name,
                    file_path=consumer.file,
                    class_name=consumer.class_name,
                    consumer_mod=consumer_mod,
                    ancestor_conftests=ancestor_cfs,
                    plugin_modules=plugin_mods,
                    manifests=manifests,
                    skip_pin=skip_pin,
                )
                if not candidates:
                    if skip_pin is not None:
                        self_resolution: ResolutionKind = (
                            "conftest"
                            if consumer_mod is not None and consumer_mod.is_conftest
                            else ("class" if skip_pin.class_name else "module")
                        )
                        edges.append(
                            BindingEdge(
                                consumer=consumer,
                                param_name=param.name,
                                param_annotation=param.annotation,
                                provider=skip_pin,
                                resolution=(
                                    "indirect_parametrize"
                                    if param_state == "indirect"
                                    else self_resolution
                                ),
                                shadow_chain=(),
                            )
                        )
                        continue
                    edges.append(
                        BindingEdge(
                            consumer=consumer,
                            param_name=param.name,
                            param_annotation=param.annotation,
                            provider=None,
                            resolution="unresolved",
                            shadow_chain=(),
                        )
                    )
                    continue

                provider, provider_resolution = candidates[0]
                shadow_chain = tuple(pin for pin, _ in candidates[1:])
                resolution: ResolutionKind = (
                    "indirect_parametrize" if param_state == "indirect" else provider_resolution
                )
                edges.append(
                    BindingEdge(
                        consumer=consumer,
                        param_name=param.name,
                        param_annotation=param.annotation,
                        provider=provider,
                        resolution=resolution,
                        shadow_chain=shadow_chain,
                    )
                )

            for fixture_name in consumer.usefixtures:
                skip_pin = (
                    self_pin if self_pin is not None and fixture_name == consumer.name else None
                )
                edges.append(
                    _resolve_non_param_edge(
                        consumer=consumer,
                        fixture_name=fixture_name,
                        edge_kind="usefixtures",
                        consumer_mod=consumer_mod,
                        ancestor_conftests=ancestor_cfs,
                        plugin_modules=plugin_mods,
                        manifests=manifests,
                        skip_pin=skip_pin,
                    )
                )

            for fixture_name in _consumer_dynamic_names(consumer, dynamic_lookup, root_resolved):
                skip_pin = (
                    self_pin if self_pin is not None and fixture_name == consumer.name else None
                )
                edges.append(
                    _resolve_non_param_edge(
                        consumer=consumer,
                        fixture_name=fixture_name,
                        edge_kind="dynamic_getfixturevalue",
                        consumer_mod=consumer_mod,
                        ancestor_conftests=ancestor_cfs,
                        plugin_modules=plugin_mods,
                        manifests=manifests,
                        skip_pin=skip_pin,
                    )
                )

    return ProjectGraph(
        root=root_resolved,
        modules=modules,
        edges=edges,
        shadow_pairs=shadow_pairs,
        plugin_fixtures=dict(manifests),
        fixtures_by_key=fixtures_by_key,
    )


__all__ = [
    "load_dynamic_edges",
    "resolve_graph",
]
