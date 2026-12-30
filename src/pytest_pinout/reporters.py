"""Text, JSON, SARIF v2.1.0, and dependency-graph reporters for pytest-pinout."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pytest_pinout import __version__
from pytest_pinout.auditor import AuditResult
from pytest_pinout.model import (
    BindingEdge,
    ConsumerSocket,
    ContractViolation,
    FixturePin,
    ProjectGraph,
)
from pytest_pinout.type_bridge import unwrap_annotation_str

_REPO_URL = "https://github.com/jasonwmcswain/pytest-pinout"
_SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"

RULE_METADATA: dict[str, dict[str, str]] = {
    "PIN001": {
        "title": "Type contract mismatch",
        "short_description": (
            "Fixture provider return type is incompatible with consumer expectation."
        ),
        "help_url": f"{_REPO_URL}#pin001-type-contract-mismatch",
    },
    "PIN002": {
        "title": "Accidental fixture shadowing",
        "short_description": (
            "Fixture overrides an ancestor fixture without an explicit override marker."
        ),
        "help_url": f"{_REPO_URL}#pin002-accidental-fixture-shadowing",
    },
    "PIN003": {
        "title": "Liskov override violation",
        "short_description": (
            "Overriding fixture type is not assignable to the ancestor fixture type."
        ),
        "help_url": f"{_REPO_URL}#pin003-liskov-override-violation",
    },
    "PIN004": {
        "title": "Visibility boundary breach",
        "short_description": (
            "Consumer uses a fixture outside its visibility boundary or marked deprecated."
        ),
        "help_url": f"{_REPO_URL}#pin004-visibility-boundary-breach",
    },
    "PIN005": {
        "title": "Static scope inversion",
        "short_description": "Wider-scoped fixture depends on a narrower-scoped fixture.",
        "help_url": f"{_REPO_URL}#pin005-static-scope-inversion",
    },
    "PIN006": {
        "title": "Circular fixture dependency",
        "short_description": "Cycle detected in the resolved fixture dependency graph.",
        "help_url": f"{_REPO_URL}#pin006-circular-fixture-dependency",
    },
    "PIN007": {
        "title": "Untyped or orphaned fixture",
        "short_description": (
            "Fixture or test parameter is missing a type annotation, or fixture appears unused."
        ),
        "help_url": f"{_REPO_URL}#pin007-untyped-or-orphaned-fixture",
    },
}


def _rel_path_str(path: Path, root: Path) -> str:
    raw = path.as_posix()
    if raw.startswith("<"):
        return raw
    root_resolved = root.resolve()
    candidate = path.resolve() if path.is_absolute() else (root_resolved / path).resolve()
    try:
        return candidate.relative_to(root_resolved).as_posix()
    except ValueError:
        return raw


def _parse_ref(ref: str) -> tuple[Path, int] | None:
    if "::" in ref or ref.startswith("<"):
        return None
    head, sep, tail = ref.rpartition(":")
    if not sep or not head or not tail.isdigit():
        return None
    lineno = int(tail)
    if lineno <= 0:
        return None
    return Path(head), lineno


def _format_ref_rel(ref: str, root: Path) -> str:
    parsed = _parse_ref(ref)
    if parsed is not None:
        return f"{_rel_path_str(parsed[0], root)}:{parsed[1]}"
    if "::" in ref:
        head, rest = ref.split("::", 1)
        if head and not head.startswith("<"):
            return f"{_rel_path_str(Path(head), root)}::{rest}"
    return ref


def _format_provider_loc(pin: FixturePin, root: Path) -> str:
    rel = _rel_path_str(pin.file, root)
    if rel.startswith("<") or pin.lineno <= 0:
        return rel
    return f"{rel}:{pin.lineno}"


def format_text(result: AuditResult, root: Path) -> str:
    """Format an :class:`AuditResult` as human-readable terminal diagnostics."""
    lines: list[str] = [
        f"Indexed {result.indexed_conftests} conftest.py files, "
        f"{result.indexed_fixtures} fixtures, "
        f"{result.indexed_tests} test functions "
        f"({result.backend_used}: {result.typecheck_seconds:.2f}s)"
    ]

    for v in result.violations:
        meta = RULE_METADATA.get(v.code)
        title = meta["title"] if meta is not None else "Contract violation"
        is_override_rule = v.code in ("PIN002", "PIN003")
        primary_label = "Override" if is_override_rule else "Consumer"
        secondary_label = "Ancestor" if is_override_rule else "Provider"

        lines.append("")
        lines.append(f"{v.code} [{v.severity}] {title}")
        if v.consumer_ref:
            consumer_display = _format_ref_rel(v.consumer_ref, root)
        elif v.lineno > 0:
            consumer_display = f"{_rel_path_str(v.file, root)}:{v.lineno}"
        else:
            consumer_display = _rel_path_str(v.file, root)
        lines.append(f"  {primary_label:<11}: {consumer_display}")
        if v.provider_ref:
            lines.append(f"  {secondary_label:<11}: {_format_ref_rel(v.provider_ref, root)}")
        lines.append(f"  {'Detail':<11}: {v.message}")
        if v.remediation:
            lines.append(f"  Remediation: {v.remediation}")

    errors = sum(1 for v in result.violations if v.severity == "error")
    warnings = sum(1 for v in result.violations if v.severity == "warning")
    error_word = "error" if errors == 1 else "errors"
    warning_word = "warning" if warnings == 1 else "warnings"
    test_word = "test" if result.indexed_tests == 1 else "tests"

    lines.append("")
    lines.append(
        f"Found {errors} {error_word}, {warnings} {warning_word} "
        f"across {result.indexed_tests} {test_word} ({result.total_seconds:.2f}s)."
    )
    return "\n".join(lines)


def format_json(result: AuditResult, root: Path) -> str:
    """Format an :class:`AuditResult` as schema-versioned JSON."""
    errors = sum(1 for v in result.violations if v.severity == "error")
    warnings = sum(1 for v in result.violations if v.severity == "warning")
    payload: dict[str, Any] = {
        "schema_version": 1,
        "tool": "pytest-pinout",
        "version": __version__,
        "summary": {
            "errors": errors,
            "warnings": warnings,
            "total_violations": len(result.violations),
            "indexed_conftests": result.indexed_conftests,
            "indexed_fixtures": result.indexed_fixtures,
            "indexed_tests": result.indexed_tests,
            "backend_used": result.backend_used,
            "typecheck_seconds": round(result.typecheck_seconds, 6),
            "total_seconds": round(result.total_seconds, 6),
        },
        "violations": [
            {
                "code": v.code,
                "severity": v.severity,
                "file": _rel_path_str(v.file, root),
                "lineno": v.lineno,
                "message": v.message,
                "provider_ref": _format_ref_rel(v.provider_ref, root) if v.provider_ref else None,
                "consumer_ref": _format_ref_rel(v.consumer_ref, root) if v.consumer_ref else None,
                "remediation": v.remediation,
            }
            for v in result.violations
        ],
    }
    return json.dumps(payload, indent=2)


def format_sarif(violations: Sequence[ContractViolation], root: Path) -> str:
    """Format contract violations as a SARIF v2.1.0 JSON document."""
    rules: list[dict[str, Any]] = [
        {
            "id": code,
            "name": meta["title"],
            "shortDescription": {"text": meta["short_description"]},
            "helpUri": meta["help_url"],
            "defaultConfiguration": {"level": "warning" if code == "PIN007" else "error"},
        }
        for code, meta in sorted(RULE_METADATA.items())
    ]

    results: list[dict[str, Any]] = []
    for v in violations:
        entry: dict[str, Any] = {
            "ruleId": v.code,
            "level": "error" if v.severity == "error" else "warning",
            "message": {"text": v.message},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": _rel_path_str(v.file, root)},
                        "region": {"startLine": max(v.lineno, 1)},
                    }
                }
            ],
        }
        if v.provider_ref:
            parsed_prov = _parse_ref(v.provider_ref)
            if parsed_prov is not None:
                prov_file, prov_line = parsed_prov
                prov_uri = _rel_path_str(prov_file, root)
                entry["relatedLocations"] = [
                    {
                        "id": 1,
                        "message": {"text": f"Provider/ancestor at {prov_uri}:{prov_line}"},
                        "physicalLocation": {
                            "artifactLocation": {"uri": prov_uri},
                            "region": {"startLine": max(prov_line, 1)},
                        },
                    }
                ]
        results.append(entry)

    sarif: dict[str, Any] = {
        "$schema": _SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "pytest-pinout",
                        "version": __version__,
                        "informationUri": _REPO_URL,
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, indent=2)


def _matches_target(consumer: ConsumerSocket, target: str, root: Path) -> bool:
    norm_target = target.replace("\\", "/").strip()
    if norm_target.startswith("./"):
        norm_target = norm_target[2:]
    if not norm_target:
        return True

    rel_file = _rel_path_str(consumer.file, root)
    nodeid = f"{rel_file}::{consumer.qualname}"
    colon_symbol = (
        f"{consumer.class_name}::{consumer.name}" if consumer.class_name else consumer.name
    )
    colon_nodeid = f"{rel_file}::{colon_symbol}"

    if "::" in norm_target:
        path_part, symbol_part = norm_target.split("::", 1)
        norm_path_part = _rel_path_str(Path(path_part), root)
        path_matches = rel_file in (path_part, norm_path_part) or rel_file.endswith(f"/{path_part}")
        symbol_matches = symbol_part in {
            consumer.qualname,
            consumer.name,
            colon_symbol,
            consumer.qualname.replace(".", "::"),
        }
        return path_matches and symbol_matches

    norm_abs = _rel_path_str(Path(norm_target), root)
    prefix = norm_target.rstrip("/")
    return (
        rel_file in (norm_target, norm_abs)
        or (bool(prefix) and rel_file.startswith(prefix + "/"))
        or norm_target == colon_nodeid
        or norm_target in nodeid
    )


def _group_consumer_edges(
    graph: ProjectGraph,
    target: str | None,
    root: Path,
) -> list[tuple[ConsumerSocket, list[BindingEdge]]]:
    grouped: dict[
        tuple[Path, int, str, str | None, str],
        tuple[ConsumerSocket, list[BindingEdge]],
    ] = {}
    for edge in graph.edges:
        c = edge.consumer
        if target and not _matches_target(c, target, root):
            continue
        key = (c.file, c.lineno, c.qualname, c.class_name, c.name)
        if key not in grouped:
            grouped[key] = (c, [])
        grouped[key][1].append(edge)

    return sorted(
        grouped.values(),
        key=lambda item: (_rel_path_str(item[0].file, root), item[0].lineno, item[0].qualname),
    )


def format_graph_text(graph: ProjectGraph, target: str | None, root: Path) -> str:
    """Render the resolved fixture dependency graph as readable text."""
    groups = _group_consumer_edges(graph, target, root)
    if not groups:
        if target:
            return f"No consumers found matching '{target}'."
        return "No consumers found in project graph."

    lines: list[str] = []
    for idx, (consumer, edges) in enumerate(groups):
        if idx > 0:
            lines.append("")
        rel_file = _rel_path_str(consumer.file, root)
        lines.append(f"{rel_file}::{consumer.qualname} ({consumer.kind}, line {consumer.lineno})")
        for edge in edges:
            param_part = (
                f"{edge.param_name}: {edge.param_annotation}"
                if edge.param_annotation
                else edge.param_name
            )
            if edge.provider is None:
                lines.append(f"  {param_part} [{edge.resolution}]")
                continue
            prov_loc = _format_provider_loc(edge.provider, root)
            unwrapped = unwrap_annotation_str(edge.provider.return_annotation)
            type_part = f" -> {unwrapped}" if unwrapped else ""
            lines.append(f"  {param_part} [{edge.resolution}] <- {prov_loc}{type_part}")
            for anc in edge.shadow_chain:
                anc_loc = _format_provider_loc(anc, root)
                anc_unwrapped = unwrap_annotation_str(anc.return_annotation)
                anc_type = f" -> {anc_unwrapped}" if anc_unwrapped else ""
                lines.append(f"    shadows {anc_loc}{anc_type}")
    return "\n".join(lines)


def format_graph_json(graph: ProjectGraph, target: str | None, root: Path) -> str:
    """Render the resolved fixture dependency graph as schema-versioned JSON."""
    groups = _group_consumer_edges(graph, target, root)
    consumers_payload: list[dict[str, Any]] = []
    for consumer, edges in groups:
        rel_file = _rel_path_str(consumer.file, root)
        edges_payload: list[dict[str, Any]] = []
        for edge in edges:
            provider_payload: dict[str, Any] | None = None
            if edge.provider is not None:
                provider_payload = {
                    "name": edge.provider.name,
                    "file": _rel_path_str(edge.provider.file, root),
                    "lineno": edge.provider.lineno,
                    "scope": edge.provider.scope,
                    "return_annotation": edge.provider.return_annotation,
                    "unwrapped_return_type": unwrap_annotation_str(edge.provider.return_annotation),
                }
            edges_payload.append(
                {
                    "param": edge.param_name,
                    "param_annotation": edge.param_annotation,
                    "resolution": edge.resolution,
                    "provider": provider_payload,
                    "shadowed_ancestors": [
                        {
                            "name": anc.name,
                            "file": _rel_path_str(anc.file, root),
                            "lineno": anc.lineno,
                            "return_annotation": anc.return_annotation,
                            "unwrapped_return_type": unwrap_annotation_str(anc.return_annotation),
                        }
                        for anc in edge.shadow_chain
                    ],
                }
            )
        consumers_payload.append(
            {
                "nodeid": f"{rel_file}::{consumer.qualname}",
                "file": rel_file,
                "lineno": consumer.lineno,
                "name": consumer.name,
                "qualname": consumer.qualname,
                "kind": consumer.kind,
                "edges": edges_payload,
            }
        )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "tool": "pytest-pinout",
        "version": __version__,
        "target": target,
        "consumers": consumers_payload,
    }
    return json.dumps(payload, indent=2)


__all__ = [
    "RULE_METADATA",
    "format_graph_json",
    "format_graph_text",
    "format_json",
    "format_sarif",
    "format_text",
]
