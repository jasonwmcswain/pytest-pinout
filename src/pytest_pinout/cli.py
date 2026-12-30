"""Standalone command-line interface for pytest-pinout."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pytest_pinout import __version__
from pytest_pinout.auditor import audit_project
from pytest_pinout.config import load_config
from pytest_pinout.manifests import introspect_installed_plugins, write_plugin_manifests
from pytest_pinout.model import PinoutConfig
from pytest_pinout.reporters import (
    format_graph_json,
    format_graph_text,
    format_json,
    format_sarif,
    format_text,
)


def _add_common_project_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Project root directory (defaults to current working directory).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to a pyproject.toml configuration file.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser for the ``pinout`` CLI."""
    parser = argparse.ArgumentParser(
        prog="pinout",
        description="Static and runtime fixture contract verifier and DAG auditor for pytest.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"pytest-pinout {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser(
        "check",
        help="Run static fixture contract verification across a project.",
    )
    check_parser.add_argument(
        "paths",
        nargs="*",
        metavar="PATHS",
        help="Optional files or directories to audit relative to --root.",
    )
    check_parser.add_argument(
        "--fast",
        action="store_true",
        default=False,
        help="Use the pure-AST fast-ast type checker (overrides --type-checker).",
    )
    check_parser.add_argument(
        "--type-checker",
        choices=("auto", "pyright", "mypy", "fast-ast"),
        default=None,
        help="Override the configured static type checker backend.",
    )
    check_parser.add_argument(
        "--format",
        choices=("text", "json", "sarif"),
        default="text",
        help="Diagnostic output format (default: text).",
    )
    check_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write formatted diagnostics to a file instead of stdout.",
    )
    _add_common_project_args(check_parser)
    check_parser.add_argument(
        "--fail-on-warnings",
        action="store_true",
        default=False,
        help="Exit with code 1 when warnings are reported even if there are no errors.",
    )

    graph_parser = subparsers.add_parser(
        "graph",
        help="Render the resolved fixture dependency graph.",
    )
    graph_parser.add_argument(
        "target",
        nargs="?",
        default=None,
        metavar="TARGET",
        help="Optional file, path prefix, or pytest nodeid filter.",
    )
    _add_common_project_args(graph_parser)
    graph_parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Graph output format (default: text).",
    )

    manifests_parser = subparsers.add_parser(
        "init-manifests",
        help="Introspect installed pytest11 plugins and write a fixture manifest cache.",
    )
    manifests_parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Project root directory (defaults to current working directory).",
    )
    manifests_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (defaults to <root>/.pinout_cache/plugin_manifests.json).",
    )

    return parser


def _resolve_root_and_config(
    root: Path,
    config_path: Path | None,
) -> tuple[Path, PinoutConfig] | None:
    if not root.is_dir():
        print(f"error: project root directory does not exist: {root}", file=sys.stderr)
        return None
    if config_path is not None and not config_path.is_file():
        print(f"error: config file does not exist: {config_path}", file=sys.stderr)
        return None
    root_resolved = root.resolve()
    try:
        cfg = load_config(root_resolved, config_path)
    except (OSError, ValueError) as exc:
        print(f"error: failed to load configuration: {exc}", file=sys.stderr)
        return None
    return root_resolved, cfg


def _cmd_check(args: argparse.Namespace) -> int:
    loaded = _resolve_root_and_config(args.root, args.config)
    if loaded is None:
        return 2
    root_resolved, cfg = loaded
    paths = [Path(p) for p in args.paths] if args.paths else None

    try:
        result, _graph = audit_project(
            root_resolved,
            config=cfg,
            paths=paths,
            fast=bool(args.fast),
            type_checker=args.type_checker,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: audit failed: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        rendered = format_json(result, root_resolved)
    elif args.format == "sarif":
        rendered = format_sarif(result.violations, root_resolved)
    else:
        rendered = format_text(result, root_resolved)

    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: failed to write output file {args.output}: {exc}", file=sys.stderr)
            return 2
    else:
        print(rendered)

    errors = sum(1 for v in result.violations if v.severity == "error")
    warnings = sum(1 for v in result.violations if v.severity == "warning")
    if errors > 0 or (args.fail_on_warnings and warnings > 0):
        return 1
    return 0


def _cmd_graph(args: argparse.Namespace) -> int:
    loaded = _resolve_root_and_config(args.root, args.config)
    if loaded is None:
        return 2
    root_resolved, cfg = loaded

    try:
        _result, graph = audit_project(root_resolved, config=cfg, fast=True)
    except (OSError, ValueError) as exc:
        print(f"error: failed to build fixture graph: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(format_graph_json(graph, args.target, root_resolved))
    else:
        print(format_graph_text(graph, args.target, root_resolved))
    return 0


def _cmd_init_manifests(args: argparse.Namespace) -> int:
    if not args.root.is_dir():
        print(f"error: project root directory does not exist: {args.root}", file=sys.stderr)
        return 2
    output_path = (
        args.output
        if args.output is not None
        else args.root / ".pinout_cache" / "plugin_manifests.json"
    )
    try:
        fixtures = introspect_installed_plugins()
        written = write_plugin_manifests(output_path, fixtures)
    except OSError as exc:
        print(f"error: failed to write plugin manifests: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {len(fixtures)} plugin fixture manifests to {written}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``pinout`` command-line interface."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        return 2

    if args.command == "check":
        return _cmd_check(args)
    if args.command == "graph":
        return _cmd_graph(args)
    if args.command == "init-manifests":
        return _cmd_init_manifests(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


__all__ = ["build_parser", "main"]
