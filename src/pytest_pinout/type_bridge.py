"""Static type-contract bridge: stub synthesizer, pyright/mypy runners, and fast-ast matcher."""

from __future__ import annotations

import ast
import builtins
import importlib.util
import json
import keyword
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from pytest_pinout.manifests import MANIFEST_IMPORTS, is_bundled_plugin_fallback
from pytest_pinout.model import (
    BindingEdge,
    ContractViolation,
    FixturePin,
    ModuleIndex,
    PinoutConfig,
    ProjectGraph,
)

_PinKey = tuple[Path, str | None, str, int]

_UNWRAP_SINGLE_ARG_NAMES: frozenset[str] = frozenset(
    {"Generator", "Iterator", "AsyncGenerator", "AsyncIterator"}
)
_ASYNC_GEN_NAMES: frozenset[str] = frozenset({"AsyncGenerator", "AsyncIterator"})
_ANNOTATED_NAMES: frozenset[str] = frozenset({"Annotated"})
_COROUTINE_NAMES: frozenset[str] = frozenset({"Coroutine"})
_TYPE_CONSTRUCTORS: frozenset[str] = frozenset({"TypeVar", "ParamSpec", "TypeVarTuple", "NewType"})
_TYPE_ALIAS_AST = getattr(ast, "TypeAlias", None)
_SAFE_DECORATORS: frozenset[str] = frozenset(
    {
        "dataclass",
        "property",
        "classmethod",
        "staticmethod",
        "overload",
        "runtime_checkable",
        "abstractmethod",
        "final",
        "total_ordering",
    }
)
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset(
    {"Self", "Any", "Never", "NoReturn"}
)
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9_]+")

_STDLIB_TYPE_ALIASES: dict[str, str] = {
    "typing.Any": "Any",
    "typing_extensions.Any": "Any",
    "typing.List": "list",
    "builtins.list": "list",
    "typing.Dict": "dict",
    "builtins.dict": "dict",
    "typing.Set": "set",
    "builtins.set": "set",
    "typing.FrozenSet": "frozenset",
    "builtins.frozenset": "frozenset",
    "typing.Tuple": "tuple",
    "builtins.tuple": "tuple",
    "typing.Type": "type",
    "builtins.type": "type",
    "typing.Sequence": "Sequence",
    "collections.abc.Sequence": "Sequence",
    "typing.MutableSequence": "MutableSequence",
    "collections.abc.MutableSequence": "MutableSequence",
    "typing.Mapping": "Mapping",
    "collections.abc.Mapping": "Mapping",
    "typing.MutableMapping": "MutableMapping",
    "collections.abc.MutableMapping": "MutableMapping",
    "typing.AbstractSet": "AbstractSet",
    "collections.abc.Set": "AbstractSet",
    "typing.MutableSet": "MutableSet",
    "collections.abc.MutableSet": "MutableSet",
    "typing.Iterable": "Iterable",
    "collections.abc.Iterable": "Iterable",
    "typing.Collection": "Collection",
    "collections.abc.Collection": "Collection",
    "typing.Container": "Container",
    "collections.abc.Container": "Container",
    "typing.Reversible": "Reversible",
    "collections.abc.Reversible": "Reversible",
    "typing.Callable": "Callable",
    "collections.abc.Callable": "Callable",
    "typing.Union": "Union",
    "typing.Optional": "Optional",
    "typing.Literal": "Literal",
    "typing_extensions.Literal": "Literal",
    "typing.Annotated": "Annotated",
    "typing_extensions.Annotated": "Annotated",
    "typing.Protocol": "Protocol",
    "typing_extensions.Protocol": "Protocol",
    "typing.TypedDict": "TypedDict",
    "typing_extensions.TypedDict": "TypedDict",
    "builtins.int": "int",
    "builtins.float": "float",
    "builtins.complex": "complex",
    "builtins.bool": "bool",
    "builtins.str": "str",
    "builtins.bytes": "bytes",
    "builtins.object": "object",
    "types.NoneType": "None",
    "List": "list",
    "Dict": "dict",
    "Set": "set",
    "FrozenSet": "frozenset",
    "Tuple": "tuple",
    "Type": "type",
}

_CONTAINER_SUPERTYPES: dict[str, frozenset[str]] = {
    "list": frozenset(
        {"list", "MutableSequence", "Sequence", "Collection", "Iterable", "Container", "Reversible"}
    ),
    "MutableSequence": frozenset(
        {"MutableSequence", "Sequence", "Collection", "Iterable", "Container", "Reversible"}
    ),
    "Sequence": frozenset({"Sequence", "Collection", "Iterable", "Container", "Reversible"}),
    "tuple": frozenset({"tuple", "Sequence", "Collection", "Iterable", "Container", "Reversible"}),
    "dict": frozenset({"dict", "MutableMapping", "Mapping", "Collection", "Iterable", "Container"}),
    "MutableMapping": frozenset(
        {"MutableMapping", "Mapping", "Collection", "Iterable", "Container"}
    ),
    "Mapping": frozenset({"Mapping", "Collection", "Iterable", "Container"}),
    "set": frozenset({"set", "MutableSet", "AbstractSet", "Collection", "Iterable", "Container"}),
    "MutableSet": frozenset({"MutableSet", "AbstractSet", "Collection", "Iterable", "Container"}),
    "frozenset": frozenset({"frozenset", "AbstractSet", "Collection", "Iterable", "Container"}),
    "AbstractSet": frozenset({"AbstractSet", "Collection", "Iterable", "Container"}),
    "Collection": frozenset({"Collection", "Iterable", "Container"}),
    "Reversible": frozenset({"Reversible", "Iterable"}),
    "Iterable": frozenset({"Iterable"}),
    "Container": frozenset({"Container"}),
}

_COVARIANT_HEADS: frozenset[str] = frozenset(
    {"Sequence", "AbstractSet", "frozenset", "Collection", "Iterable", "Container", "Reversible"}
)
_NUMERIC_SUPERTYPES: dict[str, frozenset[str]] = {
    "bool": frozenset({"bool", "int", "float", "complex"}),
    "int": frozenset({"int", "float", "complex"}),
    "float": frozenset({"float", "complex"}),
    "complex": frozenset({"complex"}),
}

_CONTRACTS_PREAMBLE = [
    "_T = TypeVar('_T')",
    "",
    "",
    "class _Expect(Generic[_T]):",
    "    def accept(self, value: _T) -> None:",
    "        pass",
    "",
    "",
    "def _expect_of(sample: _T) -> _Expect[_T]:",
    "    raise NotImplementedError",
    "",
    "",
    "@overload",
    "def _unwrap(value: AsyncGenerator[_T, Any]) -> _T:",
    "    raise NotImplementedError",
    "",
    "",
    "@overload",
    "def _unwrap(value: Generator[_T, Any, Any]) -> _T:",
    "    raise NotImplementedError",
    "",
    "",
    "@overload",
    "def _unwrap(value: AsyncIterator[_T]) -> _T:",
    "    raise NotImplementedError",
    "",
    "",
    "@overload",
    "def _unwrap(value: Iterator[_T]) -> _T:",
    "    raise NotImplementedError",
    "",
    "",
    "@overload",
    "def _unwrap(value: Coroutine[Any, Any, _T]) -> _T:",
    "    raise NotImplementedError",
    "",
    "",
    "@overload",
    "def _unwrap(value: _T) -> _T:",
    "    raise NotImplementedError",
    "",
    "",
    "def _unwrap(value: Any) -> Any:",
    "    raise NotImplementedError",
]


def _pin_key(pin: FixturePin) -> _PinKey:
    return (pin.file, pin.class_name, pin.name, pin.lineno)


def _sanitize_identifier(raw: str) -> str:
    cleaned = _NON_ALNUM_RE.sub("_", raw).strip("_")
    if not cleaned:
        return "_item"
    if cleaned[0].isdigit() or keyword.iskeyword(cleaned):
        return f"_{cleaned}"
    return cleaned


def _dotted_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        if parent is None:
            return None
        return f"{parent}.{node.attr}"
    return None


def _leaf_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _parse_annotation_expr(ann: str) -> ast.expr | None:
    try:
        node = ast.parse(ann.strip(), mode="eval").body
    except SyntaxError:
        return None
    while isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            node = ast.parse(node.value.strip(), mode="eval").body
        except SyntaxError:
            return None
    return node


def _unwrap_annotated_node(node: ast.expr) -> ast.expr:
    current = node
    while isinstance(current, ast.Subscript) and _leaf_name(current.value) in _ANNOTATED_NAMES:
        if isinstance(current.slice, ast.Tuple) and current.slice.elts:
            current = current.slice.elts[0]
        else:
            break
    return current


def unwrap_annotation_str(ann: str | None) -> str | None:
    """Strip one Generator/Iterator/AsyncGenerator/AsyncIterator/Coroutine layer.

    Unwraps outer ``Annotated[...]`` metadata first and leaves plain types or
    ``None`` untouched.
    """
    if ann is None:
        return None
    stripped = ann.strip()
    if not stripped:
        return None

    node = _parse_annotation_expr(stripped)
    if node is None:
        return stripped

    node = _unwrap_annotated_node(node)
    if isinstance(node, ast.Subscript):
        head = _leaf_name(node.value)
        if head in _UNWRAP_SINGLE_ARG_NAMES:
            if isinstance(node.slice, ast.Tuple):
                if node.slice.elts:
                    return ast.unparse(node.slice.elts[0])
                return "Any"
            return ast.unparse(node.slice)
        if head in _COROUTINE_NAMES:
            if isinstance(node.slice, ast.Tuple) and len(node.slice.elts) >= 3:
                return ast.unparse(node.slice.elts[2])
            return "Any"
    elif isinstance(node, (ast.Name, ast.Attribute)):
        head = _leaf_name(node)
        if head in _UNWRAP_SINGLE_ARG_NAMES or head in _COROUTINE_NAMES:
            return "Any"
    return ast.unparse(node)


def _is_async_gen_annotation(ann: str | None) -> bool:
    if ann is None:
        return False
    node = _parse_annotation_expr(ann)
    if node is None:
        return False
    node = _unwrap_annotated_node(node)
    if isinstance(node, ast.Subscript):
        return _leaf_name(node.value) in _ASYNC_GEN_NAMES
    return _leaf_name(node) in _ASYNC_GEN_NAMES


def _is_async_non_generator(pin: FixturePin) -> bool:
    return (
        pin.is_async
        and not pin.is_generator
        and not _is_async_gen_annotation(pin.return_annotation)
    )


def _package_module_path(file_path: Path, root: Path) -> str | None:
    resolved_file = file_path.resolve()
    resolved_root = root.resolve()
    try:
        rel = resolved_file.relative_to(resolved_root)
    except ValueError:
        return None
    parts = list(rel.parts)
    if len(parts) < 2:
        return None
    module_parts = (
        parts[:-1] if resolved_file.stem == "__init__" else [*parts[:-1], resolved_file.stem]
    )
    if not module_parts:
        return None
    if not all(part.isidentifier() and not keyword.iskeyword(part) for part in module_parts):
        return None
    current = resolved_file.parent
    while current != resolved_root:
        if not (current / "__init__.py").is_file():
            return None
        current = current.parent
    return ".".join(module_parts)


def _collect_declared_names(mod: ModuleIndex) -> set[str]:
    names: set[str] = set(mod.local_classes)
    for snippet in (*mod.imports_source, *mod.type_checking_source):
        try:
            tree = ast.parse(snippet)
        except SyntaxError:
            continue
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    names.add(alias.asname or alias.name)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    names.add(alias.asname or alias.name.split(".", 1)[0])
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        names.add(target.id)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                names.add(stmt.target.id)
            elif _TYPE_ALIAS_AST is not None and isinstance(stmt, _TYPE_ALIAS_AST):
                names.add(stmt.name.id)
    return names


def _nearest_ancestor_conftest_stub(
    file_path: Path,
    root: Path,
    modules_by_path: dict[Path, ModuleIndex],
    stub_names: dict[Path, str],
    requested_name: str | None = None,
) -> str | None:
    resolved_file = file_path.resolve()
    resolved_root = root.resolve()
    current = (
        resolved_file.parent.parent if resolved_file.name == "conftest.py" else resolved_file.parent
    )
    nearest_stub: str | None = None
    in_root = resolved_file.is_relative_to(resolved_root)

    while True:
        candidate = (current / "conftest.py").resolve()
        if candidate != resolved_file and candidate in stub_names:
            if nearest_stub is None:
                nearest_stub = stub_names[candidate]
            if requested_name is None:
                return stub_names[candidate]
            mod = modules_by_path.get(candidate)
            if mod is not None and requested_name in _collect_declared_names(mod):
                return stub_names[candidate]
        if in_root and current == resolved_root:
            break
        if current == current.parent:
            break
        current = current.parent
    return nearest_stub


def _resolve_module_target(
    base_dir: Path,
    module_parts: list[str],
    root: Path,
    stub_names: dict[Path, str],
) -> str | None:
    candidate_py = base_dir.joinpath(*module_parts).with_suffix(".py").resolve()
    candidate_init = base_dir.joinpath(*module_parts, "__init__.py").resolve()
    for candidate in (candidate_py, candidate_init):
        pkg = _package_module_path(candidate, root)
        if pkg is not None:
            return pkg
        if candidate in stub_names:
            return stub_names[candidate]
    return None


def _format_import_aliases(aliases: list[ast.alias]) -> str:
    return ", ".join(
        f"{alias.name} as {alias.asname}" if alias.asname else alias.name for alias in aliases
    )


def _rewrite_import_from(
    stmt: ast.ImportFrom,
    mod_file: Path,
    root: Path,
    modules_by_path: dict[Path, ModuleIndex],
    stub_names: dict[Path, str],
) -> list[str]:
    if stmt.level == 0 and stmt.module == "__future__":
        return []

    if stmt.level == 0 and stmt.module == "conftest":
        grouped: dict[str, list[ast.alias]] = {}
        unresolved: list[ast.alias] = []
        for alias in stmt.names:
            lookup = None if alias.name == "*" else alias.name
            target = _nearest_ancestor_conftest_stub(
                mod_file, root, modules_by_path, stub_names, requested_name=lookup
            )
            if target is not None:
                grouped.setdefault(target, []).append(alias)
            else:
                unresolved.append(alias)
        lines = [
            f"from {target} import {_format_import_aliases(aliases)}"
            for target, aliases in grouped.items()
        ]
        if unresolved and not grouped:
            lines.append(ast.unparse(stmt))
        return lines

    if stmt.level >= 1:
        base_dir = mod_file.resolve().parent
        for _ in range(stmt.level - 1):
            base_dir = base_dir.parent
        if stmt.module:
            target = _resolve_module_target(base_dir, stmt.module.split("."), root, stub_names)
            if target is None:
                return []
            return [f"from {target} import {_format_import_aliases(stmt.names)}"]
        lines: list[str] = []
        for alias in stmt.names:
            if alias.name == "*":
                continue
            target = _resolve_module_target(base_dir, [alias.name], root, stub_names)
            if target is not None:
                bound = alias.asname or alias.name
                if "." in target:
                    parent_pkg, leaf = target.rsplit(".", 1)
                    lines.append(f"from {parent_pkg} import {leaf} as {bound}")
                else:
                    lines.append(f"import {target} as {bound}")
        return lines

    return [ast.unparse(stmt)]


def _extract_rhs_load_names(expr: ast.expr) -> set[str]:
    return {
        node.id
        for node in ast.walk(expr)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def _collect_import_bindings(stmt: ast.stmt) -> tuple[set[str], bool]:
    bound: set[str] = set()
    has_star = False
    if isinstance(stmt, ast.Import):
        for alias in stmt.names:
            bound.add(alias.asname or alias.name.split(".", 1)[0])
    elif isinstance(stmt, ast.ImportFrom):
        for alias in stmt.names:
            if alias.name == "*":
                has_star = True
            else:
                bound.add(alias.asname or alias.name)
    return bound, has_star


def _safe_decorator_lines(decorators: list[ast.expr]) -> list[str]:
    kept: list[str] = []
    for dec in decorators:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if _leaf_name(target) in _SAFE_DECORATORS:
            kept.append(f"@{ast.unparse(dec)}")
    return kept


def _render_function_stub(node: ast.FunctionDef | ast.AsyncFunctionDef, indent: str) -> list[str]:
    lines = [f"{indent}{dec}" for dec in _safe_decorator_lines(node.decorator_list)]
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    type_params = getattr(node, "type_params", ())
    tp_src = f"[{', '.join(ast.unparse(tp) for tp in type_params)}]" if type_params else ""
    args_src = ast.unparse(node.args)
    ret_src = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    lines.append(f"{indent}{prefix} {node.name}{tp_src}({args_src}){ret_src}: ...")
    return lines


def _is_class_kind(node: ast.ClassDef, target_names: set[str]) -> bool:
    return any(_leaf_name(base) in target_names for base in node.bases)


def _render_class_stub(node: ast.ClassDef, indent: str = "") -> list[str]:
    is_typed_dict = _is_class_kind(node, {"TypedDict"})
    is_enum = _is_class_kind(node, {"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"})

    lines = [f"{indent}{dec}" for dec in _safe_decorator_lines(node.decorator_list)]
    header_parts = [ast.unparse(base) for base in node.bases]
    header_parts.extend(
        f"{kw.arg}={ast.unparse(kw.value)}" if kw.arg else f"**{ast.unparse(kw.value)}"
        for kw in node.keywords
    )
    bases_src = f"({', '.join(header_parts)})" if header_parts else ""
    lines.append(f"{indent}class {node.name}{bases_src}:")

    body_indent = indent + "    "
    body_lines: list[str] = []
    for stmt in node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            ann_src = ast.unparse(stmt.annotation)
            if not is_typed_dict and stmt.value is not None:
                body_lines.append(f"{body_indent}{stmt.target.id}: {ann_src} = ...")
            else:
                body_lines.append(f"{body_indent}{stmt.target.id}: {ann_src}")
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if not isinstance(target, ast.Name):
                    continue
                if (
                    is_enum
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, (int, str, bytes, bool))
                ):
                    body_lines.append(f"{body_indent}{target.id} = {stmt.value.value!r}")
                else:
                    body_lines.append(f"{body_indent}{target.id} = ...")
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body_lines.extend(_render_function_stub(stmt, body_indent))
        elif isinstance(stmt, ast.ClassDef):
            body_lines.extend(_render_class_stub(stmt, body_indent))

    if not body_lines:
        body_lines.append(f"{body_indent}...")
    lines.extend(body_lines)
    return lines


def _extract_class_defs(mod: ModuleIndex) -> dict[str, ast.ClassDef]:
    if not mod.module_source:
        return {}
    try:
        tree = ast.parse(mod.module_source)
    except SyntaxError:
        return {}
    local_set = set(mod.local_classes)
    result: dict[str, ast.ClassDef] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name in local_set:
            result[stmt.name] = stmt
    return result


def _alias_target_name(stmt: ast.stmt) -> str | None:
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return stmt.targets[0].id
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return stmt.target.id
    if _TYPE_ALIAS_AST is not None and isinstance(stmt, _TYPE_ALIAS_AST):
        return stmt.name.id
    return None


def _is_type_constructor_assign(stmt: ast.stmt) -> bool:
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.Call)
    ):
        return _leaf_name(stmt.value.func) in _TYPE_CONSTRUCTORS
    return False


def _ensure_any_import(import_lines: list[str], body_lines: list[str]) -> None:
    combined = "\n".join([*import_lines, *body_lines])
    if not re.search(r"\bAny\b", combined):
        return
    for line in import_lines:
        if line.startswith("from typing import ") and ("Any" in line or "*" in line):
            return
    import_lines.insert(0, "from typing import Any")


def _render_module_stub(
    mod: ModuleIndex,
    root: Path,
    modules_by_path: dict[Path, ModuleIndex],
    stub_names: dict[Path, str],
    provider_stubs: list[tuple[str, FixturePin]],
    socket_stubs: list[tuple[str, str]],
) -> str:
    pkg_path = _package_module_path(mod.file, root)
    import_lines: list[str] = []
    seen_imports: set[str] = set()
    raw_alias_stmts: list[ast.stmt] = []
    known_names: set[str] = set(_BUILTIN_NAMES) | set(mod.local_classes)
    has_star_import = False

    def _add_import(line: str) -> None:
        if line and line not in seen_imports:
            seen_imports.add(line)
            import_lines.append(line)

    for snippet in (*mod.imports_source, *mod.type_checking_source):
        try:
            tree = ast.parse(snippet)
        except SyntaxError:
            continue
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                bound, _ = _collect_import_bindings(stmt)
                known_names.update(bound)
                _add_import(ast.unparse(stmt))
            elif isinstance(stmt, ast.ImportFrom):
                bound, star = _collect_import_bindings(stmt)
                known_names.update(bound)
                has_star_import = has_star_import or star
                for rewritten in _rewrite_import_from(
                    stmt, mod.file, root, modules_by_path, stub_names
                ):
                    _add_import(rewritten)
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)) or (
                _TYPE_ALIAS_AST is not None and isinstance(stmt, _TYPE_ALIAS_AST)
            ):
                target_name = _alias_target_name(stmt)
                if target_name is not None:
                    known_names.add(target_name)
                raw_alias_stmts.append(stmt)

    alias_lines: list[str] = []
    class_lines: list[str] = []
    reexported_names: set[str] = set()

    if pkg_path is not None:
        # Preserve nominal identity for package-importable classes and type constructors.
        for cls_name in mod.local_classes:
            _add_import(f"from {pkg_path} import {cls_name} as {cls_name}")
            reexported_names.add(cls_name)
        for stmt in raw_alias_stmts:
            target_name = _alias_target_name(stmt)
            if (
                target_name is not None
                and target_name.isidentifier()
                and target_name not in reexported_names
            ):
                _add_import(f"from {pkg_path} import {target_name} as {target_name}")
                reexported_names.add(target_name)
    else:
        for stmt in raw_alias_stmts:
            target_name = _alias_target_name(stmt)
            if target_name is None:
                continue
            if _is_type_constructor_assign(stmt):
                alias_lines.append(ast.unparse(stmt))
                continue
            rhs: ast.expr | None = None
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) or (
                _TYPE_ALIAS_AST is not None and isinstance(stmt, _TYPE_ALIAS_AST)
            ):
                rhs = stmt.value
            if rhs is None:
                continue
            free_names = _extract_rhs_load_names(rhs)
            if has_star_import or free_names.issubset(known_names):
                alias_lines.append(ast.unparse(stmt))
            else:
                alias_lines.append(f"{target_name}: Any")

        class_defs = _extract_class_defs(mod)
        for cls_name in mod.local_classes:
            if cls_name in class_defs:
                class_lines.extend(_render_class_stub(class_defs[cls_name]))
            else:
                bases = mod.class_bases.get(cls_name, ())
                bases_src = f"({', '.join(bases)})" if bases else ""
                class_lines.append(f"class {cls_name}{bases_src}: ...")

    def_lines: list[str] = []
    for stub_fn, pin in provider_stubs:
        ret_ann = pin.return_annotation or "Any"
        prefix = "async def" if _is_async_non_generator(pin) else "def"
        def_lines.append(f"{prefix} {stub_fn}() -> {ret_ann}: ...")

    for stub_fn, param_ann in socket_stubs:
        def_lines.append(f"def {stub_fn}(value: {param_ann}) -> None: ...")

    body_lines = [*alias_lines, *class_lines, *def_lines]
    _ensure_any_import(import_lines, body_lines)

    sections: list[str] = []
    if import_lines:
        sections.append("\n".join(import_lines))
    if alias_lines:
        sections.append("\n".join(alias_lines))
    if class_lines:
        sections.append("\n".join(class_lines))
    if def_lines:
        sections.append("\n".join(def_lines))
    if not sections:
        return ""
    return "\n\n".join(sections) + "\n"


def _module_exists(module_name: str) -> bool:
    top_name = module_name.split(".", 1)[0]
    if not top_name:
        return False
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _validate_import_line(import_line: str) -> bool:
    try:
        tree = ast.parse(import_line)
    except SyntaxError:
        return False
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if not _module_exists(alias.name):
                    return False
        elif isinstance(stmt, ast.ImportFrom) and stmt.module and not _module_exists(stmt.module):
            return False
    return True


def _resolve_manifest_annotation(pin: FixturePin) -> tuple[str, list[str]]:
    ann = pin.return_annotation
    if ann is None or not ann.strip():
        return "Any", ["from typing import Any"]

    node = _parse_annotation_expr(ann)
    if node is None:
        return "Any", ["from typing import Any"]

    imports = list(MANIFEST_IMPORTS.get(pin.name, ()))
    for imp in imports:
        if not _validate_import_line(imp):
            return "Any", ["from typing import Any"]

    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute):
            dotted = _dotted_name(sub)
            if dotted is None:
                continue
            parts = dotted.split(".")
            root_name = parts[0]
            if root_name in _BUILTIN_NAMES:
                continue
            if root_name == "pytest":
                if len(parts) >= 2 and not hasattr(pytest, parts[1]):
                    return "Any", ["from typing import Any"]
                if "import pytest" not in imports:
                    imports.append("import pytest")
            else:
                prefix = ".".join(parts[:-1])
                if not _module_exists(prefix):
                    return "Any", ["from typing import Any"]
                imp_line = f"import {prefix}"
                if imp_line not in imports:
                    imports.append(imp_line)
        elif (
            isinstance(sub, ast.Name)
            and sub.id == "Callable"
            and not any("Callable" in imp for imp in imports)
        ):
            imports.append("from collections.abc import Callable")

    return ann.strip(), imports


def _render_builtins_stub(builtin_stubs: list[tuple[str, FixturePin]]) -> str:
    import_lines: list[str] = ["from typing import Any"]
    seen_imports: set[str] = set(import_lines)
    def_lines: list[str] = []

    for stub_fn, pin in builtin_stubs:
        resolved_ann, extra_imports = _resolve_manifest_annotation(pin)
        for imp in extra_imports:
            if imp not in seen_imports:
                seen_imports.add(imp)
                import_lines.append(imp)
        prefix = "async def" if _is_async_non_generator(pin) else "def"
        def_lines.append(f"{prefix} {stub_fn}() -> {resolved_ann}: ...")

    if not def_lines:
        return "\n".join(import_lines) + "\n"
    return "\n".join(import_lines) + "\n\n" + "\n".join(def_lines) + "\n"


def _build_ancestor_consumer_counts(graph: ProjectGraph) -> dict[_PinKey, int]:
    consumers_by_pin: dict[_PinKey, set[tuple[Path, str, int]]] = {}
    for edge in graph.edges:
        if edge.provider is None:
            continue
        key = _pin_key(edge.provider)
        consumers_by_pin.setdefault(key, set()).add(
            (edge.consumer.file, edge.consumer.qualname, edge.consumer.lineno)
        )
    return {key: len(consumers) for key, consumers in consumers_by_pin.items()}


def _is_checked_binding(edge: BindingEdge) -> bool:
    if edge.provider is None or edge.param_annotation is None:
        return False
    if edge.provider.return_annotation is None:
        return False
    return "PIN001" not in edge.consumer.ignore_codes and "PIN001" not in edge.provider.ignore_codes


def _is_checked_liskov(override: FixturePin, ancestor: FixturePin) -> bool:
    if override.return_annotation is None or ancestor.return_annotation is None:
        return False
    if is_bundled_plugin_fallback(ancestor):
        return False
    if _pin_key(override) == _pin_key(ancestor):
        return False
    return "PIN003" not in override.ignore_codes and "PIN003" not in ancestor.ignore_codes


def _format_ref(file: Path, lineno: int) -> str:
    return f"{file}:{lineno}" if lineno > 0 else str(file)


def _format_liskov_message(
    override_name: str,
    override_ann: str | None,
    ancestor_ann: str | None,
    consumer_count: int,
    detail: str,
) -> str:
    override_disp = unwrap_annotation_str(override_ann) or override_ann or "Any"
    ancestor_disp = unwrap_annotation_str(ancestor_ann) or ancestor_ann or "Any"
    if consumer_count > 0:
        return (
            f"Fixture '{override_name}' override ({override_disp}) is incompatible with "
            f"ancestor ({ancestor_disp}); {consumer_count} consumer(s) depend on the ancestor "
            f"contract: {detail}"
        )
    return (
        f"Fixture '{override_name}' override ({override_disp}) is incompatible with "
        f"ancestor ({ancestor_disp}): {detail}"
    )


def synthesize_bridge(
    graph: ProjectGraph, cache_dir: Path
) -> tuple[Path, Path, dict[int, dict[str, Any]]]:
    """Synthesize collision-free `.pyi` stubs, `_pinout_contracts.py`, and `sourcemap.json`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stubs_dir = cache_dir / "stubs"
    if stubs_dir.exists():
        shutil.rmtree(stubs_dir)
    stubs_dir.mkdir(parents=True, exist_ok=True)

    sorted_paths = sorted(graph.modules, key=lambda p: p.as_posix())
    modules_by_path: dict[Path, ModuleIndex] = {
        path.resolve(): graph.modules[path] for path in sorted_paths
    }
    stub_names: dict[Path, str] = {}
    mod_aliases: dict[Path, str] = {}
    for idx, path in enumerate(sorted_paths):
        resolved = path.resolve()
        stub_names[resolved] = f"_pinout_m_{idx}_{_sanitize_identifier(path.stem)}"
        mod_aliases[resolved] = f"_m_{idx}"

    provider_fn_map: dict[_PinKey, tuple[str, str]] = {}
    per_mod_providers: dict[Path, list[tuple[str, FixturePin]]] = {
        p.resolve(): [] for p in sorted_paths
    }
    per_mod_sockets: dict[Path, list[tuple[str, str]]] = {p.resolve(): [] for p in sorted_paths}
    builtin_stubs: list[tuple[str, FixturePin]] = []

    def _register_provider(pin: FixturePin) -> tuple[str, str]:
        key = _pin_key(pin)
        if key in provider_fn_map:
            return provider_fn_map[key]
        resolved_file = pin.file.resolve()
        if (
            resolved_file in per_mod_providers
            and not pin.is_builtin
            and not str(pin.file).startswith("<")
        ):
            p_list = per_mod_providers[resolved_file]
            fn_name = f"_pinout_p_{len(p_list)}_{_sanitize_identifier(pin.name)}"
            p_list.append((fn_name, pin))
            entry = (mod_aliases[resolved_file], fn_name)
        else:
            fn_name = f"_pinout_b_{len(builtin_stubs)}_{_sanitize_identifier(pin.name)}"
            builtin_stubs.append((fn_name, pin))
            entry = ("_b", fn_name)
        provider_fn_map[key] = entry
        return entry

    checked_edges: list[tuple[str, str, str, str, BindingEdge]] = []
    for edge in graph.edges:
        if not _is_checked_binding(edge):
            continue
        provider = edge.provider
        param_ann = edge.param_annotation
        if provider is None or param_ann is None:
            continue
        consumer_file = edge.consumer.file.resolve()
        if consumer_file not in per_mod_sockets:
            continue
        prov_alias, prov_fn = _register_provider(provider)
        s_list = per_mod_sockets[consumer_file]
        sock_fn = f"_pinout_s_{len(s_list)}_{_sanitize_identifier(edge.param_name)}"
        s_list.append((sock_fn, param_ann))
        checked_edges.append((mod_aliases[consumer_file], sock_fn, prov_alias, prov_fn, edge))

    checked_liskov: list[tuple[str, str, str, str, FixturePin, FixturePin]] = []
    for override, ancestor in graph.shadow_pairs:
        if not _is_checked_liskov(override, ancestor):
            continue
        anc_alias, anc_fn = _register_provider(ancestor)
        ov_alias, ov_fn = _register_provider(override)
        checked_liskov.append((anc_alias, anc_fn, ov_alias, ov_fn, override, ancestor))

    # Emit builtins stub and per-module mirror stubs.
    (stubs_dir / "_pinout_builtins.pyi").write_text(
        _render_builtins_stub(builtin_stubs), encoding="utf-8"
    )
    for path in sorted_paths:
        resolved = path.resolve()
        stub_src = _render_module_stub(
            modules_by_path[resolved],
            graph.root,
            modules_by_path,
            stub_names,
            per_mod_providers[resolved],
            per_mod_sockets[resolved],
        )
        (stubs_dir / f"{stub_names[resolved]}.pyi").write_text(stub_src, encoding="utf-8")

    # Emit _pinout_contracts.py with real stub bodies and 1-indexed sourcemap.
    ancestor_counts = _build_ancestor_consumer_counts(graph)
    lines: list[str] = [
        "from __future__ import annotations",
        "",
        "from collections.abc import AsyncGenerator, AsyncIterator, Coroutine, Generator, Iterator",
        "from typing import Any, Generic, TypeVar, overload",
        "",
        "import _pinout_builtins as _b",
    ]
    for path in sorted_paths:
        resolved = path.resolve()
        lines.append(f"import {stub_names[resolved]} as {mod_aliases[resolved]}")
    lines.append("")
    lines.extend(_CONTRACTS_PREAMBLE)

    sourcemap: dict[int, dict[str, Any]] = {}
    for idx, (cons_alias, sock_fn, prov_alias, prov_fn, edge) in enumerate(checked_edges):
        provider = edge.provider
        if provider is None:
            continue
        lines.append("")
        lines.append("")
        lines.append(f"def _check_{idx}() -> None:")
        lines.append(f"    {cons_alias}.{sock_fn}(_unwrap({prov_alias}.{prov_fn}()))")
        sourcemap[len(lines)] = {
            "kind": "binding",
            "code": "PIN001",
            "consumer_file": str(edge.consumer.file),
            "consumer_lineno": edge.consumer.lineno,
            "consumer_qualname": edge.consumer.qualname,
            "param_name": edge.param_name,
            "param_annotation": edge.param_annotation,
            "provider_file": str(provider.file),
            "provider_lineno": provider.lineno,
            "provider_name": provider.name,
            "provider_annotation": provider.return_annotation,
            "provider_is_builtin": provider.is_builtin,
        }

    for idx, (anc_alias, anc_fn, ov_alias, ov_fn, override, ancestor) in enumerate(checked_liskov):
        lines.append("")
        lines.append("")
        lines.append(f"def _liskov_{idx}() -> None:")
        lines.append(
            f"    _expect_of(_unwrap({anc_alias}.{anc_fn}())).accept(_unwrap({ov_alias}.{ov_fn}()))"
        )
        sourcemap[len(lines)] = {
            "kind": "liskov",
            "code": "PIN003",
            "override_file": str(override.file),
            "override_lineno": override.lineno,
            "override_name": override.name,
            "override_annotation": override.return_annotation,
            "ancestor_file": str(ancestor.file),
            "ancestor_lineno": ancestor.lineno,
            "ancestor_name": ancestor.name,
            "ancestor_annotation": ancestor.return_annotation,
            "ancestor_consumer_count": ancestor_counts.get(_pin_key(ancestor), 0),
        }

    contracts_path = cache_dir / "_pinout_contracts.py"
    contracts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    sourcemap_path = cache_dir / "sourcemap.json"
    sourcemap_path.write_text(
        json.dumps({str(k): v for k, v in sourcemap.items()}, indent=2) + "\n",
        encoding="utf-8",
    )
    return contracts_path, sourcemap_path, sourcemap


def _resolve_diag_path(raw_file: str, cwd: Path) -> Path:
    path = Path(raw_file)
    return path.resolve() if path.is_absolute() else (cwd / path).resolve()


def _extra_paths(cache_dir: Path, root: Path) -> list[str]:
    paths = [str((cache_dir / "stubs").resolve()), str(root.resolve())]
    src_dir = (root / "src").resolve()
    if src_dir.is_dir():
        paths.append(str(src_dir))
    return paths


def run_pyright(contracts_path: Path, cache_dir: Path, root: Path) -> list[tuple[int, str]]:
    """Run pyright against `_pinout_contracts.py` and return 1-indexed `(line, message)` errors."""
    pyright_bin = shutil.which("pyright")
    if pyright_bin is None:
        raise FileNotFoundError("pyright executable not found on PATH")

    contracts_resolved = contracts_path.resolve()
    config_path = cache_dir / "pyrightconfig.json"
    pyright_cfg = {
        "include": [str(contracts_resolved)],
        "extraPaths": _extra_paths(cache_dir, root),
        "pythonVersion": f"{sys.version_info.major}.{sys.version_info.minor}",
        "typeCheckingMode": "basic",
        "reportMissingImports": "none",
        "reportMissingModuleSource": "none",
        "reportMissingTypeStubs": "none",
        "reportUnknownParameterType": "none",
        "reportUnknownVariableType": "none",
        "reportUnknownArgumentType": "none",
    }
    config_path.write_text(json.dumps(pyright_cfg, indent=2) + "\n", encoding="utf-8")

    proc = subprocess.run(  # noqa: S603
        [pyright_bin, "--project", str(config_path), "--outputjson"],
        cwd=str(cache_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 1):
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"pyright failed: {detail}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"pyright emitted invalid JSON: {exc}") from exc

    diagnostics: list[tuple[int, str]] = []
    for item in payload.get("generalDiagnostics", []):
        if not isinstance(item, dict) or item.get("severity") != "error":
            continue
        raw_file = item.get("file")
        if not isinstance(raw_file, str):
            continue
        if _resolve_diag_path(raw_file, cache_dir) != contracts_resolved:
            continue
        start = item.get("range", {}).get("start", {})
        line = start.get("line")
        if not isinstance(line, int):
            continue
        diagnostics.append((line + 1, str(item.get("message", "")).strip()))
    return diagnostics


def run_mypy(contracts_path: Path, cache_dir: Path, root: Path) -> list[tuple[int, str]]:
    """Run mypy against `_pinout_contracts.py` and return 1-indexed `(line, message)` errors."""
    mypy_bin = shutil.which("mypy")
    if mypy_bin is None:
        raise FileNotFoundError("mypy executable not found on PATH")

    contracts_resolved = contracts_path.resolve()
    env = dict(os.environ)
    mypy_paths = _extra_paths(cache_dir, root)
    existing = env.get("MYPYPATH")
    if existing:
        mypy_paths.append(existing)
    env["MYPYPATH"] = os.pathsep.join(mypy_paths)

    config_path = cache_dir / "mypy.ini"
    config_path.write_text(
        "[mypy]\nignore_missing_imports = True\nfollow_imports = silent\n",
        encoding="utf-8",
    )

    proc = subprocess.run(  # noqa: S603
        [
            mypy_bin,
            "--config-file",
            str(config_path),
            "--output=json",
            "--no-error-summary",
            "--ignore-missing-imports",
            "--follow-imports=silent",
            "--python-executable",
            sys.executable,
            "--cache-dir",
            str(cache_dir / "mypy_cache"),
            str(contracts_resolved),
        ],
        cwd=str(cache_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 1):
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"mypy failed: {detail}")

    diagnostics: list[tuple[int, str]] = []
    for raw_line in proc.stdout.splitlines():
        line_text = raw_line.strip()
        if not line_text:
            continue
        try:
            item = json.loads(line_text)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict) or item.get("severity") != "error":
            continue
        raw_file = item.get("file")
        lineno = item.get("line")
        if not isinstance(raw_file, str) or not isinstance(lineno, int):
            continue
        if _resolve_diag_path(raw_file, cache_dir) != contracts_resolved:
            continue
        diagnostics.append((lineno, str(item.get("message", "")).strip()))
    return diagnostics


@dataclass
class _FastTypeEnv:
    bases_map: dict[str, set[str]] = field(default_factory=dict)
    newtypes: dict[str, str] = field(default_factory=dict)
    protocols: dict[str, set[str]] = field(default_factory=dict)
    class_members: dict[str, set[str]] = field(default_factory=dict)
    typevars: set[str] = field(default_factory=set)

    def all_bases(self, name: str) -> set[str]:
        visited: set[str] = set()
        queue: deque[str] = deque([name])
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            for base in self.bases_map.get(cur, ()):
                if base not in visited:
                    queue.append(base)
        return visited

    def resolved_members(self, name: str) -> set[str]:
        members: set[str] = set()
        for cls_name in self.all_bases(name):
            members.update(self.class_members.get(cls_name, ()))
        return members

    def resolved_protocol_members(self, name: str) -> set[str]:
        members: set[str] = set()
        for cls_name in self.all_bases(name):
            if cls_name in self.protocols:
                members.update(self.protocols[cls_name])
        return members


def _normalize_base_str(raw: str) -> str | None:
    node = _parse_annotation_expr(raw)
    if node is None:
        return None
    while isinstance(node, ast.Subscript):
        node = node.value
    dotted = _dotted_name(node)
    if dotted is None:
        return None
    return _normalize_type_name(dotted)


def _normalize_type_name(name: str) -> str:
    return _STDLIB_TYPE_ALIASES.get(name, name)


def _short_name(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _extract_class_own_members(cls_node: ast.ClassDef) -> set[str]:
    members: set[str] = set()
    for stmt in cls_node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            members.add(stmt.target.id)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    members.add(target.id)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            members.add(stmt.name)
    return members


def _build_fast_env(graph: ProjectGraph) -> _FastTypeEnv:
    env = _FastTypeEnv()
    for mod in graph.modules.values():
        for cls_name, raw_bases in mod.class_bases.items():
            norm_bases = env.bases_map.setdefault(cls_name, set())
            for raw_base in raw_bases:
                norm = _normalize_base_str(raw_base)
                if norm is not None:
                    norm_bases.add(norm)
                    norm_bases.add(_short_name(norm))

        for snippet in (*mod.imports_source, *mod.type_checking_source):
            try:
                tree = ast.parse(snippet)
            except SyntaxError:
                continue
            for stmt in tree.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and isinstance(stmt.value, ast.Call)
                ):
                    callee = _leaf_name(stmt.value.func)
                    lhs = stmt.targets[0].id
                    if callee == "NewType" and len(stmt.value.args) >= 2:
                        env.newtypes[lhs] = ast.unparse(stmt.value.args[1])
                    elif callee in {"TypeVar", "ParamSpec", "TypeVarTuple"}:
                        env.typevars.add(lhs)

        if mod.module_source:
            try:
                tree = ast.parse(mod.module_source)
            except SyntaxError:
                continue
            for stmt in tree.body:
                if not isinstance(stmt, ast.ClassDef):
                    continue
                members = _extract_class_own_members(stmt)
                env.class_members[stmt.name] = members
                if _is_class_kind(stmt, {"Protocol"}):
                    env.protocols[stmt.name] = members
    return env


def _flatten_union(node: ast.expr) -> list[ast.expr]:
    node = _unwrap_annotated_node(node)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return [*_flatten_union(node.left), *_flatten_union(node.right)]
    if isinstance(node, ast.Subscript):
        head = _normalize_type_name(_dotted_name(node.value) or "")
        if head == "Union":
            elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            items: list[ast.expr] = []
            for elt in elts:
                items.extend(_flatten_union(elt))
            return items
        if head == "Optional":
            return [*_flatten_union(node.slice), ast.Constant(value=None)]
    return [node]


def _is_none_node(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant) and node.value is None:
        return True
    name = _dotted_name(node)
    return name is not None and _normalize_type_name(name) == "None"


def _names_match(prov_name: str, cons_name: str) -> bool:
    if prov_name == cons_name:
        return True
    if ("." in prov_name) != ("." in cons_name):
        return _short_name(prov_name) == _short_name(cons_name)
    return False


def _literal_values(node: ast.expr) -> list[object] | None:
    if not isinstance(node, ast.Subscript):
        return None
    head = _normalize_type_name(_dotted_name(node.value) or "")
    if head != "Literal":
        return None
    elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    values: list[object] = []
    for elt in elts:
        if isinstance(elt, ast.Constant):
            values.append(elt.value)
        else:
            return None
    return values


def _is_literal_assignable_to_name(val: object, target_name: str) -> bool:
    if val is None:
        return target_name == "None"
    if isinstance(val, bool):
        return target_name in _NUMERIC_SUPERTYPES["bool"]
    if isinstance(val, int):
        return target_name in _NUMERIC_SUPERTYPES["int"]
    if isinstance(val, float):
        return target_name in _NUMERIC_SUPERTYPES["float"]
    if isinstance(val, str):
        return target_name == "str"
    if isinstance(val, bytes):
        return target_name == "bytes"
    return True


def _is_callable_assignable(
    prov_node: ast.Subscript,
    cons_node: ast.Subscript,
    env: _FastTypeEnv,
    depth: int,
) -> bool:
    if not (
        isinstance(prov_node.slice, ast.Tuple)
        and len(prov_node.slice.elts) == 2
        and isinstance(cons_node.slice, ast.Tuple)
        and len(cons_node.slice.elts) == 2
    ):
        return True
    p_args, p_ret = prov_node.slice.elts
    c_args, c_ret = cons_node.slice.elts
    if not _is_node_assignable(p_ret, c_ret, env, depth + 1):
        return False
    if isinstance(p_args, ast.Constant) and p_args.value is Ellipsis:
        return True
    if isinstance(c_args, ast.Constant) and c_args.value is Ellipsis:
        return True
    if isinstance(p_args, ast.List) and isinstance(c_args, ast.List):
        if len(p_args.elts) != len(c_args.elts):
            return False
        return all(
            _is_node_assignable(ca, pa, env, depth + 1)
            for pa, ca in zip(p_args.elts, c_args.elts, strict=True)
        )
    return True


def _is_subscript_assignable(
    prov_node: ast.Subscript,
    cons_node: ast.Subscript,
    env: _FastTypeEnv,
    depth: int,
) -> bool:
    prov_head = _normalize_type_name(_dotted_name(prov_node.value) or "")
    cons_head = _normalize_type_name(_dotted_name(cons_node.value) or "")
    if not prov_head or not cons_head:
        return True
    if prov_head == "Callable" and cons_head == "Callable":
        return _is_callable_assignable(prov_node, cons_node, env, depth)

    supertypes = _CONTAINER_SUPERTYPES.get(prov_head)
    if supertypes is None:
        if _names_match(prov_head, cons_head):
            p_elts = (
                prov_node.slice.elts
                if isinstance(prov_node.slice, ast.Tuple)
                else [prov_node.slice]
            )
            c_elts = (
                cons_node.slice.elts
                if isinstance(cons_node.slice, ast.Tuple)
                else [cons_node.slice]
            )
            if len(p_elts) != len(c_elts):
                return False
            return all(
                _is_node_assignable(pa, ca, env, depth + 1)
                for pa, ca in zip(p_elts, c_elts, strict=True)
            )
        return _is_nominal_assignable(prov_head, cons_head, env, depth)

    if cons_head not in supertypes:
        return False

    p_elts = (
        list(prov_node.slice.elts) if isinstance(prov_node.slice, ast.Tuple) else [prov_node.slice]
    )
    c_elts = (
        list(cons_node.slice.elts) if isinstance(cons_node.slice, ast.Tuple) else [cons_node.slice]
    )

    if prov_head == "tuple" and cons_head == "tuple":
        p_var = (
            len(p_elts) == 2 and isinstance(p_elts[1], ast.Constant) and p_elts[1].value is Ellipsis
        )
        c_var = (
            len(c_elts) == 2 and isinstance(c_elts[1], ast.Constant) and c_elts[1].value is Ellipsis
        )
        if p_var and c_var:
            return _is_node_assignable(p_elts[0], c_elts[0], env, depth + 1)
        if not p_var and c_var:
            return all(_is_node_assignable(pe, c_elts[0], env, depth + 1) for pe in p_elts)
        if p_var and not c_var:
            return False
        return len(p_elts) == len(c_elts) and all(
            _is_node_assignable(pa, ca, env, depth + 1)
            for pa, ca in zip(p_elts, c_elts, strict=True)
        )

    if prov_head == "tuple" and cons_head in _COVARIANT_HEADS and len(c_elts) == 1:
        sample = (
            [p_elts[0]]
            if (
                len(p_elts) == 2
                and isinstance(p_elts[1], ast.Constant)
                and p_elts[1].value is Ellipsis
            )
            else p_elts
        )
        return all(_is_node_assignable(pe, c_elts[0], env, depth + 1) for pe in sample)

    if cons_head in {"dict", "Mapping", "MutableMapping"} and len(p_elts) == 2 and len(c_elts) == 2:
        key_ok = _is_invariant_match(p_elts[0], c_elts[0], env, depth + 1)
        val_ok = (
            _is_node_assignable(p_elts[1], c_elts[1], env, depth + 1)
            if cons_head == "Mapping"
            else _is_invariant_match(p_elts[1], c_elts[1], env, depth + 1)
        )
        return key_ok and val_ok

    if len(c_elts) == 1 and p_elts:
        if cons_head in _COVARIANT_HEADS:
            return _is_node_assignable(p_elts[0], c_elts[0], env, depth + 1)
        return _is_invariant_match(p_elts[0], c_elts[0], env, depth + 1)

    return True


def _is_invariant_match(
    prov_node: ast.expr, cons_node: ast.expr, env: _FastTypeEnv, depth: int
) -> bool:
    return _is_node_assignable(prov_node, cons_node, env, depth) and _is_node_assignable(
        cons_node, prov_node, env, depth
    )


def _is_nominal_assignable(prov_name: str, cons_name: str, env: _FastTypeEnv, depth: int) -> bool:
    if prov_name == "Any" or cons_name in {"Any", "object"}:
        return True
    if prov_name in env.typevars or cons_name in env.typevars:
        return True
    if _names_match(prov_name, cons_name):
        return True
    if prov_name == "None":
        return cons_name == "None"
    if cons_name == "None":
        return False

    if cons_name in _NUMERIC_SUPERTYPES.get(prov_name, frozenset()):
        return True
    if prov_name in _CONTAINER_SUPERTYPES and cons_name in _CONTAINER_SUPERTYPES[prov_name]:
        return True

    prov_short = _short_name(prov_name)
    cons_short = _short_name(cons_name)

    if prov_short in env.newtypes:
        base_node = _parse_annotation_expr(env.newtypes[prov_short])
        if base_node is not None:
            cons_node = _parse_annotation_expr(cons_name)
            if cons_node is not None and _is_node_assignable(base_node, cons_node, env, depth + 1):
                return True
        return False
    if cons_short in env.newtypes:
        return False

    prov_bases = env.all_bases(prov_short) | env.all_bases(prov_name)
    if cons_name in prov_bases or cons_short in prov_bases:
        return True

    if cons_short in env.protocols:
        required = env.resolved_protocol_members(cons_short)
        if prov_short in env.class_members:
            return required.issubset(env.resolved_members(prov_short))
        return not required

    return "TypedDict" in prov_bases and cons_name in {
        "Mapping",
        "Container",
        "Iterable",
        "Collection",
    }


def _is_node_assignable(
    prov_node: ast.expr, cons_node: ast.expr, env: _FastTypeEnv, depth: int = 0
) -> bool:
    if depth > 20:
        return True

    prov_arms = _flatten_union(prov_node)
    cons_arms = _flatten_union(cons_node)
    if len(prov_arms) > 1:
        return all(_is_node_assignable(p_arm, cons_node, env, depth + 1) for p_arm in prov_arms)
    if len(cons_arms) > 1:
        return any(_is_node_assignable(prov_arms[0], c_arm, env, depth + 1) for c_arm in cons_arms)

    prov = _unwrap_annotated_node(prov_arms[0])
    cons = _unwrap_annotated_node(cons_arms[0])

    if _is_none_node(prov) and _is_none_node(cons):
        return True

    prov_d = _dotted_name(prov)
    cons_d = _dotted_name(cons)
    prov_head = _normalize_type_name(prov_d) if prov_d else None
    cons_head = _normalize_type_name(cons_d) if cons_d else None
    if prov_head == "Any" or cons_head in {"Any", "object"}:
        return True
    if prov_head in env.typevars or cons_head in env.typevars:
        return True

    prov_lits = _literal_values(prov)
    cons_lits = _literal_values(cons)
    if prov_lits is not None:
        if cons_lits is not None:
            return all(
                any(type(val) is type(c) and val == c for c in cons_lits) for val in prov_lits
            )
        if cons_head is not None:
            return all(_is_literal_assignable_to_name(val, cons_head) for val in prov_lits)
        return True
    if cons_lits is not None:
        return False

    if isinstance(prov, ast.Subscript) and isinstance(cons, ast.Subscript):
        return _is_subscript_assignable(prov, cons, env, depth)

    if _is_none_node(prov):
        return _is_none_node(cons)
    if _is_none_node(cons):
        return False

    if isinstance(prov, ast.Subscript):
        p_sub_head = _normalize_type_name(_dotted_name(prov.value) or "")
        if cons_head is not None and p_sub_head:
            return _is_nominal_assignable(p_sub_head, cons_head, env, depth)
        return True

    if isinstance(cons, ast.Subscript):
        c_sub_head = _normalize_type_name(_dotted_name(cons.value) or "")
        if prov_head is not None and c_sub_head:
            return _is_nominal_assignable(prov_head, c_sub_head, env, depth)
        return True

    if prov_head is not None and cons_head is not None:
        return _is_nominal_assignable(prov_head, cons_head, env, depth)
    return True


def fast_ast_type_check(graph: ProjectGraph, config: PinoutConfig) -> list[ContractViolation]:
    """Check `PIN001` and `PIN003` using the pure-AST structural type matcher."""
    env = _build_fast_env(graph)
    ancestor_counts = _build_ancestor_consumer_counts(graph)
    violations: list[ContractViolation] = []

    for edge in graph.edges:
        if not _is_checked_binding(edge):
            continue
        provider = edge.provider
        param_ann = edge.param_annotation
        if provider is None or param_ann is None:
            continue
        prov_unwrapped = unwrap_annotation_str(provider.return_annotation)
        cons_unwrapped = unwrap_annotation_str(param_ann)
        if prov_unwrapped is None or cons_unwrapped is None:
            continue
        prov_node = _parse_annotation_expr(prov_unwrapped)
        cons_node = _parse_annotation_expr(cons_unwrapped)
        if prov_node is None or cons_node is None:
            continue
        if not _is_node_assignable(prov_node, cons_node, env):
            violations.append(
                ContractViolation(
                    code="PIN001",
                    severity="error",
                    file=edge.consumer.file,
                    lineno=edge.consumer.lineno,
                    message=(
                        f"Fixture '{provider.name}' provides '{prov_unwrapped}', "
                        f"incompatible with parameter '{edge.param_name}: {param_ann}'."
                    ),
                    provider_ref=_format_ref(provider.file, provider.lineno),
                    consumer_ref=_format_ref(edge.consumer.file, edge.consumer.lineno),
                    remediation=(
                        f"Update parameter '{edge.param_name}' in '{edge.consumer.qualname}' or "
                        f"fixture '{provider.name}' return annotation."
                    ),
                )
            )

    if config.enforce_liskov_overrides:
        for override, ancestor in graph.shadow_pairs:
            if not _is_checked_liskov(override, ancestor):
                continue
            ov_unwrapped = unwrap_annotation_str(override.return_annotation)
            anc_unwrapped = unwrap_annotation_str(ancestor.return_annotation)
            if ov_unwrapped is None or anc_unwrapped is None:
                continue
            ov_node = _parse_annotation_expr(ov_unwrapped)
            anc_node = _parse_annotation_expr(anc_unwrapped)
            if ov_node is None or anc_node is None:
                continue
            if not _is_node_assignable(ov_node, anc_node, env):
                count = ancestor_counts.get(_pin_key(ancestor), 0)
                violations.append(
                    ContractViolation(
                        code="PIN003",
                        severity="error",
                        file=override.file,
                        lineno=override.lineno,
                        message=_format_liskov_message(
                            override.name,
                            override.return_annotation,
                            ancestor.return_annotation,
                            count,
                            f"'{ov_unwrapped}' is not assignable to '{anc_unwrapped}'.",
                        ),
                        provider_ref=_format_ref(ancestor.file, ancestor.lineno),
                        remediation=(
                            f"Make fixture '{override.name}' return a subtype of "
                            f"'{anc_unwrapped}' or add '# pinout: ignore=PIN003'."
                        ),
                    )
                )
    return violations


def _map_diagnostics(
    diagnostics: list[tuple[int, str]],
    sourcemap: dict[int, dict[str, Any]],
    config: PinoutConfig,
) -> list[ContractViolation]:
    violations: list[ContractViolation] = []
    seen: set[tuple[str, Path, int, str | None]] = set()
    for lineno, detail in diagnostics:
        entry = sourcemap.get(lineno)
        if entry is None:
            continue
        kind = entry.get("kind")
        if kind == "binding":
            file_path = Path(str(entry["consumer_file"]))
            src_line = int(entry["consumer_lineno"])
            prov_ref = _format_ref(Path(str(entry["provider_file"])), int(entry["provider_lineno"]))
            dedup_key = ("PIN001", file_path, src_line, prov_ref)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            violations.append(
                ContractViolation(
                    code="PIN001",
                    severity="error",
                    file=file_path,
                    lineno=src_line,
                    message=(
                        f"Fixture '{entry['provider_name']}' is incompatible with parameter "
                        f"'{entry['param_name']}: {entry['param_annotation']}': {detail}"
                    ),
                    provider_ref=prov_ref,
                    consumer_ref=_format_ref(file_path, src_line),
                    remediation=(
                        f"Update parameter '{entry['param_name']}' in "
                        f"'{entry['consumer_qualname']}' or fixture '{entry['provider_name']}' "
                        f"return annotation."
                    ),
                )
            )
        elif kind == "liskov" and config.enforce_liskov_overrides:
            file_path = Path(str(entry["override_file"]))
            src_line = int(entry["override_lineno"])
            prov_ref = _format_ref(Path(str(entry["ancestor_file"])), int(entry["ancestor_lineno"]))
            dedup_key = ("PIN003", file_path, src_line, prov_ref)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            anc_ann = entry.get("ancestor_annotation")
            violations.append(
                ContractViolation(
                    code="PIN003",
                    severity="error",
                    file=file_path,
                    lineno=src_line,
                    message=_format_liskov_message(
                        str(entry["override_name"]),
                        entry.get("override_annotation"),
                        anc_ann,
                        int(entry.get("ancestor_consumer_count", 0)),
                        detail,
                    ),
                    provider_ref=prov_ref,
                    remediation=(
                        f"Make fixture '{entry['override_name']}' return a subtype of "
                        f"'{unwrap_annotation_str(anc_ann) or anc_ann or 'Any'}' or add "
                        f"'# pinout: ignore=PIN003'."
                    ),
                )
            )
    return violations


def _select_backend(requested: str) -> str:
    if requested == "auto":
        if shutil.which("pyright") is not None:
            return "pyright"
        if shutil.which("mypy") is not None:
            return "mypy"
        return "fast-ast"
    if requested in {"pyright", "mypy", "fast-ast"}:
        return requested
    raise ValueError(f"Unsupported type checker backend: {requested!r}")


def check_type_contracts(
    graph: ProjectGraph,
    config: PinoutConfig,
    backend: str | None = None,
) -> tuple[list[ContractViolation], str, float]:
    """Verify `PIN001` and `PIN003` using `pyright`, `mypy`, `fast-ast`, or `auto`."""
    selected = _select_backend(config.type_checker if backend is None else backend)
    start = time.perf_counter()

    if selected == "fast-ast":
        violations = fast_ast_type_check(graph, config)
    else:
        cache_dir = graph.root / ".pinout_cache"
        contracts_path, _sourcemap_path, sourcemap = synthesize_bridge(graph, cache_dir)
        diagnostics = (
            run_pyright(contracts_path, cache_dir, graph.root)
            if selected == "pyright"
            else run_mypy(contracts_path, cache_dir, graph.root)
        )
        violations = _map_diagnostics(diagnostics, sourcemap, config)

    elapsed = time.perf_counter() - start
    return violations, selected, elapsed


__all__ = [
    "check_type_contracts",
    "fast_ast_type_check",
    "run_mypy",
    "run_pyright",
    "synthesize_bridge",
    "unwrap_annotation_str",
]
