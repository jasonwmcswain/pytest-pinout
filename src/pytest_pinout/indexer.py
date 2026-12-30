"""AST and comment-directive fixture/consumer indexer for pytest-pinout."""

from __future__ import annotations

import ast
import fnmatch
import io
import os
import re
import tokenize
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from pytest_pinout.config import match_boundary
from pytest_pinout.model import (
    ConsumerSocket,
    FixturePin,
    ModuleIndex,
    ParametrizeBinding,
    ParamSpec,
    PinoutConfig,
    ScopeName,
    Visibility,
)

_VALID_SCOPES: frozenset[str] = frozenset({"function", "class", "module", "package", "session"})
_VALID_VISIBILITIES: frozenset[str] = frozenset({"public", "subtree", "local", "deprecated"})
_TYPE_CONSTRUCTORS: frozenset[str] = frozenset({"TypeVar", "ParamSpec", "TypeVarTuple", "NewType"})
_TYPE_ALIAS_NAMES: frozenset[str] = frozenset(
    {"TypeAlias", "typing.TypeAlias", "typing_extensions.TypeAlias"}
)
_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".pinout_cache",
        ".venv",
        "venv",
        ".git",
        ".worktrees",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "node_modules",
    }
)
_DIRECTIVE_RE = re.compile(r"^\s*#?\s*pinout\s*:\s*(.+)$", re.IGNORECASE)
_CODE_TOKEN_RE = re.compile(r"^[A-Za-z]+\d+$")
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_TYPE_ALIAS_AST = getattr(ast, "TypeAlias", None)
_TRACKED_BARE_NAMES: frozenset[str] = frozenset(
    {
        "fixture",
        "yield_fixture",
        "pytest",
        "pytest_asyncio",
        "pytest_pinout",
        "pinout",
        "mock",
        "hypothesis",
        "unittest",
    }
)


@dataclass
class _ImportContext:
    pytest_modules: set[str] = field(default_factory=set)
    fixture_names: set[str] = field(default_factory=set)
    pinout_modules: set[str] = field(default_factory=set)
    pinout_overrides: set[str] = field(default_factory=set)
    pinout_visibilities: set[str] = field(default_factory=set)
    pinout_deprecated: set[str] = field(default_factory=set)
    mock_modules: set[str] = field(default_factory=set)
    patch_names: set[str] = field(default_factory=set)
    hypothesis_modules: set[str] = field(default_factory=set)
    given_names: set[str] = field(default_factory=set)
    unittest_modules: set[str] = field(default_factory=set)
    testcase_names: set[str] = field(default_factory=set)
    shadowed_names: set[str] = field(default_factory=set)

    def is_pytest_module(self, name: str) -> bool:
        if name in self.pytest_modules:
            return True
        return name in {"pytest", "pytest_asyncio"} and name not in self.shadowed_names

    def is_pinout_module(self, name: str) -> bool:
        if name in self.pinout_modules:
            return True
        return name in {"pytest_pinout", "pinout"} and name not in self.shadowed_names

    def is_mock_module(self, name: str) -> bool:
        if name in self.mock_modules:
            return True
        return name in {"mock", "unittest.mock"} and name not in self.shadowed_names

    def is_hypothesis_module(self, name: str) -> bool:
        if name in self.hypothesis_modules:
            return True
        return name == "hypothesis" and name not in self.shadowed_names

    def is_unittest_module(self, name: str) -> bool:
        if name in self.unittest_modules:
            return True
        return name == "unittest" and name not in self.shadowed_names

    def is_fixture_bare_name(self, name: str) -> bool:
        if name in self.fixture_names:
            return True
        return name in {"fixture", "yield_fixture"} and name not in self.shadowed_names


@dataclass(frozen=True)
class _FixtureSpec:
    name: str
    scope: ScopeName
    dynamic_scope: bool
    autouse: bool
    has_params: bool


@dataclass(frozen=True)
class _TokenIndex:
    tokens: list[tokenize.TokenInfo]
    comment_lines: dict[int, list[str]]
    comment_only_lines: set[int]


def parse_pinout_directives(comments: list[str]) -> tuple[bool, Visibility | None, frozenset[str]]:
    """Parse ``# pinout: ...`` directives from comment strings.

    Returns ``(explicit_override, visibility, ignore_codes)``.
    """
    explicit_override = False
    visibility: Visibility | None = None
    ignore_codes: set[str] = set()

    for comment in comments:
        match = _DIRECTIVE_RE.match(comment)
        if match is None:
            continue
        payload = match.group(1).split("#", 1)[0].strip()
        if not payload:
            continue

        in_ignore = False
        for raw_token in re.split(r"[,;\s]+", payload):
            if not raw_token:
                continue
            lower = raw_token.lower()
            if lower == "override":
                explicit_override = True
                in_ignore = False
            elif lower == "deprecated":
                visibility = "deprecated"
                in_ignore = False
            elif lower.startswith("visibility="):
                level = lower.split("=", 1)[1]
                if level in _VALID_VISIBILITIES:
                    visibility = cast(Visibility, level)
                in_ignore = False
            elif lower.startswith("ignore="):
                code = raw_token.split("=", 1)[1].strip()
                if code:
                    ignore_codes.add(code.upper())
                in_ignore = True
            elif in_ignore and _CODE_TOKEN_RE.match(raw_token):
                ignore_codes.add(raw_token.upper())
            else:
                in_ignore = False

    return explicit_override, visibility, frozenset(ignore_codes)


def _dotted_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        if parent is None:
            return None
        return f"{parent}.{node.attr}"
    return None


def _unparse(node: ast.expr | None) -> str | None:
    if node is None:
        return None
    return ast.unparse(node)


def _iter_module_statements(stmts: Sequence[ast.stmt]) -> list[ast.stmt]:
    """Flatten module-level control blocks while skipping function/class bodies."""
    result: list[ast.stmt] = []
    stack: list[ast.stmt] = list(reversed(stmts))
    while stack:
        stmt = stack.pop()
        result.append(stmt)
        if isinstance(stmt, ast.If):
            stack.extend(reversed(stmt.orelse))
            stack.extend(reversed(stmt.body))
        elif isinstance(stmt, ast.Try):
            stack.extend(reversed(stmt.finalbody))
            stack.extend(reversed(stmt.orelse))
            for handler in reversed(stmt.handlers):
                stack.extend(reversed(handler.body))
            stack.extend(reversed(stmt.body))
    return result


def _collect_import_context(tree: ast.Module) -> _ImportContext:
    ctx = _ImportContext()
    for stmt in _iter_module_statements(tree.body):
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound = alias.asname or alias.name
                if alias.name in {"pytest", "pytest_asyncio"}:
                    ctx.pytest_modules.add(bound)
                elif alias.name == "pytest_pinout":
                    ctx.pinout_modules.add(bound)
                elif alias.name in {"mock", "unittest.mock"}:
                    ctx.mock_modules.add(bound)
                    if alias.asname is None and alias.name == "unittest.mock":
                        ctx.unittest_modules.add("unittest")
                elif alias.name == "hypothesis":
                    ctx.hypothesis_modules.add(bound)
                elif alias.name == "unittest":
                    ctx.unittest_modules.add(bound)
                elif alias.asname is not None:
                    ctx.shadowed_names.add(alias.asname)
        elif isinstance(stmt, ast.ImportFrom):
            module = stmt.module or ""
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                if stmt.level == 0 and module in {"pytest", "pytest_asyncio"}:
                    if alias.name in {"fixture", "yield_fixture"}:
                        ctx.fixture_names.add(bound)
                elif stmt.level == 0 and module == "pytest_pinout":
                    if alias.name == "override":
                        ctx.pinout_overrides.add(bound)
                    elif alias.name == "visibility":
                        ctx.pinout_visibilities.add(bound)
                    elif alias.name == "deprecated":
                        ctx.pinout_deprecated.add(bound)
                elif stmt.level == 0 and module == "unittest" and alias.name == "mock":
                    ctx.mock_modules.add(bound)
                elif (
                    stmt.level == 0
                    and module in {"unittest.mock", "mock"}
                    and alias.name == "patch"
                ):
                    ctx.patch_names.add(bound)
                elif stmt.level == 0 and module == "hypothesis" and alias.name == "given":
                    ctx.given_names.add(bound)
                elif (
                    stmt.level == 0
                    and module in {"unittest", "unittest.case"}
                    and alias.name == "TestCase"
                ):
                    ctx.testcase_names.add(bound)
                elif bound in _TRACKED_BARE_NAMES:
                    ctx.shadowed_names.add(bound)
        elif (
            isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and stmt.name in _TRACKED_BARE_NAMES
        ):
            ctx.shadowed_names.add(stmt.name)
    return ctx


def _build_token_index(source: str) -> _TokenIndex:
    tokens: list[tokenize.TokenInfo] = []
    comment_lines: dict[int, list[str]] = {}
    code_lines: set[int] = set()
    ignored_types = {
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENCODING,
        tokenize.ENDMARKER,
    }
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            tokens.append(tok)
            if tok.type == tokenize.COMMENT:
                comment_lines.setdefault(tok.start[0], []).append(tok.string)
            elif tok.type not in ignored_types:
                code_lines.add(tok.start[0])
                code_lines.add(tok.end[0])
    except (tokenize.TokenError, IndentationError):
        return _TokenIndex(tokens=[], comment_lines={}, comment_only_lines=set())

    comment_only_lines = {line for line in comment_lines if line not in code_lines}
    return _TokenIndex(
        tokens=tokens,
        comment_lines=comment_lines,
        comment_only_lines=comment_only_lines,
    )


def _find_header_colon_line(
    tok_idx: _TokenIndex, node: ast.FunctionDef | ast.AsyncFunctionDef
) -> int:
    depth = 0
    started = False
    for tok in tok_idx.tokens:
        if not started:
            if tok.start >= (node.lineno, node.col_offset):
                started = True
            else:
                continue
        if tok.string in {"(", "[", "{"}:
            depth += 1
        elif tok.string in {")", "]", "}"}:
            depth = max(0, depth - 1)
        elif tok.string == ":" and depth == 0:
            return tok.start[0]
    return node.lineno


def _collect_node_comments(
    tok_idx: _TokenIndex, node: ast.FunctionDef | ast.AsyncFunctionDef
) -> list[str]:
    start_line = node.decorator_list[0].lineno if node.decorator_list else node.lineno
    end_line = _find_header_colon_line(tok_idx, node)

    above = start_line
    while (above - 1) in tok_idx.comment_only_lines:
        above -= 1

    comments: list[str] = []
    for lineno in range(above, end_line + 1):
        comments.extend(tok_idx.comment_lines.get(lineno, ()))
    return comments


def _parse_fixture_decorator(
    decorator: ast.expr, ctx: _ImportContext, func_name: str
) -> _FixtureSpec | None:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    dotted = _dotted_name(target)
    if dotted is None:
        return None

    is_fixture = False
    if "." in dotted:
        mod_name, attr = dotted.rsplit(".", 1)
        if attr in {"fixture", "yield_fixture"} and ctx.is_pytest_module(mod_name):
            is_fixture = True
    elif ctx.is_fixture_bare_name(dotted):
        is_fixture = True

    if not is_fixture:
        return None

    name = func_name
    scope: ScopeName = "function"
    dynamic_scope = False
    autouse = False
    has_params = False

    if isinstance(decorator, ast.Call):
        for kw in decorator.keywords:
            if kw.arg == "name":
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    name = kw.value.value
            elif kw.arg == "scope":
                if (
                    isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                    and kw.value.value in _VALID_SCOPES
                ):
                    scope = cast(ScopeName, kw.value.value)
                else:
                    dynamic_scope = True
            elif kw.arg == "autouse":
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
                    autouse = kw.value.value
            elif kw.arg == "params" and not (
                isinstance(kw.value, ast.Constant) and kw.value.value is None
            ):
                has_params = True

    return _FixtureSpec(
        name=name,
        scope=scope,
        dynamic_scope=dynamic_scope,
        autouse=autouse,
        has_params=has_params,
    )


def _parse_pinout_decorators(
    decorators: Sequence[ast.expr], ctx: _ImportContext
) -> tuple[bool, Visibility | None]:
    explicit_override = False
    visibility: Visibility | None = None

    for dec in decorators:
        if isinstance(dec, ast.Call):
            dotted = _dotted_name(dec.func)
            if dotted is None:
                continue
            is_vis = dotted in ctx.pinout_visibilities
            if not is_vis and "." in dotted:
                mod_name, attr = dotted.rsplit(".", 1)
                is_vis = attr == "visibility" and ctx.is_pinout_module(mod_name)
            if not is_vis:
                continue
            val_node: ast.expr | None = dec.args[0] if dec.args else None
            if val_node is None:
                for kw in dec.keywords:
                    if kw.arg == "level":
                        val_node = kw.value
                        break
            if (
                isinstance(val_node, ast.Constant)
                and isinstance(val_node.value, str)
                and val_node.value in _VALID_VISIBILITIES
            ):
                visibility = cast(Visibility, val_node.value)
            continue

        dotted = _dotted_name(dec)
        if dotted is None:
            continue
        if dotted in ctx.pinout_overrides:
            explicit_override = True
        elif dotted in ctx.pinout_deprecated:
            visibility = "deprecated"
        elif "." in dotted:
            mod_name, attr = dotted.rsplit(".", 1)
            if ctx.is_pinout_module(mod_name):
                if attr == "override":
                    explicit_override = True
                elif attr == "deprecated":
                    visibility = "deprecated"

    return explicit_override, visibility


def _is_generator_body(body: Sequence[ast.stmt]) -> bool:
    stack: list[ast.AST] = list(body)
    while stack:
        current = stack.pop()
        if isinstance(current, (ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(current, _SCOPE_NODES):
            continue
        stack.extend(ast.iter_child_nodes(current))
    return False


def _is_staticmethod(decorators: Sequence[ast.expr]) -> bool:
    return any(_dotted_name(dec) == "staticmethod" for dec in decorators)


def _classify_patch_decorator(decorator: ast.expr, ctx: _ImportContext) -> int:
    """Return 1 if decorator injects a positional mock argument, else 0."""
    if not isinstance(decorator, ast.Call):
        return 0
    dotted = _dotted_name(decorator.func)
    if dotted is None:
        return 0

    kind: str | None = None
    if dotted in ctx.patch_names:
        kind = "patch"
    elif dotted.endswith(".object") and dotted.rsplit(".", 1)[0] in ctx.patch_names:
        kind = "patch.object"
    elif dotted.endswith(".dict") and dotted.rsplit(".", 1)[0] in ctx.patch_names:
        return 0
    elif "." in dotted:
        parts = dotted.rsplit(".", 1)
        if parts[1] == "patch" and ctx.is_mock_module(parts[0]):
            kind = "patch"
        elif parts[1] == "object" and "." in parts[0]:
            sub_mod, sub_attr = parts[0].rsplit(".", 1)
            if sub_attr == "patch" and ctx.is_mock_module(sub_mod):
                kind = "patch.object"
        elif parts[1] == "dict" and "." in parts[0]:
            sub_mod, sub_attr = parts[0].rsplit(".", 1)
            if sub_attr == "patch" and ctx.is_mock_module(sub_mod):
                return 0

    if kind is None:
        return 0
    if any(kw.arg == "new" for kw in decorator.keywords):
        return 0
    if kind == "patch" and len(decorator.args) >= 2:
        return 0
    if kind == "patch.object" and len(decorator.args) >= 3:
        return 0
    return 1


def _extract_given_stripping(
    decorators: Sequence[ast.expr], ctx: _ImportContext
) -> tuple[int, set[str]]:
    pos_count = 0
    kw_names: set[str] = set()
    for dec in decorators:
        if not isinstance(dec, ast.Call):
            continue
        dotted = _dotted_name(dec.func)
        if dotted is None:
            continue
        is_given = dotted in ctx.given_names
        if not is_given and "." in dotted:
            mod_name, attr = dotted.rsplit(".", 1)
            is_given = attr == "given" and ctx.is_hypothesis_module(mod_name)
        if not is_given:
            continue
        pos_count += len(dec.args)
        for kw in dec.keywords:
            if kw.arg is not None:
                kw_names.add(kw.arg)
    return pos_count, kw_names


def _extract_params(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    ctx: _ImportContext,
    *,
    in_class: bool,
) -> tuple[ParamSpec, ...]:
    positional_args = list(node.args.posonlyargs) + list(node.args.args)
    default_offset = len(positional_args) - len(node.args.defaults)
    positional: list[tuple[ast.arg, ast.expr | None]] = []
    for idx, arg in enumerate(positional_args):
        default_node = node.args.defaults[idx - default_offset] if idx >= default_offset else None
        positional.append((arg, default_node))

    kwonly: list[tuple[ast.arg, ast.expr | None]] = list(
        zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
    )

    if in_class and not _is_staticmethod(node.decorator_list) and positional:
        positional.pop(0)

    patch_count = sum(_classify_patch_decorator(dec, ctx) for dec in node.decorator_list)
    given_pos_count, given_kw_names = _extract_given_stripping(node.decorator_list, ctx)

    if given_kw_names:
        positional = [(arg, d) for arg, d in positional if arg.arg not in given_kw_names]
        kwonly = [(arg, d) for arg, d in kwonly if arg.arg not in given_kw_names]

    leading_strip = patch_count + given_pos_count
    if leading_strip > 0:
        positional = positional[leading_strip:]

    specs: list[ParamSpec] = []
    for arg, default_node in positional + kwonly:
        specs.append(
            ParamSpec(
                name=arg.arg,
                annotation=_unparse(arg.annotation),
                default=_unparse(default_node),
                has_default=default_node is not None,
            )
        )
    return tuple(specs)


def _is_pytest_mark_call(node: ast.expr, attr: str, ctx: _ImportContext) -> ast.Call | None:
    if not isinstance(node, ast.Call):
        return None
    dotted = _dotted_name(node.func)
    if dotted is None or dotted.count(".") < 2:
        return None
    mod_name, mark_attr, leaf = dotted.rsplit(".", 2)
    if mark_attr == "mark" and leaf == attr and ctx.is_pytest_module(mod_name):
        return node
    return None


def _extract_string_sequence(node: ast.expr) -> tuple[str, ...]:
    if isinstance(node, (ast.List, ast.Tuple)):
        return tuple(
            elt.value
            for elt in node.elts
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
        )
    return ()


def _parse_parametrize_call(call: ast.Call) -> ParametrizeBinding | None:
    argnames_node: ast.expr | None = call.args[0] if call.args else None
    indirect_node: ast.expr | None = call.args[2] if len(call.args) >= 3 else None

    for kw in call.keywords:
        if kw.arg == "argnames":
            argnames_node = kw.value
        elif kw.arg == "indirect":
            indirect_node = kw.value

    if argnames_node is None:
        return None

    if isinstance(argnames_node, ast.Constant) and isinstance(argnames_node.value, str):
        argnames = tuple(part.strip() for part in argnames_node.value.split(",") if part.strip())
    else:
        argnames = _extract_string_sequence(argnames_node)

    if not argnames:
        return None

    indirect: bool | tuple[str, ...] = False
    if indirect_node is not None:
        if isinstance(indirect_node, ast.Constant) and isinstance(indirect_node.value, bool):
            indirect = indirect_node.value
        elif isinstance(indirect_node, (ast.List, ast.Tuple)):
            indirect = _extract_string_sequence(indirect_node)

    return ParametrizeBinding(argnames=argnames, indirect=indirect)


def _extract_marks(
    exprs: Sequence[ast.expr], ctx: _ImportContext
) -> tuple[list[ParametrizeBinding], list[str]]:
    parametrize: list[ParametrizeBinding] = []
    usefixtures: list[str] = []
    for expr in exprs:
        param_call = _is_pytest_mark_call(expr, "parametrize", ctx)
        if param_call is not None:
            binding = _parse_parametrize_call(param_call)
            if binding is not None:
                parametrize.append(binding)
            continue
        use_call = _is_pytest_mark_call(expr, "usefixtures", ctx)
        if use_call is not None:
            for arg in use_call.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    usefixtures.append(arg.value)
    return parametrize, usefixtures


def _extract_assigned_value(stmt: ast.stmt, target_name: str) -> ast.expr | None:
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == target_name
    ):
        return stmt.value
    if (
        isinstance(stmt, ast.AnnAssign)
        and isinstance(stmt.target, ast.Name)
        and stmt.target.id == target_name
        and stmt.value is not None
    ):
        return stmt.value
    return None


def _extract_pytestmark_marks(
    body: Sequence[ast.stmt], ctx: _ImportContext
) -> tuple[list[ParametrizeBinding], list[str]]:
    mark_exprs: list[ast.expr] = []
    for stmt in body:
        val = _extract_assigned_value(stmt, "pytestmark")
        if val is None:
            continue
        if isinstance(val, (ast.List, ast.Tuple)):
            mark_exprs.extend(val.elts)
        else:
            mark_exprs.append(val)
    return _extract_marks(mark_exprs, ctx)


def _extract_pytest_plugins(body: Sequence[ast.stmt]) -> list[str]:
    plugins: list[str] = []
    seen: set[str] = set()
    for stmt in body:
        val = _extract_assigned_value(stmt, "pytest_plugins")
        if val is None:
            continue
        items: Sequence[str] = ()
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            items = (val.value,)
        elif isinstance(val, (ast.List, ast.Tuple)):
            items = _extract_string_sequence(val)
        for item in items:
            if item and item not in seen:
                seen.add(item)
                plugins.append(item)
    return plugins


def _extract_dynamic_fixtures(body: Sequence[ast.stmt]) -> tuple[str, ...]:
    found: list[str] = []
    seen: set[str] = set()
    stack: list[ast.AST] = list(reversed(body))
    while stack:
        current = stack.pop()
        if isinstance(current, _SCOPE_NODES):
            continue
        if (
            isinstance(current, ast.Call)
            and isinstance(current.func, ast.Attribute)
            and isinstance(current.func.value, ast.Name)
            and current.func.value.id == "request"
            and current.func.attr == "getfixturevalue"
        ):
            name_node: ast.expr | None = current.args[0] if current.args else None
            if name_node is None:
                for kw in current.keywords:
                    if kw.arg == "argname":
                        name_node = kw.value
                        break
            if isinstance(name_node, ast.Constant) and isinstance(name_node.value, str):
                lit = name_node.value
                if lit not in seen:
                    seen.add(lit)
                    found.append(lit)
        stack.extend(reversed(list(ast.iter_child_nodes(current))))
    return tuple(found)


def _dedupe_tuple(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return tuple(result)


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _looks_like_type_expr(node: ast.expr) -> bool:
    if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        return True
    if isinstance(node, ast.Constant):
        return node.value is None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _looks_like_type_expr(node.left) and _looks_like_type_expr(node.right)
    return False


def _is_type_alias_rhs(rhs: ast.expr) -> bool:
    if isinstance(rhs, ast.Call):
        dotted = _dotted_name(rhs.func)
        if dotted is not None and dotted.rsplit(".", 1)[-1] in _TYPE_CONSTRUCTORS:
            return True
    if isinstance(rhs, ast.Subscript):
        slc = rhs.slice
        if isinstance(slc, ast.Slice):
            return False
        return not (isinstance(slc, ast.Constant) and isinstance(slc.value, (int, str, bytes)))
    if isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.BitOr):
        return _looks_like_type_expr(rhs.left) and _looks_like_type_expr(rhs.right)
    return False


def _extract_imports_and_type_checking(tree: ast.Module) -> tuple[list[str], list[str]]:
    imports_source: list[str] = []
    type_checking_source: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)) or (
            _TYPE_ALIAS_AST is not None and isinstance(stmt, _TYPE_ALIAS_AST)
        ):
            imports_source.append(ast.unparse(stmt))
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            ann_name = _dotted_name(stmt.annotation)
            if ann_name in _TYPE_ALIAS_NAMES:
                imports_source.append(ast.unparse(stmt))
        elif (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and _is_type_alias_rhs(stmt.value)
        ):
            imports_source.append(ast.unparse(stmt))
        elif isinstance(stmt, ast.If) and _is_type_checking_guard(stmt.test):
            for inner in stmt.body:
                type_checking_source.append(ast.unparse(inner))
    return imports_source, type_checking_source


def _is_direct_testcase_base(base: str, ctx: _ImportContext) -> bool:
    if base in ctx.testcase_names:
        return True
    if "." in base:
        mod_name, attr = base.rsplit(".", 1)
        if attr == "TestCase" and ctx.is_unittest_module(mod_name):
            return True
    return False


def _is_testcase_subclass(
    class_name: str,
    class_bases: dict[str, tuple[str, ...]],
    ctx: _ImportContext,
) -> bool:
    visited: set[str] = set()
    stack = list(class_bases.get(class_name, ()))
    while stack:
        base = stack.pop()
        if _is_direct_testcase_base(base, ctx):
            return True
        if base in class_bases and base not in visited:
            visited.add(base)
            stack.extend(class_bases[base])
    return False


def _class_has_init(cls: ast.ClassDef) -> bool:
    return any(
        isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "__init__"
        for stmt in cls.body
    )


def _index_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    file_path: Path,
    owner_dir: Path,
    ctx: _ImportContext,
    tok_idx: _TokenIndex,
    default_visibility: Visibility | None,
    class_name: str | None,
    inherited_parametrize: Sequence[ParametrizeBinding],
    inherited_usefixtures: Sequence[str],
    allow_tests: bool,
) -> tuple[FixturePin | None, ConsumerSocket | None]:
    fixture_spec: _FixtureSpec | None = None
    for dec in node.decorator_list:
        fixture_spec = _parse_fixture_decorator(dec, ctx, node.name)
        if fixture_spec is not None:
            break

    is_test = allow_tests and node.name.startswith("test_")
    if fixture_spec is None and not is_test:
        return None, None

    comments = _collect_node_comments(tok_idx, node)
    comment_override, comment_vis, ignore_codes = parse_pinout_directives(comments)
    param_specs = _extract_params(node, ctx, in_class=class_name is not None)
    dynamic_fixtures = _extract_dynamic_fixtures(node.body)
    qualname = f"{class_name}.{node.name}" if class_name else node.name
    is_async = isinstance(node, ast.AsyncFunctionDef)

    if fixture_spec is not None:
        dec_override, dec_vis = _parse_pinout_decorators(node.decorator_list, ctx)
        explicit_override = comment_override or dec_override
        if comment_vis is not None:
            visibility: Visibility = comment_vis
            visibility_explicit = True
        elif dec_vis is not None:
            visibility = dec_vis
            visibility_explicit = True
        elif default_visibility is not None:
            visibility = default_visibility
            visibility_explicit = False
        else:
            visibility = "subtree"
            visibility_explicit = False

        pin = FixturePin(
            name=fixture_spec.name,
            func_name=node.name,
            file=file_path,
            lineno=node.lineno,
            scope=fixture_spec.scope,
            return_annotation=_unparse(node.returns),
            is_generator=_is_generator_body(node.body),
            is_async=is_async,
            autouse=fixture_spec.autouse,
            visibility=visibility,
            visibility_explicit=visibility_explicit,
            explicit_override=explicit_override,
            params=tuple(spec.name for spec in param_specs),
            param_specs=param_specs,
            owner_dir=owner_dir,
            class_name=class_name,
            dynamic_scope=fixture_spec.dynamic_scope,
            has_params=fixture_spec.has_params,
            ignore_codes=ignore_codes,
        )
        consumer = ConsumerSocket(
            name=fixture_spec.name,
            qualname=qualname,
            kind="fixture",
            file=file_path,
            lineno=node.lineno,
            params=param_specs,
            class_name=class_name,
            dynamic_fixtures=dynamic_fixtures,
            ignore_codes=ignore_codes,
            is_async=is_async,
        )
        return pin, consumer

    fn_parametrize, fn_usefixtures = _extract_marks(node.decorator_list, ctx)
    all_parametrize = tuple(inherited_parametrize) + tuple(fn_parametrize)
    all_usefixtures = _dedupe_tuple((*inherited_usefixtures, *fn_usefixtures))
    consumer = ConsumerSocket(
        name=node.name,
        qualname=qualname,
        kind="test",
        file=file_path,
        lineno=node.lineno,
        params=param_specs,
        class_name=class_name,
        parametrize=all_parametrize,
        usefixtures=all_usefixtures,
        dynamic_fixtures=dynamic_fixtures,
        ignore_codes=ignore_codes,
        is_async=is_async,
    )
    return None, consumer


def index_file(path: Path, root: Path, config: PinoutConfig) -> ModuleIndex | None:
    """Parse and AST-index a single Python file, returning ``None`` on read/parse errors."""
    file_path = path.resolve()
    try:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
        return None

    ctx = _collect_import_context(tree)
    tok_idx = _build_token_index(source)
    boundary = match_boundary(file_path, root, config)
    default_visibility = boundary.default_visibility if boundary is not None else None
    imports_source, type_checking_source = _extract_imports_and_type_checking(tree)
    pytest_plugins = _extract_pytest_plugins(tree.body)
    module_parametrize, module_usefixtures = _extract_pytestmark_marks(tree.body, ctx)

    local_classes: list[str] = []
    class_bases: dict[str, tuple[str, ...]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            local_classes.append(stmt.name)
            class_bases[stmt.name] = tuple(ast.unparse(base) for base in stmt.bases)

    fixtures: list[FixturePin] = []
    consumers: list[ConsumerSocket] = []
    owner_dir = file_path.parent

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pin, consumer = _index_function(
                stmt,
                file_path=file_path,
                owner_dir=owner_dir,
                ctx=ctx,
                tok_idx=tok_idx,
                default_visibility=default_visibility,
                class_name=None,
                inherited_parametrize=module_parametrize,
                inherited_usefixtures=module_usefixtures,
                allow_tests=True,
            )
            if pin is not None:
                fixtures.append(pin)
            if consumer is not None:
                consumers.append(consumer)
        elif isinstance(stmt, ast.ClassDef):
            if _is_testcase_subclass(stmt.name, class_bases, ctx):
                continue
            is_test_class = stmt.name.startswith("Test")
            if is_test_class and _class_has_init(stmt):
                continue
            cls_dec_param, cls_dec_use = _extract_marks(stmt.decorator_list, ctx)
            cls_mark_param, cls_mark_use = _extract_pytestmark_marks(stmt.body, ctx)
            cls_parametrize = (*module_parametrize, *cls_dec_param, *cls_mark_param)
            cls_usefixtures = (*module_usefixtures, *cls_dec_use, *cls_mark_use)
            for member in stmt.body:
                if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                pin, consumer = _index_function(
                    member,
                    file_path=file_path,
                    owner_dir=owner_dir,
                    ctx=ctx,
                    tok_idx=tok_idx,
                    default_visibility=default_visibility,
                    class_name=stmt.name,
                    inherited_parametrize=cls_parametrize,
                    inherited_usefixtures=cls_usefixtures,
                    allow_tests=is_test_class,
                )
                if pin is not None:
                    fixtures.append(pin)
                if consumer is not None:
                    consumers.append(consumer)

    return ModuleIndex(
        file=file_path,
        is_conftest=file_path.name == "conftest.py",
        fixtures=fixtures,
        consumers=consumers,
        pytest_plugins=pytest_plugins,
        class_bases=class_bases,
        local_classes=local_classes,
        imports_source=imports_source,
        type_checking_source=type_checking_source,
        module_source=source,
    )


def _matches_discovery_pattern(filename: str, python_files: Sequence[str]) -> bool:
    if filename == "conftest.py":
        return True
    return any(fnmatch.fnmatchcase(filename, pattern) for pattern in python_files)


def _walk_dir(directory: Path, python_files: Sequence[str], found: set[Path]) -> None:
    for dirpath, dirnames, filenames in os.walk(directory, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name not in _IGNORED_DIRS)
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            if _matches_discovery_pattern(filename, python_files):
                found.add((current_dir / filename).resolve())


def _collect_ancestor_conftests(target: Path, root: Path, found: set[Path]) -> None:
    start = target if target.is_dir() else target.parent
    try:
        rel_parts = start.relative_to(root).parts
    except ValueError:
        return
    current = root
    candidate = current / "conftest.py"
    if candidate.is_file():
        found.add(candidate.resolve())
    for part in rel_parts:
        if part in _IGNORED_DIRS:
            break
        current = current / part
        candidate = current / "conftest.py"
        if candidate.is_file():
            found.add(candidate.resolve())


def discover_files(
    root: Path, config: PinoutConfig, paths: Sequence[Path] | None = None
) -> list[Path]:
    """Discover pytest fixture and test files respecting ``testpaths`` and ignore rules."""
    root_resolved = root.resolve()
    found: set[Path] = set()

    if paths is not None:
        for raw_path in paths:
            candidate = (
                raw_path.resolve()
                if raw_path.is_absolute()
                else (root_resolved / raw_path).resolve()
            )
            if candidate.is_file():
                if candidate.suffix == ".py":
                    found.add(candidate)
            elif candidate.is_dir():
                _walk_dir(candidate, config.python_files, found)
        return sorted(found)

    if config.testpaths:
        for entry in config.testpaths:
            candidate = (root_resolved / entry).resolve()
            if not candidate.exists():
                continue
            _collect_ancestor_conftests(candidate, root_resolved, found)
            if candidate.is_file():
                if candidate.suffix == ".py":
                    found.add(candidate)
            elif candidate.is_dir():
                _walk_dir(candidate, config.python_files, found)
        return sorted(found)

    _walk_dir(root_resolved, config.python_files, found)
    return sorted(found)


def _resolve_local_plugin(module_name: str, root: Path, caller_dir: Path) -> Path | None:
    parts = module_name.split(".")
    if not parts or not all(part.isidentifier() for part in parts):
        return None

    candidate_bases: list[Path] = []
    for base in (root, root / "src", caller_dir):
        if base not in candidate_bases and base.is_dir():
            candidate_bases.append(base)

    for base in candidate_bases:
        module_file = base.joinpath(*parts).with_suffix(".py")
        if module_file.is_file():
            return module_file.resolve()
        package_init = base.joinpath(*parts, "__init__.py")
        if package_init.is_file():
            return package_init.resolve()
    return None


def index_project(
    root: Path, config: PinoutConfig, paths: Sequence[Path] | None = None
) -> dict[Path, ModuleIndex]:
    """Discover and AST-index all project test/conftest files and local ``pytest_plugins``."""
    root_resolved = root.resolve()
    queue: deque[Path] = deque(discover_files(root_resolved, config, paths=paths))
    seen: set[Path] = set()
    modules: dict[Path, ModuleIndex] = {}

    while queue:
        file_path = queue.popleft()
        if file_path in seen:
            continue
        seen.add(file_path)

        module_index = index_file(file_path, root_resolved, config)
        if module_index is None:
            continue
        modules[file_path] = module_index

        for plugin_name in module_index.pytest_plugins:
            plugin_path = _resolve_local_plugin(plugin_name, root_resolved, file_path.parent)
            if plugin_path is not None and plugin_path not in seen:
                queue.append(plugin_path)

    return modules


__all__ = [
    "discover_files",
    "index_file",
    "index_project",
    "parse_pinout_directives",
]
