"""Tests for text, JSON, SARIF, and graph reporters."""

from __future__ import annotations

import json
from pathlib import Path

from pytest_pinout import __version__
from pytest_pinout.auditor import AuditResult
from pytest_pinout.model import (
    BindingEdge,
    ConsumerSocket,
    ContractViolation,
    FixturePin,
    ParamSpec,
    ProjectGraph,
)
from pytest_pinout.reporters import (
    RULE_METADATA,
    format_graph_json,
    format_graph_text,
    format_json,
    format_sarif,
    format_text,
)


def _sample_result(root: Path) -> AuditResult:
    violations = [
        ContractViolation(
            code="PIN001",
            severity="error",
            file=root / "tests" / "test_app.py",
            lineno=12,
            message="Expected int, got str.",
            provider_ref=f"{root / 'tests' / 'conftest.py'}:4",
            consumer_ref=f"{root / 'tests' / 'test_app.py'}:12",
            remediation="Return int from fixture 'user_id'.",
        ),
        ContractViolation(
            code="PIN002",
            severity="error",
            file=root / "tests" / "sub" / "conftest.py",
            lineno=8,
            message="Fixture 'db' shadows ancestor without @pinout.override.",
            provider_ref=f"{root / 'tests' / 'conftest.py'}:3",
            consumer_ref=f"{root / 'tests' / 'sub' / 'conftest.py'}:8",
            remediation="Add @pinout.override.",
        ),
        ContractViolation(
            code="PIN007",
            severity="warning",
            file=root / "tests" / "conftest.py",
            lineno=20,
            message="Fixture 'helper' is missing a return type annotation.",
            remediation="Add a return annotation.",
        ),
    ]
    return AuditResult(
        violations=violations,
        indexed_conftests=2,
        indexed_fixtures=5,
        indexed_tests=3,
        backend_used="fast-ast",
        typecheck_seconds=0.123,
        total_seconds=0.456,
    )


def _sample_graph(root: Path) -> ProjectGraph:
    root_db = FixturePin(
        name="db",
        func_name="db",
        file=root / "tests" / "conftest.py",
        lineno=5,
        scope="session",
        return_annotation="Iterator[BaseDB]",
        is_generator=True,
        is_async=False,
        owner_dir=root / "tests",
    )
    sub_db = FixturePin(
        name="db",
        func_name="db",
        file=root / "tests" / "sub" / "conftest.py",
        lineno=9,
        scope="function",
        return_annotation="AsyncGenerator[SubDB, None]",
        is_generator=True,
        is_async=True,
        explicit_override=True,
        owner_dir=root / "tests" / "sub",
    )
    tmp_pin = FixturePin(
        name="tmp_path",
        func_name="tmp_path",
        file=Path("<pytest-builtin>"),
        lineno=0,
        scope="function",
        return_annotation="Path",
        is_generator=False,
        is_async=False,
        is_builtin=True,
    )
    test_sub = ConsumerSocket(
        name="test_query",
        qualname="TestSuite.test_query",
        kind="test",
        file=root / "tests" / "sub" / "test_db.py",
        lineno=14,
        params=(
            ParamSpec(name="db", annotation="SubDB"),
            ParamSpec(name="tmp_path", annotation="Path"),
        ),
        class_name="TestSuite",
    )
    test_root = ConsumerSocket(
        name="test_smoke",
        qualname="test_smoke",
        kind="test",
        file=root / "tests" / "test_root.py",
        lineno=4,
        params=(ParamSpec(name="db", annotation="BaseDB"),),
    )
    return ProjectGraph(
        root=root,
        edges=[
            BindingEdge(
                consumer=test_sub,
                param_name="db",
                param_annotation="SubDB",
                provider=sub_db,
                resolution="conftest",
                shadow_chain=(root_db,),
            ),
            BindingEdge(
                consumer=test_sub,
                param_name="tmp_path",
                param_annotation="Path",
                provider=tmp_pin,
                resolution="builtin",
                shadow_chain=(),
            ),
            BindingEdge(
                consumer=test_root,
                param_name="db",
                param_annotation="BaseDB",
                provider=root_db,
                resolution="conftest",
                shadow_chain=(),
            ),
        ],
    )


def test_rule_metadata_covers_all_pin_codes() -> None:
    expected_codes = {f"PIN00{i}" for i in range(1, 8)}
    assert set(RULE_METADATA) == expected_codes
    for code, meta in RULE_METADATA.items():
        assert meta["title"]
        assert meta["short_description"]
        assert meta["help_url"].startswith(
            f"https://github.com/jasonwmcswain/pytest-pinout#{code.lower()}-"
        )


def test_format_text_includes_header_labels_and_summary(tmp_path: Path) -> None:
    output = format_text(_sample_result(tmp_path), tmp_path)

    assert "Indexed 2 conftest.py files, 5 fixtures, 3 test functions (fast-ast: 0.12s)" in output
    assert "PIN001 [error] Type contract mismatch" in output
    assert "Consumer   : tests/test_app.py:12" in output
    assert "Provider   : tests/conftest.py:4" in output
    assert "PIN002 [error] Accidental fixture shadowing" in output
    assert "Override   : tests/sub/conftest.py:8" in output
    assert "Ancestor   : tests/conftest.py:3" in output
    assert "PIN007 [warning] Untyped or orphaned fixture" in output
    assert "Detail     : Expected int, got str." in output
    assert "Remediation: Return int from fixture 'user_id'." in output
    assert "Found 2 errors, 1 warning across 3 tests (0.46s)." in output


def test_format_text_singular_counts_and_external_paths(tmp_path: Path) -> None:
    outside = tmp_path.parent / "external_test.py"
    result = AuditResult(
        violations=[
            ContractViolation(
                code="PIN001",
                severity="error",
                file=outside,
                lineno=7,
                message="Mismatch.",
                consumer_ref="tests/test_x.py::test_one",
            )
        ],
        indexed_conftests=1,
        indexed_fixtures=1,
        indexed_tests=1,
        backend_used="mypy",
        typecheck_seconds=0.5,
        total_seconds=1.0,
    )
    output = format_text(result, tmp_path)
    assert "Consumer   : tests/test_x.py::test_one" in output
    assert "Found 1 error, 0 warnings across 1 test (1.00s)." in output


def test_format_json_schema_and_relative_paths(tmp_path: Path) -> None:
    raw = format_json(_sample_result(tmp_path), tmp_path)
    data = json.loads(raw)

    assert data["schema_version"] == 1
    assert data["tool"] == "pytest-pinout"
    assert data["version"] == __version__ == "1.0.1"
    assert data["summary"] == {
        "errors": 2,
        "warnings": 1,
        "total_violations": 3,
        "indexed_conftests": 2,
        "indexed_fixtures": 5,
        "indexed_tests": 3,
        "backend_used": "fast-ast",
        "typecheck_seconds": 0.123,
        "total_seconds": 0.456,
    }
    assert len(data["violations"]) == 3
    first = data["violations"][0]
    assert first["file"] == "tests/test_app.py"
    assert first["provider_ref"] == "tests/conftest.py:4"
    assert first["consumer_ref"] == "tests/test_app.py:12"
    assert first["remediation"] == "Return int from fixture 'user_id'."


def test_format_sarif_v210_rules_and_related_locations(tmp_path: Path) -> None:
    result = _sample_result(tmp_path)
    raw = format_sarif(result.violations, tmp_path)
    sarif = json.loads(raw)

    assert sarif["$schema"] == "https://json.schemastore.org/sarif-2.1.0.json"
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"]) == 1
    driver = sarif["runs"][0]["tool"]["driver"]
    assert driver["name"] == "pytest-pinout"
    assert driver["version"] == "1.0.1"
    rule_ids = {r["id"] for r in driver["rules"]}
    assert rule_ids == {f"PIN00{i}" for i in range(1, 8)}

    sarif_results = sarif["runs"][0]["results"]
    assert len(sarif_results) == 3

    first = sarif_results[0]
    assert first["ruleId"] == "PIN001"
    assert first["level"] == "error"
    assert first["message"]["text"] == "Expected int, got str."
    assert first["locations"][0]["physicalLocation"] == {
        "artifactLocation": {"uri": "tests/test_app.py"},
        "region": {"startLine": 12},
    }
    assert first["relatedLocations"][0]["physicalLocation"] == {
        "artifactLocation": {"uri": "tests/conftest.py"},
        "region": {"startLine": 4},
    }

    third = sarif_results[2]
    assert third["ruleId"] == "PIN007"
    assert third["level"] == "warning"
    assert "relatedLocations" not in third


def test_format_sarif_skips_unparseable_provider_ref(tmp_path: Path) -> None:
    violation = ContractViolation(
        code="PIN001",
        severity="error",
        file=tmp_path / "tests" / "test_a.py",
        lineno=0,
        message="Bad type.",
        provider_ref="<pytest-builtin>",
    )
    sarif = json.loads(format_sarif([violation], tmp_path))
    entry = sarif["runs"][0]["results"][0]
    assert entry["locations"][0]["physicalLocation"]["region"]["startLine"] == 1
    assert "relatedLocations" not in entry


def test_format_graph_text_full_and_targeted(tmp_path: Path) -> None:
    graph = _sample_graph(tmp_path)

    full_text = format_graph_text(graph, None, tmp_path)
    assert "tests/sub/test_db.py::TestSuite.test_query" in full_text
    assert "tests/test_root.py::test_smoke" in full_text
    assert "tests/sub/conftest.py:9" in full_text
    assert "-> SubDB" in full_text
    assert "shadows tests/conftest.py:5 -> BaseDB" in full_text
    assert "<pytest-builtin>" in full_text

    file_text = format_graph_text(graph, "tests/sub/test_db.py", tmp_path)
    assert "TestSuite.test_query" in file_text
    assert "test_smoke" not in file_text

    node_text = format_graph_text(graph, "tests/sub/test_db.py::TestSuite::test_query", tmp_path)
    assert "TestSuite.test_query" in node_text
    assert "test_smoke" not in node_text

    empty_text = format_graph_text(graph, "tests/missing.py", tmp_path)
    assert "No consumers found" in empty_text


def test_format_graph_json_full_and_targeted(tmp_path: Path) -> None:
    graph = _sample_graph(tmp_path)

    full = json.loads(format_graph_json(graph, None, tmp_path))
    assert full["schema_version"] == 1
    assert full["tool"] == "pytest-pinout"
    assert full["version"] == "1.0.1"
    assert len(full["consumers"]) == 2

    targeted = json.loads(format_graph_json(graph, "tests/sub/test_db.py::test_query", tmp_path))
    assert len(targeted["consumers"]) == 1
    consumer = targeted["consumers"][0]
    assert consumer["nodeid"] == "tests/sub/test_db.py::TestSuite.test_query"
    db_edge = consumer["edges"][0]
    assert db_edge["param"] == "db"
    assert db_edge["resolution"] == "conftest"
    assert db_edge["provider"]["file"] == "tests/sub/conftest.py"
    assert db_edge["provider"]["lineno"] == 9
    assert db_edge["provider"]["unwrapped_return_type"] == "SubDB"
    assert db_edge["shadowed_ancestors"][0]["file"] == "tests/conftest.py"
    assert db_edge["shadowed_ancestors"][0]["unwrapped_return_type"] == "BaseDB"

    empty = json.loads(format_graph_json(graph, "tests/nonexistent.py", tmp_path))
    assert empty["consumers"] == []
