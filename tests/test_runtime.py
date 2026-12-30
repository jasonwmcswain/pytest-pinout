"""Tests for runtime fixture contract validation."""

from __future__ import annotations

import json
import sys
import typing
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Coroutine,
    Generator,
    Iterator,
    Mapping,
    Sequence,
)
from enum import Enum
from functools import wraps
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Final,
    ForwardRef,
    Literal,
    NewType,
    Optional,
    Protocol,
    TypedDict,
    TypeVar,
    Union,
    runtime_checkable,
)

import pytest

from pytest_pinout.model import ContractViolation
from pytest_pinout.runtime import (
    PinoutContractError,
    RuntimeValidator,
    check_value_against_type,
    safe_get_type_hints,
    safe_get_type_hints_with_deferred,
    unwrap_fixture_return_type,
)

if TYPE_CHECKING:
    from nonexistent_module import GhostType


UserId = NewType("UserId", int)
T_Any = TypeVar("T_Any")
T_Int = TypeVar("T_Int", bound=int)
T_NumStr = TypeVar("T_NumStr", int, str)


class Color(Enum):
    RED = "red"
    BLUE = "blue"


class Animal:
    pass


class Dog(Animal):
    pass


class TotalTD(TypedDict):
    name: str
    age: int


class PartialTD(TypedDict, total=False):
    name: str
    age: int


if sys.version_info >= (3, 11):
    from typing import NotRequired, Required

    class MixedTD(TypedDict):
        req: Required[int]
        opt: NotRequired[str]


@runtime_checkable
class Greeter(Protocol):
    def greet(self) -> str: ...


class NonRuntimeGreeter(Protocol):
    def greet(self) -> str: ...


class GoodGreeter:
    def greet(self) -> str:
        return "hi"


class BadGreeter:
    pass


class TestUnwrapFixtureReturnType:
    @pytest.mark.parametrize(
        ("annotation", "expected"),
        [
            (Generator[int, None, None], int),
            (typing.Generator[str, None, None], str),
            (Iterator[float], float),
            (typing.Iterator[bool], bool),
            (AsyncGenerator[dict[str, int], None], dict[str, int]),
            (typing.AsyncGenerator[list[str], None], list[str]),
            (AsyncIterator[int], int),
            (typing.AsyncIterator[str], str),
            (Coroutine[Any, Any, int], int),
            (typing.Coroutine[Any, Any, str], str),
            (Annotated[int, "meta"], int),
            (Annotated[Generator[int, None, None], "doc"], int),
            (Generator[Annotated[str, "doc"], None, None], str),
            (Annotated[AsyncIterator[Annotated[bytes, "b"]], "a"], bytes),
            (Generator, Any),
            (Iterator, Any),
            (AsyncGenerator, Any),
            (AsyncIterator, Any),
            (Coroutine, Any),
            (int, int),
            (list[str], list[str]),
            (list[Annotated[int, "x"]], list[Annotated[int, "x"]]),
            (int | str, int | str),
            (Optional[int], Optional[int]),  # noqa: UP045
            (Animal, Animal),
            (None, None),
        ],
    )
    def test_unwrap_variants(self, annotation: Any, expected: Any) -> None:
        assert unwrap_fixture_return_type(annotation) == expected


class TestSafeGetTypeHints:
    def test_valid_hints_returns_zero_deferred(self) -> None:
        def fn(a: int, b: str, unannotated: object = None) -> bool:  # noqa: ARG001
            return True

        hints, deferred = safe_get_type_hints_with_deferred(fn)
        expected_unannotated = Optional[object] if sys.version_info < (3, 11) else object  # noqa: UP045
        assert hints == {"a": int, "b": str, "unannotated": expected_unannotated, "return": bool}
        assert deferred == 0
        assert safe_get_type_hints(fn) == hints

    def test_peels_functools_wraps_stack(self) -> None:
        def outer(fn: Callable[..., Any]) -> Callable[..., Any]:
            @wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                return fn(*args, **kwargs)

            return wrapper

        @outer
        @outer
        def target(x: int, y: list[str]) -> float:
            return float(x) + len(y)

        hints, deferred = safe_get_type_hints_with_deferred(target)
        assert hints == {"x": int, "y": list[str], "return": float}
        assert deferred == 0

    def test_peels_pytest_fixture_wrapper(self) -> None:
        @pytest.fixture
        def sample_fixture(x: int) -> str:
            return str(x)

        hints, deferred = safe_get_type_hints_with_deferred(sample_fixture)
        assert hints == {"x": int, "return": str}
        assert deferred == 0

    def test_peels_legacy_fixture_function_attr(self) -> None:
        def raw_fixture(val: int) -> str:
            return str(val)

        class LegacyWrapper:
            _fixture_function = raw_fixture

        hints, deferred = safe_get_type_hints_with_deferred(LegacyWrapper())
        assert hints == {"val": int, "return": str}
        assert deferred == 0

    def test_bound_method_hints(self) -> None:
        class Sample:
            def meth(self, count: int) -> str:
                return str(count)

        hints, deferred = safe_get_type_hints_with_deferred(Sample().meth)
        assert hints == {"count": int, "return": str}
        assert deferred == 0

    def test_defers_single_type_checking_param_and_keeps_siblings(self) -> None:
        def test_fn(
            ghost: GhostType,
            count: int,
            plain,
            label: str,
        ) -> None:
            _ = (ghost, count, plain, label)

        hints, deferred = safe_get_type_hints_with_deferred(test_fn)
        assert hints == {"count": int, "label": str, "return": type(None)}
        assert deferred == 1

    def test_defers_multiple_unresolved_annotations_including_return(self) -> None:
        def test_fn(a: GhostType, b: int) -> GhostType:  # type: ignore[return]
            _ = (a, b)
            raise NotImplementedError

        hints, deferred = safe_get_type_hints_with_deferred(test_fn)
        assert hints == {"b": int}
        assert deferred == 2

    def test_non_callable_or_unannotated_returns_empty(self) -> None:
        assert safe_get_type_hints_with_deferred(123) == ({}, 0)

        def plain(x):
            return x

        assert safe_get_type_hints_with_deferred(plain) == ({}, 0)

    def test_no_eval_in_runtime_module(self) -> None:
        import ast

        runtime_path = Path(__file__).resolve().parent.parent / "src/pytest_pinout/runtime.py"
        tree = ast.parse(runtime_path.read_text(encoding="utf-8"))
        eval_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "eval"
        ]
        assert eval_calls == []


class TestCheckValueAgainstType:
    @pytest.mark.parametrize(
        ("value", "hint"),
        [
            (123, Any),
            ("anything", object),
            (None, None),
            (None, type(None)),
            (1, int | str),
            ("a", int | str),
            (1, Union[int, str]),  # noqa: UP007
            (None, Optional[int]),  # noqa: UP045
            (5, Optional[int]),  # noqa: UP045
            (42, Annotated[int, "positive"]),
            ("a", Literal["a", "b"]),
            (1, Literal[1]),
            (True, Literal[True]),
            (Color.RED, Literal[Color.RED]),
            ("x", T_Any),
            (5, T_Int),
            (5, T_NumStr),
            ("ok", T_NumStr),
            (7, UserId),
            (3, Final[int]),
            ("x", Final),
            ("hi", ClassVar[str]),
            (1, ClassVar),
            (lambda x: x, Callable),
            (lambda x: str(x), Callable[[int], str]),
            (Dog, type),
            (Dog, type[Animal]),
            (int, typing.Type[int]),  # noqa: UP006
            (Dog, type[Animal | str]),
            ((1, "a", 3), tuple),
            ((1, "a"), typing.Tuple),  # noqa: UP006
            ((), tuple[()]),
            ((1, "a"), tuple[int, str]),
            ((), tuple[int, ...]),
            ((1, 2, 3), tuple[int, ...]),
            ([1, 2], list),
            ([1, 2], list[int]),
            ({"a", "b"}, set[str]),
            (frozenset({1, 2}), frozenset[int]),
            ([1, 2], Sequence[int]),
            ((1, 2), Sequence[int]),
            ({"a": 1}, dict),
            ({"a": 1}, dict[str, int]),
            ({"a": 1}, Mapping[str, int]),
            ({"name": "Ada", "age": 36}, TotalTD),
            ({}, PartialTD),
            ({"name": "Ada"}, PartialTD),
            (GoodGreeter(), Greeter),
            (GoodGreeter(), NonRuntimeGreeter),
            (BadGreeter(), NonRuntimeGreeter),
            (True, int),
            (1, float),
            (1.5, float),
            (Dog(), Animal),
            ("x", ForwardRef("UnknownRef")),
        ],
    )
    def test_valid_values(self, value: Any, hint: Any) -> None:
        assert check_value_against_type(value, hint) is None

    @pytest.mark.parametrize(
        ("value", "hint"),
        [
            (1, None),
            (1, type(None)),
            (1.5, int | str),
            ("x", Optional[int]),  # noqa: UP045
            ("x", Annotated[int, "meta"]),
            ("c", Literal["a", "b"]),
            (True, Literal[1]),
            (1, Literal[True]),
            ("x", T_Int),
            (1.5, T_NumStr),
            ("bad", UserId),
            ("bad", Final[int]),
            (123, ClassVar[str]),
            (123, Callable),
            (123, Callable[[int], str]),
            (Animal(), type[Animal]),
            (str, type[int]),
            ([1, 2], tuple),
            ((1,), tuple[()]),
            ((1,), tuple[int, str]),
            ((1, 2), tuple[int, str]),
            ((1, "bad"), tuple[int, ...]),
            ((1, 2), list[int]),
            ([1, "bad"], list[int]),
            ([1, 2], set[int]),
            ({1, "bad"}, set[int]),
            ({1, 2}, frozenset[int]),
            ("abc", Sequence[int]),
            (b"abc", Sequence[int]),
            (bytearray(b"abc"), Sequence[int]),
            ("abc", Sequence[str]),
            ([("a", 1)], dict[str, int]),
            ({"a": "bad"}, dict[str, int]),
            ({1: 1}, Mapping[str, int]),
            ("not-a-dict", TotalTD),
            ({"name": "Ada"}, TotalTD),
            ({"name": "Ada", "age": "thirty"}, TotalTD),
            ({"age": "thirty"}, PartialTD),
            (BadGreeter(), Greeter),
            (1, bool),
            (1.5, int),
            ("1.5", float),
            (Animal(), Dog),
        ],
    )
    def test_invalid_values(self, value: Any, hint: Any) -> None:
        err = check_value_against_type(value, hint)
        assert isinstance(err, str)
        assert err

    @pytest.mark.skipif(sys.version_info < (3, 11), reason="Required/NotRequired need Python 3.11+")
    def test_typeddict_required_and_not_required(self) -> None:
        assert check_value_against_type({"req": 1}, MixedTD) is None
        assert check_value_against_type({"req": 1, "opt": "ok"}, MixedTD) is None
        assert check_value_against_type({"opt": "ok"}, MixedTD) is not None
        assert check_value_against_type({"req": 1, "opt": 99}, MixedTD) is not None

    def test_beartype_backend_and_fallbacks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert check_value_against_type(42, int, use_beartype=True) is None
        err = check_value_against_type("bad", int, use_beartype=True)
        assert isinstance(err, str)
        assert err

        # Unsupported hint falls back to built-in checker instead of raising.
        assert check_value_against_type("ok", ClassVar[str], use_beartype=True) is None
        assert check_value_against_type(123, ClassVar[str], use_beartype=True) is not None
        assert check_value_against_type(BadGreeter(), NonRuntimeGreeter, use_beartype=True) is None

        # Missing beartype falls back to built-in checker cleanly.
        monkeypatch.setitem(sys.modules, "beartype", None)
        assert check_value_against_type(42, int, use_beartype=True) is None
        assert check_value_against_type("bad", int, use_beartype=True) is not None


class TestO1ContainerSampling:
    def test_large_list_samples_head_and_tail_only(self) -> None:
        middle_bad: list[Any] = [1] * 50_000
        middle_bad[25_000] = "boom"
        assert check_value_against_type(middle_bad, list[int], sample_size=5) is None

        head_bad: list[Any] = [1] * 50_000
        head_bad[0] = "boom"
        err_head = check_value_against_type(head_bad, list[int], sample_size=5)
        assert err_head is not None
        assert "list[0]" in err_head

        tail_bad: list[Any] = [1] * 50_000
        tail_bad[-1] = "boom"
        err_tail = check_value_against_type(tail_bad, list[int], sample_size=5)
        assert err_tail is not None
        assert "list[-1]" in err_tail

    def test_large_variadic_tuple_samples_head_and_tail_only(self) -> None:
        items: list[Any] = [1] * 50_000
        items[25_000] = "boom"
        assert check_value_against_type(tuple(items), tuple[int, ...], sample_size=5) is None

        items[-1] = "boom"
        err = check_value_against_type(tuple(items), tuple[int, ...], sample_size=5)
        assert err is not None
        assert "tuple[-1]" in err

    def test_dict_sampling_uses_islice(self) -> None:
        data: dict[str, Any] = {f"k{i}": i for i in range(100)}
        data["k50"] = "boom"
        assert check_value_against_type(data, dict[str, int], sample_size=5) is None

        data["k0"] = "boom"
        err = check_value_against_type(data, dict[str, int], sample_size=5)
        assert err is not None
        assert "k0" in err

    def test_sample_size_zero_checks_outer_type_only(self) -> None:
        assert check_value_against_type(["bad"], list[int], sample_size=0) is None
        assert check_value_against_type(("bad",), list[int], sample_size=0) is not None


class TestRuntimeValidator:
    def test_invalid_init_args_raise(self) -> None:
        with pytest.raises(ValueError, match="mode"):
            RuntimeValidator(mode="bogus")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="sample_size"):
            RuntimeValidator(sample_size=-1)
        with pytest.raises(ValueError, match="sample_size"):
            RuntimeValidator(sample_size=True)  # type: ignore[arg-type]

    def test_off_mode_is_disabled(self) -> None:
        validator = RuntimeValidator(mode="off")
        assert validator.enabled is False

        def fix() -> int:
            return 1

        assert (
            validator.check_provider_value("fix", fix, int, "bad", "tests/test_a.py::test_x")
            is None
        )
        assert (
            validator.check_consumer_value("tests/test_a.py::test_x", "fix", int, "bad", None)
            is None
        )
        assert validator.checked_providers == 0
        assert validator.checked_consumers == 0
        assert validator.violations == []

    def test_warn_mode_records_without_raising(self) -> None:
        validator = RuntimeValidator(mode="warn")
        assert validator.enabled is True

        def fix() -> int:
            return 1

        def test_x(fix: int) -> None:
            _ = fix

        assert (
            validator.check_provider_value("fix", fix, int, 42, "tests/test_a.py::test_x") is None
        )
        prov_v = validator.check_provider_value("fix", fix, int, "bad", "tests/test_a.py::test_x")
        cons_v = validator.check_consumer_value(
            "tests/test_a.py::test_x", "fix", int, "bad", test_x
        )

        assert isinstance(prov_v, ContractViolation)
        assert prov_v.code == "PIN001"
        assert prov_v.severity == "warning"
        assert prov_v.provider_ref is not None
        assert prov_v.consumer_ref == "tests/test_a.py::test_x"

        assert isinstance(cons_v, ContractViolation)
        assert cons_v.code == "PIN001"
        assert cons_v.severity == "warning"
        assert cons_v.consumer_ref == "tests/test_a.py::test_x"

        assert validator.checked_providers == 2
        assert validator.checked_consumers == 1
        assert validator.violations == [prov_v, cons_v]

    def test_strict_mode_records_and_raises(self) -> None:
        validator = RuntimeValidator(mode="strict")

        def fix() -> int:
            return 1

        with pytest.raises(PinoutContractError) as exc_info:
            validator.check_provider_value("fix", fix, int, "bad", "tests/test_a.py::test_x")
        assert isinstance(exc_info.value, AssertionError)
        assert exc_info.value.violation is not None
        assert exc_info.value.violation.severity == "error"
        assert len(validator.violations) == 1

        with pytest.raises(PinoutContractError) as exc_info2:
            validator.check_consumer_value("tests/test_a.py::test_x", "fix", int, "bad", None)
        assert exc_info2.value.violation is not None
        assert exc_info2.value.violation.file == Path("tests/test_a.py")
        assert len(validator.violations) == 2

    def test_to_dict_and_merge_worker_data_round_trip(self) -> None:
        worker = RuntimeValidator(mode="warn")

        def fix() -> int:
            return 1

        worker.check_provider_value("fix", fix, int, "bad", "tests/test_a.py::test_1")
        worker.check_consumer_value("tests/test_a.py::test_1", "fix", int, 1, None)
        worker.deferred_to_static = 2
        worker.record_dynamic_edge("tests/test_a.py::test_1", "dyn_b")
        worker.record_dynamic_edge("tests/test_a.py::test_1", "dyn_a")
        worker.record_dynamic_edge("tests/test_a.py::test_1", "dyn_a")

        payload = worker.to_dict()
        # Must be pure JSON-serializable primitives for pytest-xdist execnet.
        round_tripped = json.loads(json.dumps(payload))

        controller = RuntimeValidator(mode="warn")
        controller.deferred_to_static = 1
        controller.record_dynamic_edge("tests/test_a.py::test_1", "dyn_c")
        controller.merge_worker_data(round_tripped)

        assert controller.checked_providers == 1
        assert controller.checked_consumers == 1
        assert controller.deferred_to_static == 3
        assert len(controller.violations) == 1
        assert controller.violations[0].code == "PIN001"
        assert controller.violations[0].file == Path(payload["violations"][0]["file"])
        assert controller.dynamic_edges == {"tests/test_a.py::test_1": {"dyn_a", "dyn_b", "dyn_c"}}

    def test_persist_dynamic_edges_merges_and_sorts(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / ".pinout_cache"
        cache_dir.mkdir()
        cache_file = cache_dir / "dynamic_edges.json"
        cache_file.write_text(
            json.dumps({"tests/test_b.py::test_b": ["z", "a"]}),
            encoding="utf-8",
        )

        validator = RuntimeValidator(mode="warn")
        validator.record_dynamic_edge("tests/test_b.py::test_b", "m")
        validator.record_dynamic_edge("tests/test_a.py::test_a", "f2")
        validator.record_dynamic_edge("tests/test_a.py::test_a", "f1")

        out_path = validator.persist_dynamic_edges(tmp_path)
        assert out_path == cache_file
        parsed = json.loads(out_path.read_text(encoding="utf-8"))
        assert list(parsed.keys()) == ["tests/test_a.py::test_a", "tests/test_b.py::test_b"]
        assert parsed["tests/test_a.py::test_a"] == ["f1", "f2"]
        assert parsed["tests/test_b.py::test_b"] == ["a", "m", "z"]

    def test_persist_dynamic_edges_recovers_from_corrupt_cache(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / ".pinout_cache"
        cache_dir.mkdir()
        (cache_dir / "dynamic_edges.json").write_text("{corrupt", encoding="utf-8")

        validator = RuntimeValidator(mode="warn")
        validator.record_dynamic_edge("tests/test_a.py::test_a", "fx")
        out_path = validator.persist_dynamic_edges(tmp_path)
        assert json.loads(out_path.read_text(encoding="utf-8")) == {
            "tests/test_a.py::test_a": ["fx"]
        }
