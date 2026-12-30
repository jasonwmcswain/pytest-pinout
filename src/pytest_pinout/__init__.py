"""pytest-pinout: static and runtime fixture contract verifier for pytest 8/9+."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from pytest_pinout.model import Visibility

__version__: str = "1.0.1"

_VALID_VISIBILITIES: frozenset[str] = frozenset({"public", "subtree", "local", "deprecated"})
_F = TypeVar("_F", bound=Callable[..., Any])


def override(fn: _F) -> _F:
    """Mark a fixture as an intentional override of an ancestor fixture."""
    setattr(fn, "_pinout_override", True)  # noqa: B010
    return fn


def visibility(level: Visibility) -> Callable[[_F], _F]:
    """Declare the visibility boundary level for a fixture without wrapping it."""
    if level not in _VALID_VISIBILITIES:
        raise ValueError(
            f"Invalid visibility level {level!r}; expected one of {sorted(_VALID_VISIBILITIES)}"
        )

    def _decorator(fn: _F) -> _F:
        setattr(fn, "_pinout_visibility", level)  # noqa: B010
        return fn

    return _decorator


def deprecated(fn: _F) -> _F:
    """Mark a fixture as deprecated without wrapping it."""
    setattr(fn, "_pinout_visibility", "deprecated")  # noqa: B010
    return fn


__all__ = ["__version__", "override", "visibility", "deprecated"]
