# SPDX-License-Identifier: GPL-3.0-or-later
"""Op lowering dispatch registry.

Maps Op types to lowering functions and provides the ``lower_op()``
entry point used by :class:`LoweringPass`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from npu.ir.ops import Op
    from npu.lowering.context import LoweringContext

# Registry: Op subclass -> lowering function
LOWERING_TABLE: dict[type, Callable] = {}


def register(op_type: type) -> Callable:
    """Decorator that registers a lowering function for *op_type*."""
    def decorator(fn: Callable) -> Callable:
        LOWERING_TABLE[op_type] = fn
        return fn
    return decorator


def lower_op(op: Op, ctx: LoweringContext):
    """Look up and call the lowering function for *op*.

    Returns:
        AbstractTask | list[AbstractTask]

    Raises:
        KeyError: if no lowering function is registered for ``type(op)``.
    """
    fn = LOWERING_TABLE.get(type(op))
    if fn is None:
        raise KeyError(
            f"No lowering function registered for {type(op).__name__}. "
            f"Known types: {[t.__name__ for t in LOWERING_TABLE]}"
        )
    return fn(op, ctx)


# Import submodules to trigger @register decorators.
from . import lower_cpu      # noqa: F401,E402
from . import lower_simple   # noqa: F401,E402
from . import lower_matmul   # noqa: F401,E402
from . import lower_conv     # noqa: F401,E402
from . import lower_norms    # noqa: F401,E402
