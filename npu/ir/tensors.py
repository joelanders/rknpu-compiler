# SPDX-License-Identifier: GPL-3.0-or-later
"""Tensor definitions for the intermediate representation.

Tensors represent data flowing through the graph with producer/consumer
relationships for liveness analysis.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ops import Op


@dataclass
class Tensor:
    """A tensor flowing through the graph.

    Tracks tensor metadata and graph connections (producer/consumer) for
    liveness analysis and optimization passes.

    Attributes:
        name: Tensor name (unique within graph)
        shape: Tensor shape (e.g., (1, 128, 768) for batch_size=1, seq_len=128, hidden=768)
        dtype: NumPy dtype (np.float32, np.float16, etc.)
        users: List of Ops that consume this tensor
        producer: Op that produces this tensor (None for graph inputs)
    """
    name: str
    shape: tuple[int, ...]
    dtype: str  # e.g., "float32", "float16"
    users: list['Op'] = field(default_factory=list)
    producer: 'Op | None' = None

    @property
    def rank(self) -> int:
        """Number of dimensions."""
        return len(self.shape)

    @property
    def size(self) -> int:
        """Total number of elements."""
        size = 1
        for dim in self.shape:
            size *= dim
        return size

    @property
    def ndim(self) -> int:
        """Alias for rank (NumPy compatibility)."""
        return self.rank

    def __repr__(self) -> str:
        """String representation with shape info."""
        shape_str = "×".join(str(d) for d in self.shape)
        return f"Tensor({self.name}, shape=[{shape_str}], dtype={self.dtype})"

    def is_used_by(self, op: 'Op') -> bool:
        """Check if this tensor is an input to the given op."""
        return op in self.users

    def is_produced_by(self, op: 'Op') -> bool:
        """Check if this tensor is an output of the given op."""
        return self.producer == op

    def add_consumer(self, op: 'Op') -> None:
        """Add a consumer op."""
        if op not in self.users:
            self.users.append(op)

    def set_producer(self, op: 'Op') -> None:
        """Set the producer op."""
        self.producer = op
