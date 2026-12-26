"""A serial, fixed-block cache model. Only completed requests share blocks."""

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from struct import pack

from .index import Index, make_index

BASELINES = ("lru", "two-hit")
POLICIES = (*BASELINES, "adaptive")
DEFAULT_WINDOW = 8


@dataclass(frozen=True, slots=True)
class Prompt:
    tokens: tuple[int, ...]
    namespace: str = "default"

    def __post_init__(self):
        if not isinstance(self.namespace, str) or not self.namespace.strip():
            raise ValueError("namespace must be a non-empty string")
        self.namespace.encode("utf-8")
        if (
            not isinstance(self.tokens, tuple)
            or not self.tokens
            or any(type(t) is not int or not 0 <= t < 2**32 for t in self.tokens)
        ):
            raise ValueError("expected one or more unsigned 32-bit token IDs")

    def keys(self, block_size: int, capacity: int) -> list[bytes]:
        """A block's identity depends on every preceding token and its namespace."""
        parent = sha256(self.namespace.encode()).digest()
        keys = []
        for i in range(min(len(self.tokens) // block_size, capacity)):
            start = i * block_size
            tokens = self.tokens[start : start + block_size]
            parent = sha256(parent + pack(f">{block_size}I", *tokens)).digest()
            keys.append(parent)
        return keys


@dataclass(frozen=True, slots=True)
class Access:
    reused: int
    admitted: int
    evicted: int


def _access(index: Index, path: list[bytes], history: Index | None, size: int) -> Access:
    """Update one bounded index, consulting only history from previous requests."""
    before = len(index)
    hits = 0
    # Refresh matched ancestors before insertion can evict them.
    for key in path:
        if not index.get(key, False):
            break
        hits += 1

    keep = hits
    for key in path[hits:]:
        if history is not None and key not in history:
            break
        keep += 1

    # Deepest first: a parent always ends the request newer than its children.
    # The path fits the budget, so no newly inserted block can evict a match.
    for key in reversed(path[:keep]):
        index[key] = True
    admitted = keep - hits
    return Access(hits * size, admitted, before + admitted - len(index))


class _Selector:
    """Score key-only LRU and two-hit simulations. They never supply KV blocks."""

    def __init__(self, capacity: int, window: int, index: str):
        self.lru = make_index(index, capacity)
        self.gated = make_index(index, capacity)
        self.deltas: deque[int] = deque(maxlen=window)
        self.balance = 0

    def observe(self, path: list[bytes], history: Index, size: int, current: str) -> str:
        eager = _access(self.lru, path, None, size)
        gated = _access(self.gated, path, history, size)
        if len(self.deltas) == self.deltas.maxlen:
            self.balance -= self.deltas.popleft()
        delta = gated.reused - eager.reused
        self.deltas.append(delta)
        self.balance += delta
        if self.balance == 0:
            return current
        return "two-hit" if self.balance > 0 else "lru"


class PrefixCache:
    """One resident KV budget. The adaptive selector only changes future admissions."""

    def __init__(
        self,
        capacity: int,
        block_size: int,
        policy: str,
        history_factor: int = 4,
        window: int = DEFAULT_WINDOW,
        *,
        index: str = "cachetools",
    ):
        if any(type(n) is not int or n < 1 for n in (capacity, block_size, history_factor, window)):
            raise ValueError(
                "capacity, block size, history factor and window must be positive integers"
            )
        if policy not in POLICIES:
            raise ValueError(f"unsupported policy: {policy}")
        self.block_size = block_size
        self.resident = make_index(index, capacity)
        self.history = make_index(index, history_factor * capacity) if policy != "lru" else None
        self.selector = _Selector(capacity, window, index) if policy == "adaptive" else None
        self.mode = "two-hit" if policy == "two-hit" else "lru"

    def access(self, prompt: Prompt) -> Access:
        path = prompt.keys(self.block_size, self.resident.maxsize)
        gate = self.history if self.mode == "two-hit" else None
        actual = _access(self.resident, path, gate, self.block_size)
        if self.history is not None:
            if self.selector is not None:
                # Only choose the NEXT request's mode, never copy shadow keys.
                self.mode = self.selector.observe(path, self.history, self.block_size, self.mode)
            for key in reversed(path):
                self.history[key] = True
        return actual
