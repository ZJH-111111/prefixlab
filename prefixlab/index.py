"""Two interchangeable bounded LRU indexes for prefix membership."""

from collections import OrderedDict
from collections.abc import Iterator

from cachetools import LRUCache

INDEXES = ("cachetools", "keys")


class KeyLRU:
    """An ordered set exposing only the few operations the simulator requires."""

    __slots__ = ("_order", "_capacity")

    def __init__(self, capacity: int):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self._capacity = capacity
        self._order: OrderedDict[bytes, None] = OrderedDict()

    @property
    def maxsize(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return len(self._order)

    def __iter__(self) -> Iterator[bytes]:
        return iter(self._order)

    def __contains__(self, key: bytes) -> bool:
        # Checking history is a read-only operation and must not refresh a key.
        return key in self._order

    def get(self, key: bytes, default: bool = False) -> bool:
        if key not in self._order:
            return default
        self._order.move_to_end(key)
        return True

    def __setitem__(self, key: bytes, value: bool) -> None:
        if value is not True:
            raise ValueError("KeyLRU supports membership only")
        if key in self._order:
            self._order.move_to_end(key)
            return
        if len(self._order) == self._capacity:
            self._order.popitem(last=False)
        self._order[key] = None


Index = LRUCache | KeyLRU


def make_index(backend: str, capacity: int) -> Index:
    if backend == "cachetools":
        return LRUCache(capacity)
    if backend == "keys":
        return KeyLRU(capacity)
    raise ValueError(f"unsupported index: {backend}")
