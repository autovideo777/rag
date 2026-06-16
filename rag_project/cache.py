"""A tiny in-process LRU cache for answered queries.

Keyed by a hash of (question, retrieval/generation config) so a config change
never serves a stale answer. Production systems swap this for a semantic cache
(embedding-nearest-neighbour) or Redis — the interface stays the same.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Any, Dict, Optional


class QueryCache:
    def __init__(self, capacity: int = 256, enabled: bool = True):
        self.capacity = capacity
        self.enabled = enabled
        self._store: "OrderedDict[str, Any]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(question: str, signature: Dict[str, Any]) -> str:
        blob = json.dumps({"q": question, "sig": signature}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        if not self.enabled or key not in self._store:
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return self._store[key]

    def set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        self._store[key] = value
        self._store.move_to_end(key)
        if len(self._store) > self.capacity:
            self._store.popitem(last=False)

    def stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
            "size": len(self._store),
        }
