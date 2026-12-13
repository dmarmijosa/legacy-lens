"""Per-run token and cost accounting with a hard-ish token cap.

Before every LLM call a node *reserves* an estimate of the prompt tokens; the call is
skipped if the reservation would exceed the run budget. After the call the reservation
is replaced by the real usage from ``AIMessage.usage_metadata`` (or a chars/4 estimate
when the provider does not report usage, e.g. fake models). The lock makes this safe
for analyzers running in parallel.
"""

import threading
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage

CHARS_PER_TOKEN = 4


def estimate_tokens(chars: int) -> int:
    return max(1, chars // CHARS_PER_TOKEN)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    estimated: bool = False

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class BudgetTracker:
    max_tokens: int
    prices: dict[str, tuple[float, float]] = field(default_factory=dict)
    _by_key: dict[tuple[str, str], Usage] = field(default_factory=dict, init=False)
    _reserved: int = field(default=0, init=False)
    _skipped: int = field(default=0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def reserve(self, prompt_chars: int) -> int | None:
        """Reserve tokens for a call. Returns the reservation, or None if over budget."""
        tokens = estimate_tokens(prompt_chars)
        with self._lock:
            if self._used() + self._reserved + tokens > self.max_tokens:
                self._skipped += 1
                return None
            self._reserved += tokens
            return tokens

    def record(self, node: str, model: str, reservation: int, message: AIMessage, prompt_chars: int) -> None:
        meta = message.usage_metadata
        if meta is not None:
            inp, out, estimated = meta["input_tokens"], meta["output_tokens"], False
        else:
            inp, out, estimated = estimate_tokens(prompt_chars), estimate_tokens(len(message.text)), True
        with self._lock:
            self._reserved -= reservation
            usage = self._by_key.setdefault((node, model), Usage())
            usage.input_tokens += inp
            usage.output_tokens += out
            usage.calls += 1
            usage.estimated = usage.estimated or estimated

    def release(self, reservation: int) -> None:
        """Give back a reservation when the call failed."""
        with self._lock:
            self._reserved -= reservation

    def _used(self) -> int:
        return sum(u.total for u in self._by_key.values())

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return self._used()

    @property
    def exhausted(self) -> bool:
        with self._lock:
            return self._skipped > 0

    def cost_usd(self) -> float | None:
        """Total cost, or None if any used model has no price configured."""
        with self._lock:
            total = 0.0
            for (_, model), u in self._by_key.items():
                price = self.prices.get(model)
                if price is None:
                    return None
                total += u.input_tokens * price[0] / 1e6 + u.output_tokens * price[1] / 1e6
            return round(total, 6)

    def snapshot(self) -> dict[str, Any]:
        cost = self.cost_usd()
        with self._lock:
            return {
                "max_tokens": self.max_tokens,
                "total_tokens": self._used(),
                "skipped_calls": self._skipped,
                "budget_exhausted": self._skipped > 0,
                "cost_usd": cost,
                "by_node": [
                    {
                        "node": node,
                        "model": model,
                        "calls": u.calls,
                        "input_tokens": u.input_tokens,
                        "output_tokens": u.output_tokens,
                        "estimated": u.estimated,
                    }
                    for (node, model), u in sorted(self._by_key.items())
                ],
            }
