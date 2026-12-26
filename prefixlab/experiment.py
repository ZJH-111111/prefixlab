"""Measure token reuse on identical prompts from a cold start for each run."""

from dataclasses import dataclass

from .cache import BASELINES, DEFAULT_WINDOW, PrefixCache, Prompt

DEFAULT_BUDGETS = (4, 8, 16, 32)


@dataclass(frozen=True, slots=True)
class Result:
    workload: str
    policy: str
    capacity_blocks: int
    history_keys: int
    block_tokens: int
    requests: int
    input_tokens: int
    reused_tokens: int
    prefill_tokens: int
    evictions: int
    shadow_keys: int
    window: int
    switches: int
    two_hit_requests: int
    seed: int | None

    @property
    def reuse(self) -> float:
        return self.reused_tokens / self.input_tokens


def benchmark(
    traces: dict[str, list[Prompt]],
    budgets=DEFAULT_BUDGETS,
    block_size: int = 16,
    history_factor: int = 4,
    *,
    policies: tuple[str, ...] = BASELINES,
    window: int = DEFAULT_WINDOW,
    seed: int | None = None,
    index: str = "cachetools",
) -> list[Result]:
    budgets = tuple(budgets)
    if not budgets or not policies:
        raise ValueError("at least one budget and policy are required")
    rows = []
    for name, prompts in traces.items():
        if not prompts:
            raise ValueError(f"{name}: empty trace")
        total = sum(len(prompt.tokens) for prompt in prompts)
        for capacity in budgets:
            for policy in policies:
                cache = PrefixCache(
                    capacity, block_size, policy, history_factor, window, index=index
                )
                reused = evictions = switches = gated = 0
                previous = cache.mode
                for prompt in prompts:
                    gated += cache.mode == "two-hit"
                    switches += cache.mode != previous
                    previous = cache.mode
                    event = cache.access(prompt)
                    reused += event.reused
                    evictions += event.evicted
                rows.append(
                    Result(
                        workload=name,
                        policy=policy,
                        capacity_blocks=capacity,
                        history_keys=cache.history.maxsize if cache.history is not None else 0,
                        block_tokens=block_size,
                        requests=len(prompts),
                        input_tokens=total,
                        reused_tokens=reused,
                        prefill_tokens=total - reused,
                        evictions=evictions,
                        shadow_keys=2 * capacity if cache.selector else 0,
                        window=window if cache.selector else 0,
                        switches=switches,
                        two_hit_requests=gated,
                        seed=seed,
                    )
                )
    return rows
