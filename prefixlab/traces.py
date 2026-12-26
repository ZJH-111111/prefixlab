"""Deterministic token streams, independent of the simulated block size."""

import json
import random
from pathlib import Path

from .cache import Prompt


def workloads() -> dict[str, list[Prompt]]:
    scan, pairs, chat = [], [], []

    # Recurring 64-token instructions interleaved with one-use 64-token documents.
    for cycle in range(40):
        for repeat in range(3):
            scan.append(Prompt((1,) * 64 + (cycle, repeat)))
        for doc in range(1 + cycle % 6):
            scan.append(Prompt((100 + 6 * cycle + doc,) * 64 + (doc,)))

    # Each unique document receives exactly two questions.
    for doc in range(120):
        for question in (1, 2):
            pairs.append(Prompt((100 + doc,) * 64 + (question,)))

    # Concurrent conversations are interleaved, each prompt extends its history.
    for group in range(10):
        for turn in range(1, 7):
            for session in range(4):
                chat.append(Prompt((7,) * 32 + (100 + group * 4 + session,) * (16 * turn)))

    return {"scan": scan, "pairs": pairs, "chat": chat}


def phases(seed: int) -> list[Prompt]:
    """Three shuffled phases, 96 prompts each, independent of policy and budget."""
    rng = random.Random(seed)
    sections: list[list[Prompt]] = [[], [], []]
    scan, documents, chat = sections

    def question(prefix: tuple[int, ...]) -> Prompt:
        suffix = tuple(rng.randrange(10_000, 32_000) for _ in range(rng.randint(1, 15)))
        return Prompt(prefix + suffix)

    hot = (1,) * rng.randint(48, 80)
    doc = 100
    while len(scan) < 96:
        for _ in range(rng.randint(2, 4)):
            scan.append(question(hot))
        for _ in range(rng.randint(2, 7)):
            scan.append(question((doc,) * rng.randint(48, 96)))
            doc += 1

    doc = 1000
    while len(documents) < 96:
        prefix = (doc,) * rng.randint(48, 96)
        for _ in range(rng.choice((1, 2, 2, 2, 3))):
            documents.append(question(prefix))
        doc += 1

    for group in range(4):
        sessions = [(2,) * 32 for _ in range(4)]
        for _ in range(6):
            for i in rng.sample(range(4), k=4):
                sessions[i] += (2000 + 4 * group + i,) * rng.randint(8, 24)
                chat.append(Prompt(sessions[i]))

    rng.shuffle(sections)
    return [prompt for section in sections for prompt in section[:96]]


def _fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def read_trace(path: Path) -> list[Prompt]:
    prompts = []
    with path.open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line, object_pairs_hook=_fields)
                if not isinstance(item, dict) or not isinstance(item.get("tokens"), list):
                    raise ValueError("expected an object containing a tokens array")
                if item.keys() - {"tokens", "namespace"}:
                    raise ValueError("unexpected field, allowed fields are tokens and namespace")
                prompts.append(Prompt(tuple(item["tokens"]), item.get("namespace", "default")))
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not prompts:
        raise ValueError(f"{path}: empty trace")
    return prompts
