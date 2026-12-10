"""Episode provenance filter: keep only episodes from the allowed sources and policies.

The ``source_filter`` block of a data config names the allowed ``sources`` (``rollout`` or
``human``) and, optionally, ``policy_prefixes`` the episode's ``policy`` must start with. Every
episode in scope needs a known ``source`` and a ``policy``; an episode without them raises instead
of being kept or dropped, so unlabeled data can never slip into a split.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

KNOWN_SOURCES = ("human", "rollout")


def excluded_episodes(
    records: Mapping[int, Mapping[str, Any]],
    source_filter: Mapping[str, Any] | None,
    episodes: Iterable[int],
) -> set[int]:
    """Episodes of ``episodes`` that the filter removes (empty when no filter is configured)."""
    if not source_filter:
        return set()
    allowed = [str(s) for s in source_filter.get("sources") or []]
    if not allowed:
        raise ValueError("data.source_filter.sources must list at least one allowed source.")
    unknown_allowed = sorted(set(allowed) - set(KNOWN_SOURCES))
    if unknown_allowed:
        raise ValueError(f"data.source_filter.sources has unknown sources {unknown_allowed}.")
    prefixes = tuple(str(p) for p in source_filter.get("policy_prefixes") or ())
    unknown, excluded = [], set()
    for episode in sorted(set(int(e) for e in episodes)):
        record = records.get(episode) or {}
        source, policy = record.get("source"), record.get("policy")
        if source not in KNOWN_SOURCES or not policy:
            unknown.append(episode)
        elif source not in allowed or (prefixes and not str(policy).startswith(prefixes)):
            excluded.add(episode)
    if unknown:
        raise ValueError(
            f"{len(unknown)} episodes have no known source and policy in the outcomes file "
            f"(first: {unknown[:10]}); data.source_filter refuses to guess their provenance."
        )
    return excluded


def episode_sources(records: Mapping[int, Mapping[str, Any]], episodes: Iterable[int]) -> dict[int, str]:
    """The ``source`` (``human`` or ``rollout``) of every episode; an unknown or missing source raises."""
    sources: dict[int, str] = {}
    for episode in sorted(set(int(e) for e in episodes)):
        source = (records.get(episode) or {}).get("source")
        if source not in KNOWN_SOURCES:
            raise ValueError(f"Episode {episode} has no known source ({source!r}); refusing to guess.")
        sources[episode] = source
    return sources
