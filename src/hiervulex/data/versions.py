"""Version comparison and the software match strength sw_match of Equation (3)."""

from __future__ import annotations

import re
from functools import lru_cache

from .records import AffectedProduct, Installed

_TOKEN = re.compile(r"\d+|[a-z]+")
_PRE_RELEASE = {"alpha", "beta", "rc", "pre", "preview", "dev", "a", "b", "m", "milestone"}

FULL, PARTIAL, NONE = 1.0, 0.5, 0.0


@lru_cache(maxsize=1 << 18)
def version_key(version: str) -> tuple | None:
    """Ordering key: numbers compare numerically and pre-releases sort before the release."""
    tokens = _TOKEN.findall(version.lower())
    if not any(token.isdigit() for token in tokens):
        return None
    key: list[tuple] = []
    for token, following in zip(tokens, [*tokens[1:], ""]):
        if token.isdigit():
            key.append((2, int(token)))
            continue
        # a single letter is a pre-release in 1.0b2 and a later patch level in 1.0.2b
        if token in _PRE_RELEASE and (len(token) > 1 or following.isdigit()):
            _strip_zeros(key)
            key.append((0, token))
        else:
            key.append((3, token))
    _strip_zeros(key)
    return tuple(key) + ((1, 0),)


def _strip_zeros(key: list[tuple]) -> None:
    """1.2.0 equals 1.2, and 1.2.0-rc1 precedes both."""
    while len(key) > 1 and key[-1] == (2, 0):
        key.pop()


def match_strength(installed: Installed, affected: AffectedProduct) -> float:
    """1.0 when the installed version is affected, 0.5 when only the product can be confirmed."""
    if installed.key != affected.key:
        return NONE
    if affected.version == "*" and not affected.has_range:
        return FULL                                 # every version of the product is affected
    if affected.version == "-" or not installed.version:
        return PARTIAL
    have = version_key(installed.version)
    if have is None:
        return FULL if installed.version == affected.version else PARTIAL
    if affected.version != "*" and not affected.has_range:
        wanted = version_key(affected.version)
        return PARTIAL if wanted is None else (FULL if have == wanted else NONE)
    bounds = ((affected.start_including, lambda k: have >= k), (affected.start_excluding, lambda k: have > k),
              (affected.end_including, lambda k: have <= k), (affected.end_excluding, lambda k: have < k))
    for bound, holds in bounds:
        if bound is None:
            continue
        key = version_key(bound)
        if key is None:
            return PARTIAL
        if not holds(key):
            return NONE
    return FULL


def best_match(software: list[Installed], affected: list[AffectedProduct]) -> tuple[float, Installed | None]:
    """Strongest match between the installed software and S_aff."""
    best, component = NONE, None
    by_key: dict[tuple[str, str], list[AffectedProduct]] = {}
    for entry in affected:
        by_key.setdefault(entry.key, []).append(entry)
    for installed in software:
        for entry in by_key.get(installed.key, ()):
            strength = match_strength(installed, entry)
            if strength > best:
                best, component = strength, installed
            if best == FULL:
                return best, component
    return best, component
