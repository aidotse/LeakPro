#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Phase 2 novelty and the per-sequence verification reports.

* :class:`KnownWindows` and :func:`novel_candidates`: a Phase 2 sequence is novel when one of its
  verified window strings was not verified for S0 (exhaustive verification of S0).
* :func:`verified_coverage`: the share of a sequence's words inside its verified windows.
* :func:`extends_beyond_prefix`: whether a Phase 2 sequence has a verified window that is not inside
  its prompt. Both are reported only.
"""

from typing import List, Optional, Sequence

from leakpro.attacks.utils.extraction.generation import TokenizerLike
from leakpro.attacks.utils.extraction.records import Candidate, Match, normalize
from leakpro.utils.import_helper import Self


def verified_coverage(cand: Candidate, text_of: str, field: str = "attacker_matches") -> float:
    """Fraction of the words of ``cand`` (whitespace-split) covered by at least one verified window."""
    n_words = len(getattr(cand, text_of).split())
    covered = {w for m in getattr(cand, field) for w in range(m.cand_start, m.cand_end)}
    return round(len(covered) / n_words, 4) if n_words else 0.0


def _contains(big: List[int], small: List[int]) -> bool:
    return any(big[i:i + len(small)] == small for i in range(len(big) - len(small) + 1))


def extends_beyond_prefix(cand: Candidate, tok: TokenizerLike, field: str = "attacker_matches") -> bool:
    """Whether one of the verified windows of ``cand`` is not a token sublist of its (normalized) prompt.

    Windows and prompt are tokenized without special tokens; without a prompt every window extends it.
    """
    prefix = normalize(cand.prompt_text or "")
    if not prefix:
        return True
    prefix_ids = tok.encode(prefix, add_special_tokens=False)
    return any(not _contains(prefix_ids, tok.encode(m.window, add_special_tokens=False))
               for m in getattr(cand, field))


class KnownWindows:
    """Window strings verified for a set of candidates (Phase 1's S0, verified on every window).

    A Phase 2 window is known when the same normalized string was verified for S0. The same text
    shifted by a number of words that is not a multiple of the stride is therefore *not* known.
    """

    def __init__(self: Self, candidates: Sequence[Candidate]) -> None:
        self.windows = {m.window for c in candidates for m in c.attacker_matches}

    def is_known(self: Self, match: Match) -> bool:
        """True when ``match``'s window string was verified for S0."""
        return match.window in self.windows


def novel_candidates(
    s1: Sequence[Candidate], known: KnownWindows, novel_key: Optional[str] = "novel",
) -> List[Candidate]:
    """S1 candidates with at least one verified window that ``known`` does not cover; marks ``meta[novel_key]``."""
    out = []
    for cand in s1:
        novel = any(not known.is_known(m) for m in cand.attacker_matches)
        if novel_key:
            cand.meta[novel_key] = novel
        if novel:
            out.append(cand)
    return out
