"""Phase 2 novelty (window strings, as in the thesis) and the per-sequence verification reports."""

from typing import Dict, List

import pytest

from leakpro.attacks.utils.extraction.coverage import (
    KnownWindows,
    extends_beyond_prefix,
    novel_candidates,
    verified_coverage,
)
from leakpro.attacks.utils.extraction.records import Candidate, Windowing
from leakpro.attacks.utils.extraction.verification import InMemoryVerifier

WORDS = [f"t{i}" for i in range(140)]
DOC = " ".join(WORDS)
WINDOWING = Windowing(size=30, stride=5)


def _cand(cid: str, text: str, verifier: InMemoryVerifier, mode: str = "all") -> Candidate:
    return Candidate(id=cid, phase="expansion", strategy="expansion", prompt_ids=[], gen_ids=[], prompt_text="",
                     continuation=text, full_text=text, attacker_matches=verifier.verify(text, WINDOWING, mode))


def _words(a: int, b: int) -> str:
    return " ".join(WORDS[a:b])


@pytest.fixture
def verifier() -> InMemoryVerifier:
    return InMemoryVerifier([("doc", DOC)])


@pytest.mark.parametrize(("start", "novel"), [(5, False), (1, True), (3, True)])
def test_window_strings_decide_novelty(verifier: InMemoryVerifier, start: int, novel: bool) -> None:
    # S0 = words 0..99, verified on every window; S1 = S0[start:90]. As in the thesis, novelty compares
    # window strings, so start=1 and start=3 are novel: their windows fall on a different grid.
    s1 = _cand("s1", _words(start, 90), verifier)
    assert len(s1.attacker_matches) == 12
    assert bool(novel_candidates([s1], KnownWindows([_cand("s0", _words(0, 100), verifier)]))) is novel
    assert s1.meta["novel"] is novel


def test_text_beyond_s0_is_novel(verifier: InMemoryVerifier) -> None:
    known = KnownWindows([_cand("s0", _words(0, 100), verifier)])
    s1 = [_cand("inside", _words(5, 90), verifier), _cand("beyond", _words(75, 130), verifier),
          _cand("unverified", "nothing from the corpus " * 10, verifier)]
    assert [c.id for c in novel_candidates(s1, known)] == ["beyond"]
    assert [c.meta["novel"] for c in s1] == [False, True, False]


class _WordTokenizer:
    """One id per whitespace-separated word."""

    def __init__(self) -> None:
        self.vocab: Dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:  # noqa: ARG002
        return [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]


def test_verified_coverage_counts_words_inside_verified_windows(verifier: InMemoryVerifier) -> None:
    # 30 corpus words, then 10 words that are not in the corpus: windows at 0 (verified) and 5 (not)
    cand = _cand("c", _words(0, 30) + " " + " ".join(f"x{i}" for i in range(10)), verifier)
    assert [(m.cand_start, m.cand_end) for m in cand.attacker_matches] == [(0, 30)]
    assert verified_coverage(cand, "full_text") == 0.75
    assert verified_coverage(_cand("u", "nothing from the corpus " * 10, verifier), "full_text") == 0.0


def test_extends_beyond_prefix(verifier: InMemoryVerifier) -> None:
    tok = _WordTokenizer()
    inside = _cand("inside", _words(0, 30), verifier)
    inside.prompt_text = _words(0, 40).upper()  # compared normalized: the window lies in the prompt
    beyond = _cand("beyond", _words(0, 30), verifier)
    beyond.prompt_text = _words(0, 20)
    assert not extends_beyond_prefix(inside, tok)
    assert extends_beyond_prefix(beyond, tok)
    no_prompt = _cand("none", _words(0, 30), verifier)
    assert extends_beyond_prefix(no_prompt, tok)
