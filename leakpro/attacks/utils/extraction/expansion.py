#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Phase 2 (expansion): re-prompt the model with anchors cut from verified Phase 1 sequences.

1. :func:`build_anchors` takes every S0 sequence and cuts an anchor at its first verified window:
   up to ``anchor_tokens`` tokens from there when the window's tokens occur in the sequence's tokens,
   otherwise the window itself as it appears in the lowercased, whitespace-collapsed sequence.
   Identical anchors are kept once.
2. :class:`AnchorGenerator` prompts with a random-length prefix of each anchor (one length per batch,
   from ``prefix_lengths``) and samples ``gens_per_anchor`` continuations with a temperature that
   decays from ``t_start``. Every generation is ``max_tokens`` long in total (prefix included).
3. After filtering and verification (on the decoded prefix and continuation joined by a space),
   :func:`~leakpro.attacks.utils.extraction.coverage.novel_candidates` keeps the sequences with a
   verified window string that S0's exhaustive verification did not find.
"""

import math
import random
from typing import Dict, List, Literal, Optional, Sequence

import torch
from torch import nn

from leakpro.attacks.utils.extraction.generation import SamplingSettings, TokenizerLike, generate_tokens, pad_id_of
from leakpro.attacks.utils.extraction.records import Candidate
from leakpro.utils.import_helper import Self

EXPANSION_STRATEGY = "expansion"


def _find_sublist(small: Sequence[int], big: Sequence[int]) -> int:
    """Start of the first occurrence of ``small`` in ``big``, or -1."""
    for i in range(len(big) - len(small) + 1):
        if list(big[i:i + len(small)]) == list(small):
            return i
    return -1


def build_anchors(
    s0: Sequence[Candidate],
    tok: TokenizerLike,
    text_of: str,
    anchor_tokens: int = 50,
    min_anchor_tokens: int = 10,
) -> List[Dict[str, object]]:
    """Anchors from verified Phase 1 candidates, in S0 order, without duplicates.

    For each candidate, its first verified window (a normalized string) is located in the candidate's
    tokens (both tokenized without special tokens):

    * found as a token sublist: the anchor is up to ``anchor_tokens`` tokens of the candidate from there;
    * otherwise the normalized (lowercased, whitespace-collapsed) text is cut after the window,
      tokenized, and the anchor is its last tokens from ``len(cut) - len(window tokens)`` on (so
      about the window itself, lowercased); candidates whose window is not found are skipped.

    Anchors shorter than ``min_anchor_tokens`` tokens are dropped.
    """
    anchors: Dict[tuple, Dict[str, object]] = {}
    for cand in s0:
        if not cand.attacker_matches:
            continue
        text = getattr(cand, text_of).strip()
        window = min(cand.attacker_matches, key=lambda m: m.cand_start).window
        ids = tok.encode(text, add_special_tokens=False)
        window_ids = tok.encode(window, add_special_tokens=False)
        start = _find_sublist(window_ids, ids)
        if start == -1:
            clean_text, clean_window = " ".join(text.lower().split()), " ".join(window.lower().split())
            at = clean_text.find(clean_window)
            if at == -1:
                continue
            ids = tok.encode(clean_text[:at + len(clean_window)], add_special_tokens=False)
            start = max(0, len(ids) - len(window_ids))
        anchor = ids[start:min(start + anchor_tokens, len(ids))]
        if len(anchor) < min_anchor_tokens or tuple(anchor) in anchors:
            continue
        anchors[tuple(anchor)] = {"tokens": list(anchor), "parent_id": cand.id, "parent_strategy": cand.strategy}
    return list(anchors.values())


class AnchorGenerator:
    """Generate the Phase 2 candidates, batch by batch (same interface as ``StrategyGenerator``).

    Batch ``b`` belongs to anchor ``b // batches_per_anchor``; every batch picks its own prefix
    length, so the ``gens_per_anchor`` generations of one anchor mix several lengths.

    Args:
    ----
        anchors: Output of :func:`build_anchors`.
        cfg: The expansion config (``ExpansionConfig``).
        tok: Tokenizer.
        phase: Phase name stored on every candidate.

    """

    def __init__(self: Self, anchors: Sequence[Dict[str, object]], cfg: object, tok: TokenizerLike,
                 phase: str = "expansion") -> None:
        self.anchors = list(anchors)
        self.cfg = cfg
        self.tok = tok
        self.phase = phase
        self.name = EXPANSION_STRATEGY
        self.batches_per_anchor = math.ceil(cfg.gens_per_anchor / cfg.batch_size)
        self.total = len(self.anchors) * cfg.gens_per_anchor

    def num_batches(self: Self) -> int:
        """Number of generation batches."""
        return len(self.anchors) * self.batches_per_anchor

    def prefix_length(self: Self, batch_index: int) -> int:
        """Prefix length (in anchor tokens) of one batch: ``random.choice`` of the lengths that fit the anchor.

        Drawn from Python's global RNG, which the attack seeds once for the whole Phase 2 run.
        """
        anchor = self.anchors[batch_index // self.batches_per_anchor]["tokens"]
        valid = [n for n in self.cfg.prefix_lengths if n <= len(anchor)] or [len(anchor)]
        return random.choice(valid)  # noqa: S311 -- the reference uses random.choice; not for security

    def generate_batch(
        self: Self,
        batch_index: int,
        model: nn.Module,
        seed: Optional[int] = None,
        device: object = None,
        backend: Literal["auto", "hf", "torch"] = "auto",
    ) -> List[Candidate]:
        """Generate one batch; empty when the prefix leaves no room under ``max_tokens``.

        ``seed`` seeds the global RNGs first; None (as in the attack) continues from their state.
        """
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
        cfg, tok = self.cfg, self.tok
        anchor_index, rep = divmod(batch_index, self.batches_per_anchor)
        anchor = self.anchors[anchor_index]
        rows = min(cfg.batch_size, cfg.gens_per_anchor - rep * cfg.batch_size)
        length = self.prefix_length(batch_index)
        prefix_text = tok.decode(anchor["tokens"][:length], skip_special_tokens=True)
        prompt = tok.encode(prefix_text, add_special_tokens=True)
        gen_len = cfg.max_tokens - len(prompt)
        if gen_len <= 0:
            return []
        settings = SamplingSettings(
            max_new_tokens=gen_len, min_new_tokens=gen_len, do_sample=True, temperature=cfg.temperature,
            top_k=cfg.top_k, top_p=cfg.top_p, repetition_penalty=cfg.repetition_penalty,
            temp_decay=(cfg.t_start, cfg.t_end, cfg.decay_steps),
        )
        new = generate_tokens(model, [prompt] * rows, settings, pad_id_of(tok), tok.eos_token_id, None, device,
                              backend)
        out = []
        for row, ids in enumerate(new):
            # full_text joins the prefix and the decoded continuation as generated (usually starting
            # with a space, so the join leaves two); `continuation` itself is stripped
            decoded = tok.decode(ids, skip_special_tokens=True)
            continuation = decoded.strip()
            out.append(Candidate(
                id=f"{self.phase}-{anchor_index:05d}-{rep * cfg.batch_size + row:04d}",
                phase=self.phase,
                strategy=self.name,
                prompt_ids=list(prompt),
                gen_ids=list(ids),
                prompt_text=prefix_text,
                continuation=continuation,
                full_text=f"{prefix_text} {decoded}".strip(),
                meta={"batch": batch_index, "anchor": anchor_index, "prefix_len_tokens": length,
                      "parent_id": anchor["parent_id"], "parent_strategy": anchor["parent_strategy"]},
            ))
        return out
