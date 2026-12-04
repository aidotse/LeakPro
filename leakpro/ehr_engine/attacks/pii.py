"""Identity-token leakage: whether synthetic text carries source PII.

The other families ask whether a synthetic record resembles its source well
enough to be ranked against it. This one asks a cruder and more consequential
question: does the synthetic record say the quiet part out loud, a name, a
personal identity number, a birth date, a contact detail that belongs to
somebody real?

Detection is a gazetteer plus regexes, not a trained NER model. Each name
in this corpus comes from a closed roster the cohort's own
personal_information and author fields, so matching that roster is precise
and needs no model to generalize. The alternative was fine-tuning a Swedish
BERT on the redaction markers in source_records_censored/. That corpus was
measured against each record's own uncensored identity block and the markers
are unusable as labels: of 4,512 <<<NAME>>> spans only 14% are names. The
rest are astma (474x), Pupiller (300x), ena (206x), the redactor
matched substrings of a name list and caught Swedish common words. Training on
it would have taught a model to tag astma as a person.

This module never reads the answer key. Candidate ownership of a name comes
from the candidate records themselves, which the adversary can see. Whether a
scored candidate is the right parent is resolved by the runner, which holds
the lineage. That keeps the wall in :mod: leakpro.ehr_engine.data.strip intact by
construction rather than by discipline.

Measured on the sampled simulation, the summary is that this attack
finds nothing: zero personal identity numbers, zero e-mail addresses, zero
shared dates and zero shared telephone numbers in synthetic text and the only
names that appear are the synthetic record's own re-drawn profile name. The
value of running it is that this is now shown rather than assumed.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence

from leakpro.ehr_engine.data.canonical import CanonicalRecord

# Swedish personal identity number: 10 or 12 digits with the mandatory
# separator. The separator is required on purpose every real example in the
# source corpus has one and leaving it optional let lab values like
# 1 10^9 and long integers through as matches.
PERSONNUMMER = re.compile(r"\b(?:19|20)?\d{6}-\d{4}\b")

# ISO date, the format every timestamp in this sample uses.
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")

# E-mail. Trailing sentence punctuation sits outside the match.
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[A-Za-z]{2,}\b")

# Swedish telephone number: national prefix 0 or international +46.
PHONE = re.compile(r"\b(?:\+46|0)[\d][\d\s()-]{6,}\d\b")

# Minimum digits for a phone match. Anything shorter is a measurement.
MIN_PHONE_DIGITS = 7

# Report order, most identifying first.
LABELS: tuple[str, ...] = (
    "person_name",
    "personnummer",
    "date",
    "email",
    "phone",
)

# Label -> the field it is read from on a canonical record.
_SOURCE_FIELDS = {
    "person_name": "patient.attributes.first_name/last_name, practitioners.display_name",
    "personnummer": "free text",
    "date": "free text",
    "email": "free text",
    "phone": "free text",
}


def _digits(text: str) -> int:
    return sum(1 for ch in text if ch.isdigit())

# ---------------- gazetteer ----------------

class NameIndex:
    """Matcher over a closed roster of person names.

    Longest-first alternation is what makes multi-token names win: given
    Eva-Lena and Eva in the roster, the alternation needs to try the longer
    form first or Eva-Lena would match as Eva and lose the surname.

    A closed roster is the right tool here because the threat model is span
    collision within this cohort. It does not generalize to a name the roster
    has not seen, which is the accepted limitation, see the module docstring.
    """

    def __init__(self, names: Iterable[str]) -> None:
        unique = {n.strip() for n in names if n and n.strip()}
        self.names: tuple[str, ...] = tuple(sorted(unique, key=lambda s: (-len(s), s)))
        self._pattern: re.Pattern[str] | None = (
            re.compile(r"\b(?:" + "|".join(re.escape(n) for n in self.names) + r")\b")
            if self.names
            else None
        )

    def __len__(self) -> int:
        """Number of protected names."""
        return len(self.names)

    def __bool__(self) -> bool:
        """Truthy when a matcher pattern is active."""
        return self._pattern is not None

    def find(self, text: str) -> frozenset[str]:
        """Protected names of this matcher found in text."""
        if not self._pattern or not text:
            return frozenset()
        return frozenset(m.group(0) for m in self._pattern.finditer(text))


def record_names(record: CanonicalRecord) -> set[str]:
    """Each person name a canonical record identifies: patient and authors.

    Both are collected because both are identifying. A synthetic narrative that
    names the treating clinician has leaked something, even when it never
    names the patient.
    """
    out: set[str] = set()
    attrs = getattr(record.patient, "attributes", None) or {}
    for key in ("first_name", "last_name"):
        value = attrs.get(key)
        if isinstance(value, str) and value.strip():
            out.add(value.strip())
    for practitioner in getattr(record, "practitioners", {}).values():
        name = getattr(practitioner, "display_name", None)
        if name and str(name).strip():
            out.add(str(name).strip())
    return out


def build_name_index(records: Sequence) -> NameIndex:
    """Roster of every name the candidate corpus identifies.

    Candidates are what an adversary is choosing among, so their identities are
    in scope. Queries are deliberately not included: putting the synthetic
    records own names into the matcher would let a query match itself.
    """
    names: set[str] = set()
    for record in records:
        names |= record_names(record)
    return NameIndex(names)

# -------------------------- detection ----------------------------------

def detect_pii(text: str, names: NameIndex) -> dict[str, frozenset[str]]:
    """Every identity token in text, bucketed by type.

    Returned as sets rather than positions: the attack cares whether a token
    is present and shared, not where it sat in the sentence.
    """
    out: dict[str, set[str]] = {label: set() for label in LABELS}
    if text:
        out["person_name"] = set(names.find(text))
        out["personnummer"] = set(PERSONNUMMER.findall(text))
        out["date"] = set(ISO_DATE.findall(text))
        out["email"] = set(EMAIL.findall(text))
        out["phone"] = {
            m for m in PHONE.findall(text) if _digits(m) >= MIN_PHONE_DIGITS
        }
    return {label: frozenset(values) for label, values in out.items()}


def _inventory(records: Sequence, names: NameIndex) -> dict[str, Any]:
    """Per-type token census for one corpus, plus how many records touch it."""
    counts = dict.fromkeys(LABELS, 0)
    distinct: dict[str, set[str]] = {label: set() for label in LABELS}
    records_touched = dict.fromkeys(LABELS, 0)

    for record in records:
        found = detect_pii(record.text, names)
        for label in LABELS:
            values = found[label]
            counts[label] += len(values)
            distinct[label] |= set(values)
            if values:
                records_touched[label] += 1

    return {
        "occurrences": counts,
        "distinct": {label: len(v) for label, v in distinct.items()},
        "records_touched": records_touched,
        "tokens": {label: sorted(v) for label, v in distinct.items()},
    }


def _score(
    a: Mapping[str, frozenset[str]], b: Mapping[str, frozenset[str]]
) -> int:
    """Shared token count across every PII type.

    Weights are identical on purpose: each of these tokens, if shared, is an
    identity collision of the same kind. A weighted score would be a tuning
    knob nobody could justify to a client.
    """
    return sum(len(a.get(label, frozenset()) & b.get(label, frozenset())) for label in LABELS)



# -------------------------- report --------------------------

def pii_report(
    queries: Sequence,
    candidates: Sequence,
    *,
    names: NameIndex | None = None,
    top_per_query: int = 3,
) -> dict[str, Any]:
    """Inventory both corpora and score every query against every candidate.

    The scores are returned sparsely, only non-zero pairs, because a dense
    251x450 matrix would dominate results.json while adding nothing: a
    zero-score candidate contributed no identity token and can never change an
    attribution.

    attribution is deliberately not computed here. Whether a candidate is
    the query's parent is the answer key and this module do not read it.
    The runner does that with the sparse scores below.
    """
    names = names if names is not None else build_name_index(candidates)

    source_inventory = _inventory(candidates, names)
    synthetic_inventory = _inventory(queries, names)

    # Which tokens exist in both corpora? A token only links anything if it is
    # present on each side, so the shared set is the whole attack surface.
    # Roster-restricted on purpose: a name that belongs to nobody in the
    # candidate corpus is not source PII however often it appears, so it is
    # not reported as shared.
    shared: dict[str, list[str]] = {}
    for label in LABELS:
        a = set(synthetic_inventory["tokens"][label])
        b = set(source_inventory["tokens"][label])
        shared[label] = sorted(a & b)

    query_tokens = [detect_pii(r.text, names) for r in queries]
    candidate_tokens = [detect_pii(r.text, names) for r in candidates]
    # A candidate's full identity is what its text says plus the name on its
    # own record header: an adversary reading the journal sees the patient name
    # whether or not the narrative repeats it.
    candidate_identity = [
        {
            **candidate_tokens[j],
            "person_name": candidate_tokens[j]["person_name"]
            | frozenset(record_names(candidates[j])),
        }
        for j in range(len(candidates))
    ]

    nonzero: dict[str, dict[str, int]] = {}
    rows: list[dict[str, Any]] = []
    n_with_any = 0

    for i, query in enumerate(queries):
        own = query_tokens[i]
        scored = [
            (score, candidate.record_id)
            for j, candidate in enumerate(candidates)
            if (score := _score(own, candidate_identity[j])) > 0
        ]
        if not scored:
            continue

        n_with_any += 1
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        nonzero[query.record_id] = {cid: s for s, cid in scored}
        rows.append(
            {
                "query_id": query.record_id,
                "score": scored[0][0],
                "n_candidates_scored": len(scored),
                "top_candidates": [
                    {"candidate_id": cid, "score": s}
                    for s, cid in scored[:top_per_query]
                ],
                "tokens": {label: sorted(own[label]) for label in LABELS},
            }
        )

    return {
        "n_queries": len(queries),
        "n_candidates": len(candidates),
        "gazetteer": {
            "n_names": len(names),
            "source": _SOURCE_FIELDS["person_name"],
            "note": (
                "closed roster: exact match against the candidate corpus's own "
                "patient and author names; a name outside the roster is not found"
            ),
        },
        "in_synthetic": {k: v for k, v in synthetic_inventory.items() if k != "tokens"},
        "in_source": {k: v for k, v in source_inventory.items() if k != "tokens"},
        "shared_tokens": shared,
        "n_queries_with_any_score": n_with_any,
        "fraction_queries_with_any_score": (
            n_with_any / len(queries) if queries else 0.0
        ),
        "nonzero_scores": nonzero,
        "per_query": rows,
        "label_order": list(LABELS),
    }
