r"""Text normalisation.

Two hazards are handled here:

ASCII escaping. source_records/ and source_records_censored/ are
written with ensure_ascii=True, so every å / ä / ö is the literal
ten-character sequence \\u00e4 on disk, while synthetic_records/ uses
real UTF-8. Reading with json.load + encoding="utf-8" already resolves
this, but any path that touches raw bytes (regex scans, byte-level copy
detectors) needs to go through :func: resolve_escapes first or a copy that did
happen will be reported as "no copying at all".

Censoring. source_records_censored/ replaces identifiers with
<<<NAME>>> -style tokens. Those tokens are identical boilerplate in every
record, so they carry zero discriminating information and are removed before
any comparison.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

# e.g. r"\u00e4" appearing as literal backslash-u in an already-decoded string
_ESCAPE_RE = re.compile(r"(?:\\u[0-9a-fA-F]{4})+|\\x[0-9a-fA-F]{2}")

_PLACEHOLDER_RE = re.compile(
    r"<<<\s*(?:NAME|DATE|LOC|ORG|NUMBER|OBJ|WRK|EVN|"
    r"PHONE_NUMBER|EMAIL)\s*>>>"
)

_WHITESPACE_RE = re.compile(r"\s+")

# Punctuation/quote characters that differ between export paths.
_PUNCT_RE = re.compile(r"[\"'’”“‘´`]+")
# Anything left that is not a word character or whitespace.
_REMAINING_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def has_escape_artefact(text: str) -> bool:
    r"""True if text still contains a literal \\u00e4 -style sequence."""
    return bool(_ESCAPE_RE.search(text))


def resolve_escapes(text: str) -> str:
    r"""Turn literal \\uXXXX / \\xXX sequences back into real characters.

    A no-op on already-clean text. Required whenever a string was obtained by
    reading file bytes rather than by json.load.
    """
    if not has_escape_artefact(text):
        return text

    def _u(m: re.Match) -> str:
        blob = m.group(0)
        out = []
        i = 0
        while i < len(blob):
            if blob[i] == "\\" and i + 1 < len(blob) and blob[i + 1] in "ux":
                width = 6 if blob[i + 1] == "u" else 4
                chunk = blob[i : i + width]
                try:
                    out.append(chr(int(chunk[2:], 16)))
                except ValueError:
                    out.append(chunk)
                i += width
            else:
                out.append(blob[i])
                i += 1
        return "".join(out)

    return _ESCAPE_RE.sub(_u, text)


def strip_placeholders(text: str) -> str:
    """Remove censoring tokens (identical boilerplate, zero information)."""
    return _PLACEHOLDER_RE.sub(" ", text)


def normalize_text(text: str, *, casefold: bool = True) -> str:
    """Escape-resolve -> NFC -> drop placeholders -> casefold -> de-quote -> collapse space.

    NFC is essential: the same Swedish string can be encoded with composed or
    decomposed code points depending on which side produced it.

    Sentence punctuation is deliberately kept, both sides use the same
    conventions, so it costs nothing and character n-grams like it.
    :func: normalize_words strips it when tokens are wanted.
    """
    if not text:
        return ""
    text = resolve_escapes(text)
    text = unicodedata.normalize("NFC", text)
    text = strip_placeholders(text)
    if casefold:
        text = text.casefold()
    text = _PUNCT_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def normalize_words(text: str) -> list[str]:
    """Whitespace token list after :func: normalize_text, punctuation removed."""
    normalized = normalize_text(text)
    if not normalized:
        return []
    normalized = _REMAINING_PUNCT_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized.split() if normalized else []


def join_sections(record_data: dict, *, separator: str = "\n") -> str:
    """Headings and bodies of every section, in document order."""
    parts: list[str] = []
    for note in record_data.get("notes", []):
        for section in note.get("sections", []):
            heading = str(section.get("heading", "") or "")
            content = str(section.get("content", "") or "")
            if heading:
                parts.append(heading)
            if content:
                parts.append(content)
    return separator.join(parts)


def sections_by_heading(record_data: dict) -> dict[str, list[str]]:
    """Heading -> normalised section bodies (concatenated across visits)."""
    buckets: dict[str, list[str]] = {}
    for note in record_data.get("notes", []):
        for section in note.get("sections", []):
            heading = str(section.get("heading", "") or "").strip()
            content = str(section.get("content", "") or "")
            if heading and content:
                buckets.setdefault(heading, []).append(content)
    return {h: " ".join(v) for h, v in buckets.items()}


def escape_stats(paths: Iterable[str]) -> dict[str, int]:
    """How many files still carry raw escape sequences on disk (provenance)."""

    escaped = 0
    total = 0
    for p in paths:
        total += 1
        raw_bytes = p.read_bytes()
        try:
            raw_bytes.decode("ascii")
            # pure ASCII => definitely escape-encoded if non-trivial content
            escaped += 1
        except UnicodeDecodeError:
            pass
    return {"files": total, "ascii_encoded": escaped}
