"""EVALUATION SIDE. The only module allowed to read the answer key.

Nothing under leakpro.ehr_engine.attacks may import this, enforced by
tests/test_no_lineage_leak.py.

Ground truth is built by reading the raw synthetic records (lineage intact)
and resolving profile ids to mock record ids through the shipped bridge file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .loader import _list_json, read_json

BRIDGE_FILENAME = "profile_id_to_source_ehr_id.json"


@dataclass
class GroundTruth:
    """Answer key, keyed by synthetic record id."""

    data_dir: Path
    # synthetic record_id -> set of mock record_ids
    profile_parents: dict[str, set[str]] = field(default_factory=dict)
    story_parents: dict[str, set[str]] = field(default_factory=dict)
    # synthetic record_id -> set of opaque mock note ids
    note_parents: dict[str, set[str]] = field(default_factory=dict)
    # synthetic record_id -> set of opaque mock section ids
    section_parents: dict[str, set[str]] = field(default_factory=dict)
    # synthetic record_id -> set of clinician keys ("profession|full name")
    clinician_parents: dict[str, set[str]] = field(default_factory=dict)
    # synthetic note_id -> set of real clinicians who authored the mock
    # notes that section drew from. This is route 5's target: the record-level
    # set above is 19-21 of 23 and therefore not a usable label.
    clinician_note_truth: dict[str, set[str]] = field(default_factory=dict)
    # synthetic record_id -> raw profile-id form of the profile parents
    profile_parents_raw: dict[str, set[str]] = field(default_factory=dict)
    mock_record_ids: list[str] = field(default_factory=list)
    bridge: dict[str, str] = field(default_factory=dict)
    unresolved: dict[str, int] = field(default_factory=dict)

    @property
    def n_synthetic(self) -> int:
        """Number of synthetic records keyed in the profile table."""
        return len(self.profile_parents)

    @property
    def n_profile_links(self) -> int:
        """Total synthetic-to-mock profile parent links."""
        return sum(len(v) for v in self.profile_parents.values())

    @property
    def n_story_links(self) -> int:
        """Total synthetic-to-mock story parent links."""
        return sum(len(v) for v in self.story_parents.values())

    @property
    def n_clinician_links(self) -> int:
        """Total clinician identity links across practitioners."""
        return sum(len(v) for v in self.clinician_parents.values())

    @property
    def n_clinician_note_links(self) -> int:
        """Total note-author truth links, keyed by note."""
        return sum(len(v) for v in self.clinician_note_truth.values())

    def clinician_degree(self) -> dict[str, int]:
        """Clinician key -> how many synthetic notes claim it as an author."""
        degree: dict[str, int] = {}
        for keys in self.clinician_note_truth.values():
            for k in keys:
                degree[k] = degree.get(k, 0) + 1
        return degree

    def profile_degree(self) -> dict[str, int]:
        """Mock record_id -> how many synthetic records claim it as a parent."""
        degree: dict[str, int] = {}
        for parents in self.profile_parents.values():
            for p in parents:
                degree[p] = degree.get(p, 0) + 1
        return degree

    def story_degree(self) -> dict[str, int]:
        """Mock record_id -> how many synthetic records claim it as a story parent."""
        degree: dict[str, int] = {}
        for parents in self.story_parents.values():
            for p in parents:
                degree[p] = degree.get(p, 0) + 1
        return degree

    def degree_of(self, mock_ids: set[str]) -> list[int]:
        """Degree-weighted sampling weights for a candidate pool."""
        prof = self.profile_degree()
        return [prof.get(m, 0) for m in sorted(mock_ids)]

    def to_summary(self) -> dict[str, Any]:
        """Counts only -- safe for results files; exposes no ids."""
        return {
            "n_synthetic": self.n_synthetic,
            "n_mock": len(self.mock_record_ids),
            "n_profile_links": self.n_profile_links,
            "n_story_links": self.n_story_links,
            "n_clinician_links": self.n_clinician_links,
        "n_clinician_note_links": self.n_clinician_note_links,
        "n_clinician_note_targets": len(self.clinician_note_truth),
        "n_distinct_clinicians": len({c for v in self.clinician_note_truth.values() for c in v}),
            "n_note_links": sum(len(v) for v in self.note_parents.values()),
            "n_section_links": sum(len(v) for v in self.section_parents.values()),
            "unresolved": dict(self.unresolved),
        }


def _clinician_key(note: dict) -> str:
    """Canonical clinician identity: ``"<profession>|<name>"``, lowercased.

    Synthetic notes carry a pseudonymised author name, so only the mock side can name the author.
    """
    return (
        f"{str(note.get('author_profession', '')).lower()}|"
        f"{str(note.get('author_name', '')).lower()}"
    )


def _load_bridge(data_dir: Path) -> dict[str, str]:
    path = data_dir / BRIDGE_FILENAME
    if not path.exists():
        return {}
    payload = read_json(path)
    if isinstance(payload, dict) and "profile_id_to_source_ehr_id" in payload:
        payload = payload["profile_id_to_source_ehr_id"]
    if not isinstance(payload, dict):
        raise ValueError(f"unexpected bridge shape in {path}")
    return {str(k): str(v) for k, v in payload.items()}


def load_ground_truth(data_dir: Path) -> GroundTruth: # noqa: C901, PLR0912
    """Build the answer key from the raw synthetic records."""
    data_dir = Path(data_dir)
    gt = GroundTruth(data_dir=data_dir)
    gt.bridge = _load_bridge(data_dir)

    mock_dir = data_dir / "source_records"
    # The mock filename is patient_XXXXX, but the record's own id is a UUID
    # inside the file; prefer the in-file record_id, fall back to the stem.
    # We also index each mock note's author, because route 5's answer key is
    # "which real clinician wrote this?" and that only lives on the mock side.
    mock_authors: dict[str, str] = {}
    for path in _list_json(mock_dir):
        raw = read_json(path)
        rid = raw.get("record_id") or path.stem
        gt.mock_record_ids.append(str(rid))
        for note in raw.get("notes") or []:
            mock_authors[str(note.get("note_id"))] = _clinician_key(note)
    mock_set = set(gt.mock_record_ids)

    bridge_missing = 0
    for path in _list_json(data_dir / "synthetic_records"):
        raw = read_json(path)
        rid = str(raw.get("record_id") or path.stem)
        profile = raw.get("patient_profile", {}) or {}

        raw_parents = [str(x) for x in profile.get("parent_patient_keys", [])]
        gt.profile_parents_raw[rid] = set(raw_parents)
        resolved: set[str] = set()
        for pid in raw_parents:
            target = gt.bridge.get(pid, pid)
            if target in mock_set:
                resolved.add(target)
            else:
                bridge_missing += 1
        gt.profile_parents[rid] = resolved

        story: set[str] = set()
        for sid in raw.get("main_story_source_ehrs", []) or []:
            sid = str(sid)
            target = gt.bridge.get(sid, sid)
            if target in mock_set:
                story.add(target)
            else:
                story.add(sid) # already an EHR id or unresolvable
        gt.story_parents[rid] = story

        note_ids: set[str] = set()
        section_ids: set[str] = set()
        for note in raw.get("notes", []) or []:
            note_ids.update(str(x) for x in note.get("original_note_ids", []) or [])
            for sec in note.get("sections", []) or []:
                section_ids.update(
                    str(x) for x in sec.get("original_section_ids", []) or []
                )
        gt.note_parents[rid] = note_ids
        gt.section_parents[rid] = section_ids

        clinicians: set[str] = set()
        for _profession, staff_list in (raw.get("staff_by_profession") or {}).items():
            for staff in staff_list or []:
                clinicians.update(
                    str(x) for x in staff.get("parent_staff_keys", []) or []
                )
        gt.clinician_parents[rid] = clinicians

        # Route 5: <mock note_id>_<section idx> on every synthetic section.
        for note in raw.get("notes", []) or []:
            keys: set[str] = set()
            for sec in note.get("sections") or []:
                for ref in sec.get("author_inspiration_section_ids") or []:
                    mock_note_id = str(ref).rsplit("_", 1)[0]
                    author = mock_authors.get(mock_note_id)
                    if author:
                        keys.add(author)
            gt.clinician_note_truth[str(note.get("note_id"))] = keys

    gt.unresolved["profile_ids_without_bridge_target"] = bridge_missing
    return gt
