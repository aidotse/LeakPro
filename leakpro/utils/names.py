#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Checks for names that end up in file paths (result ids, result names, experiment names).

Result ids and names are written into directory names and read back from result files that may
come from someone else, so they are restricted to a single, harmless path component.
"""

import os
import re
from pathlib import Path

from leakpro.utils.import_helper import Union

#: One path component: starts with a letter or digit, then letters, digits, ``.``, ``_``, ``-``,
#: spaces and square brackets, at most 128 characters, no trailing space. Spaces appear in real
#: result names ("Diff-Mi Attack Result"), brackets in the LLM sweep report ("LiRA[full]").
#: Never ``/``, ``\``, NUL or other control characters, never a leading dot.
SAFE_COMPONENT_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9 ._\[\]-]{0,126}[A-Za-z0-9._\[\]-])?")

#: Longest name ``SAFE_COMPONENT_RE`` accepts.
MAX_COMPONENT_LENGTH = 128


def safe_component(value: object, field: str, max_length: int = MAX_COMPONENT_LENGTH) -> str:
    """Return ``value`` if it is a safe single path component, else raise ``ValueError``.

    Args:
    ----
        value: The name to check.
        field: What the name is (used in the error message).
        max_length: Longest allowed name, at most ``MAX_COMPONENT_LENGTH``. Lower it for a name
            that will get a suffix appended, so the combined name still passes the check.

    Returns:
    -------
        The unchanged name.

    """
    max_length = min(max_length, MAX_COMPONENT_LENGTH)
    if (not isinstance(value, str) or not SAFE_COMPONENT_RE.fullmatch(value) or ".." in value
            or len(value) > max_length):
        raise ValueError(
            f"Invalid {field} {value!r}: use 1-{max_length} letters, digits, spaces, '.', '_', '-', '[' or ']', "
            "starting with a letter or digit, without '..'"
        )
    return value


def join_inside(base: Union[str, os.PathLike], *parts: Union[str, os.PathLike]) -> str:
    """Join ``parts`` onto ``base`` and make sure the result stays inside ``base``.

    Symlinks and ``..`` are resolved before the check, so neither can lead out of ``base``.
    ``base`` itself may be a symlink (e.g. ``results`` pointing to scratch storage): give the
    deepest fixed directory as ``base`` and only the untrusted names as ``parts``.

    Args:
    ----
        base: The directory the result must stay in.
        *parts: Path components to append.

    Returns:
    -------
        The joined path (not resolved, so relative bases stay relative).

    """
    joined = os.path.join(base, *parts)
    root = Path(base).resolve()
    target = Path(joined).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Path {joined!r} is outside {str(base)!r}")
    return joined
