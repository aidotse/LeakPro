#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""LaTeX helpers shared by the report builders."""

import re

_TEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    # The default (OT1) font encoding prints these as other glyphs.
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    "|": r"\textbar{}",
}
_TEX_SPECIALS_RE = re.compile("|".join(re.escape(char) for char in _TEX_SPECIALS))


#: Characters allowed in a figure path given to ``\includegraphics``: what result ids may contain
#: plus ``/``. Nothing TeX would interpret, no absolute paths (checked separately).
_FIGURE_PATH_RE = re.compile(r"[A-Za-z0-9 ._\[\]/-]+")


def safe_figure_path(path: str) -> str:
    r"""Return ``path`` if it can be put into ``\includegraphics{...}`` unescaped, else raise.

    Report figures are referenced relative to the report directory: the hardened pdflatex run
    (``openin_any=p``) refuses absolute paths and ``..``.

    Args:
    ----
        path: Relative POSIX path of the figure.

    Returns:
    -------
        The unchanged path.

    """
    if (not _FIGURE_PATH_RE.fullmatch(path) or path.startswith("/")
            or ".." in path.split("/")):
        raise ValueError(f"Unsafe figure path for the LaTeX report: {path!r}")
    return path


def tex_escape(text: object) -> str:
    r"""Escape LaTeX special characters so ``text`` is printed literally.

    Every interpolated string in a ``.tex`` file must go through this: names and ids can come
    from result files written by someone else, and ``\input{...}`` would otherwise be executed.

    Args:
    ----
        text: Raw text (non-strings are converted with ``str``).

    Returns:
    -------
        Text safe to inline in a LaTeX document.

    """
    return _TEX_SPECIALS_RE.sub(lambda m: _TEX_SPECIALS[m.group(0)], str(text))
