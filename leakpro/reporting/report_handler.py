#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Implementation of the Report module."""

import os
import shutil
import subprocess
from pathlib import Path

from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.metrics.attack_result import GIAResults
from leakpro.reporting.latex import tex_escape
from leakpro.reporting.mia_result import MIAResult
from leakpro.risk.render import to_latex
from leakpro.risk.schemas import RiskAssessment
from leakpro.synthetic_data_attacks.inference_utils import InferenceResults
from leakpro.synthetic_data_attacks.linkability_utils import LinkabilityResults
from leakpro.synthetic_data_attacks.singling_out_utils import SinglingOutResults
from leakpro.utils.import_helper import Optional, Self, Union
from leakpro.utils.logger import logger

ResultList = Union[list[MIAResult],
                    list[GIAResults],
                    list[SinglingOutResults],
                    list[InferenceResults],
                    list[LinkabilityResults],
                    list[EHRResult]
                    ]

# Report Handler
class ReportHandler():
    """Implementation of the report handler."""

    def __init__(self:Self, results:ResultList, report_dir: str,
                 risk_assessment: Optional[RiskAssessment] = None) -> None:
        logger.info("Initializing report handler...")

        self.report_dir = report_dir
        logger.info(f"report_dir set to: {self.report_dir}")

        # Optional use-case risk assessment, produced by leakpro.risk.assess_risk. run_audit builds
        # its own ReportHandler and knows nothing about risk, so this is only populated when the
        # caller constructs the handler directly.
        self.risk_assessment = risk_assessment

        self.pdf_results = {}
        self.leakpro_types = {"MIAResult" : MIAResult,
                              "GIAResults" : GIAResults,
                              "SinglingOutResults" : SinglingOutResults,
                              "InferenceResults" : InferenceResults,
                              "LinkabilityResults" : LinkabilityResults,
                              "EHRResult" : EHRResult}

        # Initiate empty lists for the different types of LeakPro attack types
        for key in self.leakpro_types:
            self.pdf_results[key] = []

        self.results = []
        for res in results:
            assert isinstance(
                res,
                (MIAResult, GIAResults, InferenceResults, LinkabilityResults, SinglingOutResults, EHRResult),
            ), "not a registered result type"
            self.results.append(res)

    def create_results(self:Self) -> None:
        """Result method to group all attacks."""

        for result_type in self.leakpro_types:
            try:
            # Get all results of type result_type
                results = [res for res in self.results if res.__class__.__name__ == result_type]

                # If no results of type "result_type" is found, skip to next result_type
                if not results:
                    logger.info(f"No results of type {result_type} found.")
                    continue

                result_class = self.leakpro_types[result_type]
                assert hasattr(result_class, "create_results"), f"No create_results in result class {result_class}."
                assert callable(result_class.create_results), f" create_results is not callable in result class {result_class}."

                # Create all results
                latex_results = result_class.create_results(results=results, save_dir=self.report_dir)
                self.pdf_results[result_type].append(latex_results)

            except Exception as e:
                logger.warning(f"Could not add {result_type} results to the report: {e}")

    def create_report(self:Self) -> None:
        """Method to create PDF report."""

        assert self.results, "No results found. Please run the audit first."
        assert self.report_dir, "No report directory found. Please set the report directory first."

        self.create_results()

        # Create initial part of the document.
        self._init_pdf()

        # Risk assessment first: it frames the attack results that follow.
        if self.risk_assessment is not None:
            self.latex_content += to_latex(self.risk_assessment)

        # Append all results to the document
        for result_type in self.leakpro_types:
            if len(self.pdf_results[result_type]) > 0:
                self.latex_content += f"""\\section{{{tex_escape(result_type)}}}"""
                for res in self.pdf_results[result_type]:
                    self.latex_content += res

        # Compile the PDF
        self._compile_pdf()

    def _init_pdf(self:Self) -> None:
        self.latex_content = """
        \\documentclass{article}
        \\usepackage{tabularx}
        \\usepackage{graphicx}
        \\usepackage{graphics}
        \\begin{document}
        """

    def _compile_pdf(self:Self) -> None:
        """Method to compile PDF."""

        self.latex_content += """
        \\end{document}
        """
        with open(os.path.join(self.report_dir, TEX_FILE), "w") as f:
            f.write(self.latex_content)

        # A PDF left over from an earlier run would look like this run's report if compiling fails.
        pdf_path = os.path.join(self.report_dir, PDF_FILE)
        log_path = os.path.join(self.report_dir, "LeakPro_output.log")
        Path(pdf_path).unlink(missing_ok=True)

        pdflatex = shutil.which("pdflatex")
        if pdflatex is None:
            logger.info("Could not find pdflatex. Please install it with apt install texlive-latex-base")
            return
        try:
            proc = subprocess.run(  # noqa: S603
                [pdflatex, *PDFLATEX_ARGS, TEX_FILE],
                cwd=self.report_dir,
                env=pdflatex_env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=PDFLATEX_TIMEOUT,
                check=False,
            )
        except subprocess.TimeoutExpired:
            Path(pdf_path).unlink(missing_ok=True)  # may be truncated
            logger.error(f"pdflatex did not finish within {PDFLATEX_TIMEOUT} s and was stopped; no PDF report "
                         f"was written. See {log_path}.")
            return
        except OSError as e:
            logger.error(f"Could not run pdflatex: {e}")
            return
        if not os.path.exists(pdf_path):
            logger.error(f"pdflatex failed (exit code {proc.returncode}); no PDF report was written. See {log_path}.")
            return
        if proc.returncode != 0:
            # nonstopmode carries on past most errors, so the PDF exists but may be damaged in places.
            logger.warning(f"pdflatex reported errors (exit code {proc.returncode}); the PDF report may be "
                           f"incomplete. See {log_path}.")
            return
        logger.info("PDF compiled")


#: Name of the generated LaTeX file inside the report directory.
TEX_FILE = "LeakPro_output.tex"

#: Seconds pdflatex may run before it is stopped.
PDFLATEX_TIMEOUT = 300

#: Name of the PDF pdflatex writes next to ``TEX_FILE``.
PDF_FILE = "LeakPro_output.pdf"

#: No shell escape, never wait for input. Not ``-halt-on-error``: file access is limited by
#: ``pdflatex_env`` instead, and a LaTeX error in one section should not lose the whole report.
PDFLATEX_ARGS = ("-no-shell-escape", "-interaction", "nonstopmode")

#: Variables that widen where TeX reads or writes (``TEXMFOUTPUT=/`` would let paranoid mode
#: accept absolute paths); left out of pdflatex's environment so it uses its installed defaults.
_TEX_PATH_VARIABLES = ("TEXINPUTS", "TEXMFOUTPUT", "TEXMFHOME", "TEXMFVAR", "TEXMFCONFIG", "TEXMFCNF",
                       "TEXMFLOCAL", "TEXMF", "TEXMFDOTDIR", "TEXMFSYSVAR", "TEXMFSYSCONFIG", "TEXMFAUXTREES",
                       "BIBINPUTS", "BSTINPUTS", "TFMFONTS", "T1FONTS", "VFFONTS", "ENCFONTS", "TEXFONTMAPS",
                       "TEXPSHEADERS", "TEXPOOL", "TEXFORMATS", "MFINPUTS", "MPINPUTS", "openin_any",
                       "openout_any", "shell_escape", "shell_escape_commands")


def pdflatex_env() -> dict:
    r"""Environment for pdflatex: TeX may only read and write files below the report directory.

    ``openin_any=p`` / ``openout_any=p`` ("paranoid") make TeX refuse absolute paths, ``..`` and
    dot files, so ``\input{/etc/passwd}`` in a report cannot pull local files into the PDF.
    Variables that change TeX's search or output paths are dropped from the caller's environment,
    so files TeX finds through its own installed search paths (packages, fonts) still load but a
    ``TEXMFOUTPUT`` or ``TEXINPUTS`` set by the caller cannot widen what it reads.
    """
    env = {key: value for key, value in os.environ.items() if key not in _TEX_PATH_VARIABLES}
    return {**env, "openin_any": "p", "openout_any": "p"}
