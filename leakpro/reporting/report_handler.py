#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Implementation of the Report module."""

import subprocess

from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.metrics.attack_result import GIAResults
from leakpro.reporting.audit_result import AuditResult, latex_escape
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

        # Results of other types render themselves (AuditResult), grouped by class in first-seen order.
        self.audit_result_types: dict[str, type] = {}

        self.results = []
        for res in results:
            name = res.__class__.__name__
            if isinstance(res, AuditResult) and name not in self.leakpro_types:
                self.audit_result_types.setdefault(name, res.__class__)
            else:
                assert isinstance(res, tuple(self.leakpro_types.values())), "not a registered result type"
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
                logger.info(f"Error in results all: {result_class}, {e}")

        for name, result_class in self.audit_result_types.items():
            results = [res for res in self.results if res.__class__.__name__ == name]
            try:
                self.pdf_results.setdefault(name, []).append(
                    result_class.create_results(results=results, save_dir=self.report_dir))
            except Exception as e:
                logger.info(f"Error in results all: {result_class}, {e}")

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
                self.latex_content += f"""\\section{{{result_type}}}"""
                for res in self.pdf_results[result_type]:
                    self.latex_content += res
        for name, result_class in self.audit_result_types.items():
            if self.pdf_results.get(name):
                self.latex_content += f"""\\section{{{latex_escape(result_class.report_title)}}}"""
                for res in self.pdf_results[name]:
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
        with open(f"{self.report_dir}/LeakPro_output.tex", "w") as f:
            f.write(self.latex_content)

        try:
            # Check if pdflatex is installed
            check = subprocess.check_output(["which", "pdflatex"], universal_newlines=True) # noqa: S607 S603
            if "pdflatex" not in check:
                logger.info("Could not find pdflatex installed\
                                 \nPlease install pdflatex with apt install texlive-latex-base")

            cmd = ["pdflatex", "-interaction", "nonstopmode", "LeakPro_output.tex"]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, cwd=f"{self.report_dir}") # noqa: S603
            proc.communicate()
            logger.info("PDF compiled")

        except Exception as e:
            logger.info(f"Could not compile PDF: {e}")
            logger.info("Make sure to install pdflatex with apt install texlive-latex-base")
