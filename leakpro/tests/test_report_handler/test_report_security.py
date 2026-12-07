#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Result ids/names cannot escape the output directory or inject LaTeX; pdflatex runs hardened (F-11)."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from pydantic import ValidationError

from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.metrics.attack_result import GIAResults
from leakpro.reporting import report_handler as report_module
from leakpro.reporting.latex import safe_figure_path, tex_escape
from leakpro.reporting.mia_result import MIAResult
from leakpro.reporting.minva_result import MinvResult
from leakpro.reporting.report_handler import ReportHandler
from leakpro.run import run_gia_attack
from leakpro.schemas import MinvResultSchema
from leakpro.utils.names import join_inside, safe_component

# Every kind of name the code and examples produce today (attack result names, MIA ids,
# MINV names/ids, synthetic-data prefixes, GIA experiment names, the LLM sweep report labels).
VALID_NAMES = [
    "RMIA", "LiRA", "MS-LiRA", "P-attack", "HopSkipJump", "RaMIA-agglomerative", "EZ-MIA",
    "RMIA-44136fa355b3678a", "LossTrajectory-0123456789abcdef", "Diff-Mi Attack Result",
    "PLGMI Image Metrics", "minv-plgmi-1234abcd", "diffmi-1234abcd", "LiRA[full]",
    "EZMIA[lora]-0123456789abcdef", "singling_out_n_cols_all_adults", "linkability", "GIA",
    "optunatrial3", "x" * 128,
]
INVALID_NAMES = [
    "", "../../x", "..", "/abs", "a/b", "a\\b", "\\input{x}", ".hidden", "a..b", "x" * 129,
    "trailing ", " leading", "a\x00b", "a\nb", "a$b", "a%b", "a{b}", None, 3,
]


@pytest.mark.parametrize("name", VALID_NAMES)
def test_safe_component_accepts_names_in_use(name: str) -> None:
    assert safe_component(name, "name") == name


@pytest.mark.parametrize("name", INVALID_NAMES)
def test_safe_component_rejects_unsafe_names(name: object) -> None:
    with pytest.raises(ValueError, match="Invalid name"):
        safe_component(name, "name")


def test_join_inside(tmp_path: Path) -> None:
    assert join_inside(tmp_path, "results", "RMIA-1") == os.path.join(tmp_path, "results", "RMIA-1")
    for parts in (("..", "x"), ("/etc",), ("a", "..", "..", "x")):
        with pytest.raises(ValueError, match="outside"):
            join_inside(tmp_path, *parts)
    # A symlink inside the base that points outside it does not lead out either.
    (tmp_path / "link").symlink_to(tmp_path.parent)
    with pytest.raises(ValueError, match="outside"):
        join_inside(tmp_path, "link", "x")


def test_results_and_data_objects_may_be_symlinks(tmp_path: Path) -> None:
    """``output_dir/results`` pointing to scratch storage, as on clusters, does not fail the save."""
    out, scratch = tmp_path / "out", tmp_path / "scratch"
    (scratch / "results").mkdir(parents=True)
    (scratch / "data_objects").mkdir()
    out.mkdir()
    (out / "results").symlink_to(scratch / "results")
    (out / "data_objects").symlink_to(scratch / "data_objects")
    result = _result()
    result.save(mock.Mock(attack_id="h"), str(out))
    assert (scratch / "results" / result.id / "result.txt").exists()
    assert (scratch / "data_objects" / "h.json").exists()


def _result(name: str = "RMIA") -> MIAResult:
    return MIAResult.from_full_scores(true_membership=np.array([0, 1, 1, 0]),
                                      signal_values=np.array([0.1, 0.9, 0.8, 0.3]), result_name=name)


def _saved_result_json(tmp_path: Path) -> Path:
    result = _result()
    result.save(mock.Mock(attack_id="hash123"), str(tmp_path / "out"))
    return tmp_path / "out" / "data_objects" / "hash123.json"


@pytest.mark.parametrize(("field", "value"), [("id", "../../x"), ("id", "/abs"), ("result_name", "a/b"),
                                              ("result_name", "\\input{x}")])
def test_load_rejects_unsafe_ids_and_names(tmp_path: Path, field: str, value: str) -> None:
    path = _saved_result_json(tmp_path)
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValidationError):
        MIAResult.load(str(path))


@pytest.mark.parametrize("name", ["RMIA", "LiRA[full]", "MS-LiRA"])
def test_load_accepts_valid_files(tmp_path: Path, name: str) -> None:
    result = _result(name)
    result.save(mock.Mock(attack_id="h"), str(tmp_path))
    loaded = MIAResult.load(str(tmp_path / "data_objects" / "h.json"))
    assert (loaded.result_name, loaded.id) == (name, result.id)
    assert (tmp_path / "results" / result.id / "result.txt").exists()


def test_constructor_rejects_unsafe_result_name() -> None:
    with pytest.raises(ValueError, match="result_name"):
        _result("../../x")


def test_result_name_leaves_room_for_the_id_hash() -> None:
    """The longest accepted result_name still gives a valid id; one more character is refused by name."""
    assert len(_result("x" * 111).id) == 128
    with pytest.raises(ValueError, match="Invalid result_name"):
        _result("x" * 112)


def test_safe_component_max_length() -> None:
    assert safe_component("abc", "name", max_length=3) == "abc"
    with pytest.raises(ValueError, match="1-2 letters"):
        safe_component("abc", "name", max_length=2)
    # max_length cannot raise the limit above what the pattern allows.
    with pytest.raises(ValueError, match="1-128 letters"):
        safe_component("x" * 129, "name", max_length=200)


def test_create_results_does_not_write_outside_the_report_dir(tmp_path: Path) -> None:
    """A result whose id was changed after loading (as examples/mia/llm_mia/sweep_report.py does)."""
    report_dir = tmp_path / "report"
    result = _result()
    result.id = "../../escaped"
    with pytest.raises(ValueError):
        MIAResult.create_results([result], save_dir=str(report_dir))
    assert not (tmp_path / "escaped").exists()
    assert not (tmp_path.parent / "escaped").exists()


def test_minv_names_and_ids_are_checked(tmp_path: Path) -> None:
    config = mock.Mock(model_dump=lambda: {})
    result = MinvResult.from_metrics("Diff-Mi Attack Result", "diffmi-1234abcd", config, {})
    result.save(None, str(tmp_path))
    assert (tmp_path / "results" / "diffmi-1234abcd" / "result.txt").exists()
    with pytest.raises(ValueError):
        MinvResult.from_metrics("Diff-Mi", "../x", config, {})
    with pytest.raises(ValidationError):
        MinvResultSchema(name="a/b", id="x", config={}, metrics={})


class _GiaConfig:
    attack_lr: float = 0.1


@pytest.mark.parametrize("name", ["../x", "/abs", "a/b"])
def test_gia_save_rejects_unsafe_names(tmp_path: Path, name: str) -> None:
    base = tmp_path / "base"
    base.mkdir()
    with pytest.raises(ValueError):
        GIAResults(images=False).save(name=name, path=str(base), config=_GiaConfig())
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["base"]


def test_run_gia_attack_rejects_unsafe_experiment_name_before_running(tmp_path: Path) -> None:
    attack = mock.Mock()
    with pytest.raises(ValueError, match="experiment_name"):
        run_gia_attack(attack, experiment_name="../x", path=str(tmp_path))
    attack.prepare_attack.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("raw", "escaped"), [
    ("\\", r"\textbackslash{}"), ("{", r"\{"), ("}", r"\}"), ("$", r"\$"), ("&", r"\&"), ("#", r"\#"),
    ("^", r"\textasciicircum{}"), ("_", r"\_"), ("%", r"\%"), ("~", r"\textasciitilde{}"),
    ("<", r"\textless{}"), (">", r"\textgreater{}"), ("|", r"\textbar{}"),
    ("\\input{/etc/passwd}", r"\textbackslash{}input\{/etc/passwd\}"), ("plain-Name 1.0", "plain-Name 1.0"),
])
def test_tex_escape(raw: str, escaped: str) -> None:
    assert tex_escape(raw) == escaped


def test_generated_tex_escapes_names_and_ids(mocker: mock.Mock) -> None:
    """Even a result that bypassed validation cannot inject LaTeX through its name or id."""
    table = {"TPR@10%FPR": 1, "TPR@1%FPR": 1, "TPR@0.1%FPR": 1, "TPR@0%FPR": 1}
    result = mocker.Mock(id="RMIA-\\input{/etc/passwd}", result_name="\\input{/etc/hostname}", fixed_fpr_table=table)
    latex = MIAResult._latex([result], save_dir=".", section_title="a_b\\input{x}")
    assert "\\input" not in latex
    assert r"\textbackslash{}input\{/etc/hostname\}" in latex
    assert r"\shortstack{\textbackslash{}input\{/etc/passwd\}}" in latex
    assert r"\subsection{a b\textbackslash{}input\{x\}}" in latex


@pytest.mark.parametrize("path", ["/etc/x.png", "../x.png", "a/../../x.png", "a}b.png", "a\\b.png", "a%b.png"])
def test_safe_figure_path_rejects(path: str) -> None:
    with pytest.raises(ValueError):
        safe_figure_path(path)


def _ehr_result() -> EHRResult:
    payload = {"record_linkage": {"hit_at_1": 0.5}, "x\\input{/etc/hostname}": {"rate": 0.25}}
    return EHRResult.build(result_name="record_linkage", payload=payload, config={})


def test_ehr_tex_escapes_names_and_metrics() -> None:
    tex = EHRResult.create_results([_ehr_result()], save_dir="")
    assert "record\\_linkage & record\\_linkage.hit\\_at\\_1 & 0.5000" in tex
    assert "\\input" not in tex
    assert "x\\textbackslash{}input\\{/etc/hostname\\}.rate" in tex


requires_pdflatex = pytest.mark.skipif(shutil.which("pdflatex") is None,
                                       reason="pdflatex not installed (CI installs texlive-latex-base)")


@requires_pdflatex
def test_report_compiles_with_relative_figures(tmp_path: Path) -> None:
    handler = ReportHandler(results=[_result("RMIA"), _result("LiRA[full]")], report_dir=str(tmp_path))
    handler.create_report()
    assert (tmp_path / "LeakPro_output.pdf").exists()
    tex = (tmp_path / "LeakPro_output.tex").read_text()
    assert str(tmp_path) not in tex
    log = (tmp_path / "LeakPro_output.log").read_text(errors="replace")
    assert "<ROC.png" in log  # "All results" figure
    assert log.count("/ROC.png") >= 2  # one per result folder


@requires_pdflatex
def test_pdflatex_cannot_read_files_outside_the_report_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Set by the caller, these would let paranoid mode accept absolute paths / widen the search.
    monkeypatch.setenv("TEXMFOUTPUT", "/")
    monkeypatch.setenv("TEXINPUTS", f"{tmp_path}//:")
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    marker = tmp_path / "outside.tex"
    marker.write_text("\\typeout{LEAKPRO-OUTSIDE-MARKER}\n")
    body = f"\\input{{/etc/hostname}}\\input{{{marker}}}\\input{{../outside}}"

    # Sanity check that the test means something: without the hardened environment TeX reads it.
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "t.tex").write_text(
        f"\\documentclass{{article}}\\begin{{document}}\\input{{{marker}}}\\end{{document}}")
    subprocess.run(["pdflatex", "-interaction", "nonstopmode", "t.tex"], cwd=tmp_path / "plain",  # noqa: S603,S607
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120, check=False)
    assert "LEAKPRO-OUTSIDE-MARKER" in (tmp_path / "plain" / "t.log").read_text(errors="replace")

    handler = ReportHandler(results=[_result()], report_dir=str(report_dir))
    handler._init_pdf()
    handler.latex_content += body
    handler._compile_pdf()
    log = (report_dir / "LeakPro_output.log").read_text(errors="replace")
    assert "LEAKPRO-OUTSIDE-MARKER" not in log
    assert "(/etc/hostname" not in log


def test_pdflatex_is_called_hardened_with_a_timeout(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    handler = ReportHandler(results=[_result()], report_dir=str(tmp_path))
    handler._init_pdf()
    with mock.patch.object(report_module.shutil, "which", return_value="/usr/bin/pdflatex"), \
            mock.patch.object(report_module.subprocess, "run",
                              side_effect=subprocess.TimeoutExpired("pdflatex", 300)) as run:
        handler._compile_pdf()
    args, kwargs = run.call_args
    assert args[0] == ["/usr/bin/pdflatex", "-no-shell-escape", "-interaction", "nonstopmode", "LeakPro_output.tex"]
    assert kwargs["env"]["openin_any"] == "p" and kwargs["env"]["openout_any"] == "p"
    assert kwargs["timeout"] == 300 and kwargs["cwd"] == str(tmp_path)
    assert "did not finish within 300 s" in caplog.text


@requires_pdflatex
def test_report_with_ehr_results_compiles(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    handler = ReportHandler(results=[_result(), _ehr_result()], report_dir=str(tmp_path))
    handler.create_report()
    assert (tmp_path / "LeakPro_output.pdf").exists()
    assert "PDF compiled" in caplog.text


def test_pdflatex_env_drops_tex_path_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXMFOUTPUT", "/")
    monkeypatch.setenv("TEXINPUTS", "/etc//:")
    monkeypatch.setenv("openin_any", "a")
    env = report_module.pdflatex_env()
    assert "TEXMFOUTPUT" not in env and "TEXINPUTS" not in env
    assert env["openin_any"] == "p" and env["openout_any"] == "p"
    assert env["PATH"] == os.environ["PATH"]


@pytest.mark.parametrize("failure", ["exit", "timeout"])
def test_failed_compile_leaves_no_pdf(tmp_path: Path, caplog: pytest.LogCaptureFixture, failure: str) -> None:
    """Neither a PDF from an earlier run nor a truncated one is left looking like this run's report."""
    pdf = tmp_path / "LeakPro_output.pdf"
    pdf.write_text("old report")

    def run(*args: object, **kwargs: object) -> subprocess.CompletedProcess:  # noqa: ARG001
        assert not pdf.exists()
        if failure == "timeout":
            pdf.write_text("truncated")
            raise subprocess.TimeoutExpired("pdflatex", 300)
        return subprocess.CompletedProcess(args, 1)

    handler = ReportHandler(results=[_result()], report_dir=str(tmp_path))
    handler._init_pdf()
    with mock.patch.object(report_module.shutil, "which", return_value="/usr/bin/pdflatex"), \
            mock.patch.object(report_module.subprocess, "run", side_effect=run):
        handler._compile_pdf()
    assert not pdf.exists()
    assert "no PDF report was written" in caplog.text


def test_compile_errors_with_a_pdf_are_a_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    def run(*args: object, **kwargs: object) -> subprocess.CompletedProcess:  # noqa: ARG001
        (tmp_path / "LeakPro_output.pdf").write_text("pdf")
        return subprocess.CompletedProcess(args, 1)

    handler = ReportHandler(results=[_result()], report_dir=str(tmp_path))
    handler._init_pdf()
    with mock.patch.object(report_module.shutil, "which", return_value="/usr/bin/pdflatex"), \
            mock.patch.object(report_module.subprocess, "run", side_effect=run):
        handler._compile_pdf()
    assert "the PDF report may be incomplete" in caplog.text
