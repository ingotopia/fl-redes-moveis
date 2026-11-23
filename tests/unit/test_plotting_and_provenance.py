"""Plotting style registry and provenance helpers."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from fl_downlink import plotting as p
from fl_downlink import provenance as pv


def test_every_style_is_identifiable_without_colour():
    for registry in (p.MODEL_STYLES, p.POLICY_STYLES, p.SCENARIO_STYLES):
        signatures = {(str(s["linestyle"]), s["marker"], s["markerfacecolor"]) for s in registry.values()}
        assert len(signatures) == len(registry)


def test_palette_is_okabe_ito_without_yellow():
    assert set(p.CATEGORICAL_ORDER) <= set(p.OKABE_ITO.values())
    assert p.OKABE_ITO["yellow"] not in p.CATEGORICAL_ORDER


def test_frozen_and_updated_variants_share_colour():
    assert p.model_style("mlp_fedavg_frozen")["color"] == p.model_style("mlp_fedavg_updated")["color"]
    assert p.model_style("mlp")["label"] == "MLP FedAvg (frozen)"


def test_save_figure_writes_vector_pdf_png_and_table(tmp_path):
    with p.styled():
        fig, ax = p.figure()
        ax.plot([1, 2], [3, 4], **p.model_style("persistence"))
        paths = p.save_figure(fig, tmp_path / "example", data=pd.DataFrame({"x": [1, 2], "y": [3, 4]}))
    suffixes = sorted(path.suffix for path in paths)
    assert suffixes == [".csv", ".pdf", ".png"]
    assert (tmp_path / "example.pdf").read_bytes()[:4] == b"%PDF"


def test_strip_comments_keeps_code_and_magics():
    source = "%matplotlib inline\nx = 1  # comment\n# whole line\ns = '# not a comment'\n!ls -la\n"
    assert pv.strip_comments(source) == "%matplotlib inline\nx = 1\ns = '# not a comment'\n!ls -la"


def test_notebook_fingerprint_ignores_markdown_and_comments(tmp_path):
    def notebook(cells):
        return {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}

    code = {"cell_type": "code", "source": ["y = 2  # dois\n"], "outputs": [], "execution_count": 1, "metadata": {}}
    a = tmp_path / "a.ipynb"
    a.write_text(json.dumps(notebook([code])))
    translated = dict(code, source=["y = 2  # two\n"])
    b = tmp_path / "b.ipynb"
    b.write_text(json.dumps(notebook([{"cell_type": "markdown", "source": ["# Title"], "metadata": {}}, translated])))
    assert pv.notebook_code_fingerprint(a) == pv.notebook_code_fingerprint(b)
    changed = dict(code, source=["y = 3\n"])
    c = tmp_path / "c.ipynb"
    c.write_text(json.dumps(notebook([changed])))
    assert pv.notebook_code_fingerprint(a) != pv.notebook_code_fingerprint(c)


def test_protocol_digest_changes_with_any_byte(tmp_path):
    (tmp_path / "pytorchexample" / "data").mkdir(parents=True)
    (tmp_path / "pytorchexample" / "models").mkdir()
    for relative in pv.PROTOCOL_V1_FILES:
        (tmp_path / relative).write_text("x = 1\n")
    before = pv.protocol_digest_v1(tmp_path)
    (tmp_path / "pytorchexample" / "task.py").write_text("x = 1  # comment\n")
    assert pv.protocol_digest_v1(tmp_path) != before


def test_application_digest_depends_on_path_separator(tmp_path):
    (tmp_path / "pytorchexample").mkdir()
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    (tmp_path / "pytorchexample" / "a.py").write_text("pass\n")
    assert pv.application_digest(tmp_path, ["x"], "/") != pv.application_digest(tmp_path, ["x"], "\\")
