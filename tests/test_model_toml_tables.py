"""Les écrivains ligne à ligne de model.toml insèrent leurs clés AVANT la première
section : ajoutée en fin de fichier, une clé tombe dans la dernière table
(`[sampling]`, `[sampling.no_think]`) et disparaît du niveau racine (vérifié le
2026-11-30 : `unloadable` lu comme `sampling.no_think.unloadable`)."""

from __future__ import annotations

import tomllib

import pytest

from loom.runtime.model_toml import insert_top_level
from loom.setup.cli import (
    _set_model_cache_isolation,
    _set_model_context,
    _set_model_placement,
    _set_model_threads,
    _set_model_ubatch,
)
from loom.setup.placement import Placement
from loom.web.routes.model_admin import _mark_unloadable

SRC = (
    'repo = "r"\nn_layers = 64\n\n[sampling]\ntop_k = 20\n\n'
    "[sampling.no_think]\ntemperature = 0.7\n"
)
SAMPLING = {"top_k": 20, "no_think": {"temperature": 0.7}}


def test_insert_top_level_sans_section_ajoute_en_fin():
    assert insert_top_level(["a = 1"], ["b = 2"]) == ["a = 1", "", "b = 2"]


def test_insert_top_level_avant_la_premiere_section():
    lines = ["a = 1", "", "[sampling]", "top_k = 20"]
    assert insert_top_level(lines, ["# s", "b = 2"]) == [
        "a = 1",
        "",
        "# s",
        "b = 2",
        "",
        "[sampling]",
        "top_k = 20",
    ]


def test_insert_top_level_ignore_un_tableau_multiligne():
    lines = ["x = [", "  [1, 2],", "]", "[sampling]"]
    assert insert_top_level(lines, ["b = 2"]) == [
        "x = [",
        "  [1, 2],",
        "]",
        "",
        "b = 2",
        "",
        "[sampling]",
    ]


@pytest.mark.parametrize(
    "ecrire, cle, attendu",
    [
        (lambda g: _set_model_context(g, 32768, "pente"), "context", 32768),
        (lambda g: _set_model_threads(g, 6, "d"), "threads", 6),
        (lambda g: _set_model_cache_isolation(g, True, "d"), "cache_isolation", True),
        (
            lambda g: _set_model_placement(g, Placement("cpu", 0), "d"),
            "n_gpu_layers",
            0,
        ),
        (lambda g: _set_model_ubatch(g, 2048, 4096, "d"), "ubatch", 2048),
        (
            lambda g: _mark_unloadable(g.parent, "format inconnu"),
            "unloadable",
            "format inconnu",
        ),
    ],
    ids=["context", "threads", "cache_isolation", "placement", "ubatch", "unloadable"],
)
def test_ecrivain_garde_la_cle_hors_de_sampling(tmp_path, ecrire, cle, attendu):
    (tmp_path / "model.toml").write_text(SRC, encoding="utf-8")
    ecrire(tmp_path / "m.gguf")
    d = tomllib.loads((tmp_path / "model.toml").read_text(encoding="utf-8"))
    assert d[cle] == attendu
    assert d["sampling"] == SAMPLING
