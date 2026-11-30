"""Réglages d'échantillonnage par modèle local : section `[sampling]` du model.toml
(+ `[sampling.no_think]`), validée clé par clé, relue quand le fichier change."""

from __future__ import annotations

import os

from loom.agent.sampling import parse_sampling, sampling_for

FICHE = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
    "no_think": {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5},
}
BASE_FICHE = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
}


def _table(lines: list[str], table: dict) -> None:
    for k, v in table.items():
        if not isinstance(v, dict):
            lines.append(f"{k} = {v!r}")


def _ecrire(tmp_path, table: dict):
    """model.toml minimal : `repo` puis `[sampling]` (et `[sampling.no_think]`)."""
    lines = ['repo = "r"', "", "[sampling]"]
    _table(lines, table)
    if isinstance(table.get("no_think"), dict):
        lines += ["", "[sampling.no_think]"]
        _table(lines, table["no_think"])
    p = tmp_path / "model.toml"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _decaler_mtime(p, secondes: int) -> None:
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + secondes * 1_000_000_000))


def test_parse_valeurs_valides():
    base, nt, warns = parse_sampling(FICHE)
    assert base == BASE_FICHE
    assert nt == {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}
    assert warns == []


def test_parse_ignore_cle_inconnue_et_hors_bornes():
    base, _, warns = parse_sampling(
        {
            "top_k": 20,
            "topk": 5,
            "top_p": 1.5,
            "temperature": -0.1,
            "min_p": 2,
            "repeat_penalty": 0,
        }
    )
    assert base == {"top_k": 20}
    assert len(warns) == 5
    assert all(
        any(k in w for w in warns)
        for k in ("topk", "top_p", "temperature", "min_p", "repeat_penalty")
    )


def test_parse_refuse_bool_non_fini_et_chaine():
    base, _, warns = parse_sampling(
        {
            "top_k": True,
            "temperature": float("nan"),
            "top_p": float("inf"),
            "presence_penalty": float("-inf"),
            "min_p": "0",
        }
    )
    assert base == {} and len(warns) == 5


def test_parse_types():
    base, _, _ = parse_sampling({"temperature": 1, "top_k": 0})
    assert base == {"temperature": 1.0, "top_k": 0}
    assert isinstance(base["temperature"], float)
    assert parse_sampling({"top_k": 20.5})[0] == {}


def test_parse_section_qui_n_est_pas_une_table():
    assert parse_sampling(3)[:2] == ({}, {}) and len(parse_sampling(3)[2]) == 1
    base, nt, warns = parse_sampling({"no_think": "x", "top_k": 20})
    assert (base, nt, len(warns)) == ({"top_k": 20}, {}, 1)


def test_parse_no_think_imbrique_est_une_cle_inconnue():
    _, nt, warns = parse_sampling({"no_think": {"no_think": {}, "top_p": 0.8}})
    assert nt == {"top_p": 0.8} and len(warns) == 1


def test_sampling_for_absent_ou_sans_section(tmp_path):
    assert sampling_for(tmp_path / "absent.toml", True) == {}
    p = tmp_path / "model.toml"
    p.write_text('repo = "r"\n', encoding="utf-8")
    assert sampling_for(p, True) == {}


def test_sampling_for_fusionne_no_think(tmp_path):
    p = _ecrire(tmp_path, FICHE)
    assert sampling_for(p, True) == BASE_FICHE
    assert sampling_for(p, False) == {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "presence_penalty": 1.5,
    }


def test_sampling_for_relit_apres_modification(tmp_path):
    p = _ecrire(tmp_path, {"top_k": 20})
    assert sampling_for(p, True) == {"top_k": 20}
    _ecrire(tmp_path, {"top_k": 30})
    _decaler_mtime(p, 5)
    assert sampling_for(p, True) == {"top_k": 30}


def test_avertit_une_fois_par_version(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("LOOM_DEBUG", "1")  # log_event : console + journal
    p = _ecrire(tmp_path, {"topk": 5})
    for _ in range(3):
        assert sampling_for(p, True) == {}
    assert capsys.readouterr().err.count("topk") == 1
    _ecrire(tmp_path, {"topk": 6})
    _decaler_mtime(p, 5)
    sampling_for(p, True)
    assert capsys.readouterr().err.count("topk") == 1


def test_toml_illisible_ne_leve_pas(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("LOOM_DEBUG", "1")
    p = tmp_path / "model.toml"
    p.write_text("[sampling\n", encoding="utf-8")
    assert sampling_for(p, True) == {}
    assert sampling_for(p, False) == {}
    assert capsys.readouterr().err.count("sampling.invalid") == 1
