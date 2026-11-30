"""loom.web pose le crochet `local_sampling` : il retrouve le dossier du modèle dans
`S.local_model_specs` (y compris un modèle monté à chaud) et lit son model.toml."""

from __future__ import annotations

from types import SimpleNamespace

from loom.web.routes.config import _install_local_sampling


def _S(specs):
    return SimpleNamespace(local_model_specs=specs, client=SimpleNamespace())


def test_crochet_lit_le_model_toml_du_modele(tmp_path):
    (tmp_path / "model.toml").write_text(
        'repo = "r"\n\n[sampling]\ntop_k = 20\n', encoding="utf-8"
    )
    # Forme d'une entrée montée à chaud (model_admin._mount_local).
    S = _S([{"id": "bonsai", "dir": str(tmp_path), "size_mb": 1}])
    _install_local_sampling(S)
    assert S.client.local_sampling("bonsai", True) == {"top_k": 20}
    assert S.client.local_sampling("inconnu", True) == {}


def test_crochet_voit_un_modele_ajoute_apres_l_installation(tmp_path):
    (tmp_path / "model.toml").write_text(
        'repo = "r"\n\n[sampling]\nmin_p = 0.0\n', encoding="utf-8"
    )
    S = _S([])
    _install_local_sampling(S)
    S.local_model_specs.append({"id": "nouveau", "dir": str(tmp_path)})
    assert S.client.local_sampling("nouveau", True) == {"min_p": 0.0}


def test_crochet_sans_dossier():
    S = _S([{"id": "x"}])
    _install_local_sampling(S)
    assert S.client.local_sampling("x", True) == {}


def test_sans_client_rien_a_poser():
    S = SimpleNamespace(local_model_specs=[], client=None)
    _install_local_sampling(S)  # ne lève pas
