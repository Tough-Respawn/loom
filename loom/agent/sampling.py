"""Réglages d'échantillonnage d'un modèle LOCAL, déclarés dans son model.toml :

    [sampling]             # mode réflexion (défaut de Loom)
    top_k = 20
    min_p = 0.0
    repeat_penalty = 1.0

    [sampling.no_think]    # mode sans réflexion : remplace les clés ci-dessus
    temperature = 0.7

Lu à la requête (cache par date de modification et taille) : une modification vaut au
tour suivant, sans redémarrer. Chaque clé est validée seule : une clé inconnue ou une
valeur invalide est ignorée avec un avertissement, une fois par version du fichier.
llama-server ignore en silence un nom mal écrit, d'où la liste fermée."""

from __future__ import annotations

import math
import os
import threading
import tomllib

from loom.agent.debuglog import log_event

# Paramètres standard de l'API (top-level) / extensions llama.cpp (extra_body).
TOP_LEVEL_KEYS = ("temperature", "top_p", "presence_penalty")
EXTRA_BODY_KEYS = ("top_k", "min_p", "repeat_penalty")

# Borne de validité de chaque nombre (le message dit ce qui est attendu).
_BOUNDS = {
    "temperature": (lambda x: x >= 0, "nombre ≥ 0"),
    "top_p": (lambda x: 0 < x <= 1, "nombre dans ]0, 1]"),
    "min_p": (lambda x: 0 <= x <= 1, "nombre dans [0, 1]"),
    "presence_penalty": (lambda x: True, "nombre"),
    "repeat_penalty": (lambda x: x > 0, "nombre > 0"),
}


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _parse_table(table: dict, where: str, warns: list[str]) -> dict:
    out: dict = {}
    for key, value in table.items():
        if key == "top_k":
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                out[key] = value
            else:
                warns.append(f"{where}.top_k = {value!r} : entier ≥ 0 attendu")
        elif key in _BOUNDS:
            ok, expected = _BOUNDS[key]
            if _is_number(value) and math.isfinite(value) and ok(value):
                out[key] = float(value)
            else:
                warns.append(f"{where}.{key} = {value!r} : {expected} attendu")
        else:
            warns.append(f"{where}.{key} : clé inconnue")
    return out


def parse_sampling(raw: object) -> tuple[dict, dict, list[str]]:
    """(jeu de base, jeu `no_think`, avertissements) depuis la valeur TOML `sampling`."""
    warns: list[str] = []
    if not isinstance(raw, dict):
        return {}, {}, [f"sampling = {raw!r} : table attendue"]
    table = dict(raw)
    no_think_raw = table.pop("no_think", {})
    base = _parse_table(table, "sampling", warns)
    if isinstance(no_think_raw, dict):
        no_think = _parse_table(no_think_raw, "sampling.no_think", warns)
    else:
        no_think = {}
        warns.append(f"sampling.no_think = {no_think_raw!r} : table attendue")
    return base, no_think, warns


_CACHE: dict[str, tuple[tuple[int, int], dict, dict]] = {}
_LOCK = threading.Lock()


def _warn(path: str, detail: str) -> None:
    # log_event écrit déjà sur la console ET dans le journal de la session.
    log_event("sampling.invalid", level="WARN", fichier=path, detail=detail)


def _load(path: str, version: tuple[int, int]) -> tuple[dict, dict]:
    """Lit et valide une version du fichier ; ses avertissements partent ici, une fois."""
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        _warn(path, f"model.toml illisible ({exc})")
        return {}, {}
    if "sampling" not in data:
        return {}, {}
    base, no_think, warns = parse_sampling(data["sampling"])
    for w in warns:
        _warn(path, w)
    return base, no_think


def sampling_for(toml_path: str | os.PathLike, thinking: bool) -> dict:
    """Réglages à envoyer pour ce model.toml : la base, avec `no_think` par-dessus quand
    la réflexion est coupée. {} si le fichier manque, est illisible ou n'a pas de section."""
    path = str(toml_path)
    try:
        st = os.stat(path)
    except OSError:
        return {}
    version = (st.st_mtime_ns, st.st_size)
    with _LOCK:
        cached = _CACHE.get(path)
        if cached is None or cached[0] != version:
            base, no_think = _load(path, version)
            _CACHE[path] = (version, base, no_think)
        else:
            _, base, no_think = cached
    return dict(base) if thinking else {**base, **no_think}
