# Échantillonnage par modèle local — plan de mise en œuvre

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal :** un `model.toml` local déclare ses réglages d'échantillonnage (`[sampling]`, `[sampling.no_think]`) et Loom les envoie dans les requêtes de la conversation et des sous-agents.

**Architecture :** un module pur `loom/agent/sampling.py` lit et valide la section (cache par date de modification) ; `build_create_kwargs` reçoit un dict `sampling` déjà fusionné ; `LoomClient` l'obtient via un crochet `local_sampling(model, thinking)` posé par `loom.web` (même patron que `local_preflight`). Préalable : les écrivains ligne à ligne de `model.toml` insèrent leurs clés avant la première section, sinon elles tomberaient dans `[sampling]`.

**Tech Stack :** Python 3.13, tomllib, pytest, uv.

**Spec :** `docs/superpowers/specs/2026-11-30-echantillonnage-par-modele-design.md`

## Global Constraints

- Clés admises, noms llama-server : `temperature` (≥ 0), `top_p` (]0, 1]), `top_k` (entier ≥ 0), `min_p` ([0, 1]), `presence_penalty` (nombre), `repeat_penalty` (> 0). Rien d'autre.
- Clé inconnue ou valeur invalide : ignorée seule, avertissement une fois par fichier et version, jamais d'exception vers l'appelant.
- `temperature`, `top_p`, `presence_penalty` → paramètres standard de la requête ; `top_k`, `min_p`, `repeat_penalty` → `extra_body`.
- Base inchangée : `repeat_penalty = 1.1`, `repeat_last_n = 64` ; les clés déclarées la remplacent. Un modèle sans `[sampling]` produit exactement la même requête qu'avant.
- Jamais vers un modèle distant (trancher sur `is_remote`, pas sur le drapeau `native`), jamais pour les appels annexes (titre, résumé, reflect, maintenance, skills, decide, amorçage).
- Commits locaux sur `feat/echantillonnage-par-modele`, sans ligne `Co-Authored-By` ni mention de Claude ; aucun push sans demande.
- Tests depuis la racine du worktree `C:\Users\amharrak\Work\loom-echantillonnage` : `uv run pytest <fichier> -q`.

## Review Focus

1. **Écrivain de `model.toml` qui ajoute une clé après `[sampling]`** (bench, `/rebench`, marquage « non chargeable ») → la clé doit rester au niveau racine ; tâche 1, test paramétré sur les six écrivains.
2. **`stream_chat` annexe sur un modèle à un seul slot** : `annex_slot` vaut alors 0, comme le fil principal ; les réglages ne doivent partir que si l'APPELANT a passé `id_slot=0` → tâche 4, `test_stream_chat_annexe_sans_reglages_meme_sur_le_slot_0`.
3. **Route distante avec `enable_thinking_param`** : elle reçoit les extras natifs ; le crochet ne doit pas être appelé → tâche 4, `test_jamais_vers_un_distant`.
4. **Valeurs TOML piégeuses** : `true` (bool est un int en Python), `nan`/`inf` (TOML les accepte), chaîne `"0"` → refusées → tâche 2, `test_parse_refuse_bool_non_fini_et_chaine`.
5. **Fichier modifié pendant que Loom tourne, ou cassé** (TOML illisible, `sampling = 3`) → relu au tour suivant, jamais d'exception, un seul avertissement par version → tâche 2.

---

### Task 1: les écrivains de `model.toml` insèrent avant la première section

**Files :**
- Create : `loom/runtime/model_toml.py`
- Modify : `loom/setup/cli.py:950-1146` (`_set_model_context`, `_set_model_threads`, `_set_model_cache_isolation`, `_set_model_placement`, `_set_model_ubatch`)
- Modify : `loom/web/routes/model_admin.py:32-43` (`_mark_unloadable`)
- Test : `tests/test_model_toml_tables.py`

**Interfaces :**
- Produces : `insert_top_level(lines: list[str], block: list[str]) -> list[str]` dans `loom/runtime/model_toml.py`.

- [ ] **Étape 1 : tests en échec**

```python
SRC = 'repo = "r"\nn_layers = 64\n\n[sampling]\ntop_k = 20\n\n[sampling.no_think]\ntemperature = 0.7\n'
SAMPLING = {"top_k": 20, "no_think": {"temperature": 0.7}}

def test_insert_top_level_sans_section_ajoute_en_fin():
    assert insert_top_level(["a = 1"], ["b = 2"]) == ["a = 1", "", "b = 2"]

def test_insert_top_level_avant_la_premiere_section():
    lines = ["a = 1", "", "[sampling]", "top_k = 20"]
    assert insert_top_level(lines, ["# s", "b = 2"]) == [
        "a = 1", "", "# s", "b = 2", "", "[sampling]", "top_k = 20"]

def test_insert_top_level_ignore_un_tableau_multiligne():
    lines = ["x = [", "  [1, 2],", "]", "[sampling]"]
    assert insert_top_level(lines, ["b = 2"]) == [
        "x = [", "  [1, 2],", "]", "", "b = 2", "", "[sampling]"]

@pytest.mark.parametrize("ecrire, cle, attendu", [
    (lambda g: _set_model_context(g, 32768, "pente"), "context", 32768),
    (lambda g: _set_model_threads(g, 6, "d"), "threads", 6),
    (lambda g: _set_model_cache_isolation(g, True, "d"), "cache_isolation", True),
    (lambda g: _set_model_placement(g, Placement("cpu", 0), "d"), "n_gpu_layers", 0),
    (lambda g: _set_model_ubatch(g, 2048, 4096, "d"), "ubatch", 2048),
    (lambda g: _mark_unloadable(g.parent, "format inconnu"), "unloadable", "format inconnu"),
])
def test_ecrivain_garde_la_cle_hors_de_sampling(tmp_path, ecrire, cle, attendu):
    (tmp_path / "model.toml").write_text(SRC, encoding="utf-8")
    ecrire(tmp_path / "m.gguf")
    d = tomllib.loads((tmp_path / "model.toml").read_text(encoding="utf-8"))
    assert d[cle] == attendu
    assert d["sampling"] == SAMPLING
```

Imports : `_set_model_*` depuis `loom.setup.cli`, `Placement` depuis `loom.setup.placement`, `_mark_unloadable` depuis `loom.web.routes.model_admin`.

- [ ] **Étape 2 : vérifier l'échec**

Run : `uv run pytest tests/test_model_toml_tables.py -q`
Expected : `ModuleNotFoundError: loom.runtime.model_toml` (puis, module créé seul, les 6 cas paramétrés échouent sur `KeyError` ou `sampling` pollué).

- [ ] **Étape 3 : `insert_top_level` + branchement des six écrivains**

En-tête de section = ligne qui correspond à `^\s*\[\[?\s*[A-Za-z0-9_.\-"' ]+\s*\]\]?\s*(#.*)?$`. Sans en-tête : `lines + ["", *block]` (comportement actuel, les tests existants ne bougent pas). Avec en-tête à l'index `h` : `lines[:h]` privé de ses lignes vides finales, puis `["", *block, ""]`, puis `lines[h:]`. Dans `cli.py`, remplacer chaque ajout en fin (`lines += ["", stamp, new_line]`, `out += ["", stamp, *missing]`, `lines += ["", stamp] + missing`) par l'appel équivalent à `insert_top_level`. `_mark_unloadable` lit le fichier s'il existe (sinon liste vide), insère ses deux lignes de commentaire et `unloadable = …` (contenu inchangé), écrit via `loom.utils.atomic_write_text`.

- [ ] **Étape 4 : vérifier le passage, et les tests existants des écrivains**

Run : `uv run pytest tests/test_model_toml_tables.py tests/test_cache_isolation.py tests/test_placement_threads.py tests/test_probe_ubatch.py tests/test_setup_placement.py tests/test_placement_candidats.py -q`
Expected : tout PASS.

- [ ] **Étape 5 : commit**

```bash
git add loom/runtime/model_toml.py loom/setup/cli.py loom/web/routes/model_admin.py tests/test_model_toml_tables.py
git commit -m "fix(model.toml): les écrivains insèrent leurs clés avant la première section"
```

---

### Task 2: lecture et validation de `[sampling]`

**Files :**
- Create : `loom/agent/sampling.py`
- Test : `tests/test_sampling.py`

**Interfaces :**
- Produces :
  - `TOP_LEVEL_KEYS = ("temperature", "top_p", "presence_penalty")`, `EXTRA_BODY_KEYS = ("top_k", "min_p", "repeat_penalty")`
  - `parse_sampling(raw: object) -> tuple[dict, dict, list[str]]` : (jeu de base, jeu `no_think`, avertissements).
  - `sampling_for(toml_path: str | os.PathLike, thinking: bool) -> dict` : `{}` si fichier absent, illisible ou sans section ; sinon la base, avec `no_think` fusionné par-dessus quand `thinking` est faux.

- [ ] **Étape 1 : tests en échec**

```python
FICHE = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0,
         "no_think": {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}}

def test_parse_valeurs_valides():
    base, nt, warns = parse_sampling(FICHE)
    assert base == {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0}
    assert nt == {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}
    assert warns == []

def test_parse_ignore_cle_inconnue_et_hors_bornes():
    base, _, warns = parse_sampling({"top_k": 20, "topk": 5, "top_p": 1.5,
                                     "temperature": -0.1, "min_p": 2, "repeat_penalty": 0})
    assert base == {"top_k": 20}
    assert len(warns) == 5
    assert all(any(k in w for w in warns) for k in ("topk", "top_p", "temperature", "min_p", "repeat_penalty"))

def test_parse_refuse_bool_non_fini_et_chaine():
    base, _, warns = parse_sampling({"top_k": True, "temperature": float("nan"),
                                     "top_p": float("inf"), "presence_penalty": float("-inf"), "min_p": "0"})
    assert base == {} and len(warns) == 5

def test_parse_types():
    base, _, _ = parse_sampling({"temperature": 1, "top_k": 0})
    assert base == {"temperature": 1.0, "top_k": 0} and isinstance(base["temperature"], float)
    assert parse_sampling({"top_k": 20.5})[0] == {}

def test_parse_section_qui_n_est_pas_une_table():
    assert parse_sampling(3)[:2] == ({}, {}) and len(parse_sampling(3)[2]) == 1
    base, nt, warns = parse_sampling({"no_think": "x", "top_k": 20})
    assert (base, nt, len(warns)) == ({"top_k": 20}, {}, 1)

def test_sampling_for_absent_ou_sans_section(tmp_path):
    assert sampling_for(tmp_path / "absent.toml", True) == {}
    p = tmp_path / "model.toml"; p.write_text('repo = "r"\n', encoding="utf-8")
    assert sampling_for(p, True) == {}

def test_sampling_for_fusionne_no_think(tmp_path):
    p = _ecrire(tmp_path, FICHE)                      # helper : tomllib-compatible
    assert sampling_for(p, True) == {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0}
    assert sampling_for(p, False) == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                                      "repeat_penalty": 1.0, "presence_penalty": 1.5}

def test_sampling_for_relit_apres_modification(tmp_path):
    p = _ecrire(tmp_path, {"top_k": 20}); assert sampling_for(p, True) == {"top_k": 20}
    _ecrire(tmp_path, {"top_k": 30}); _decaler_mtime(p, 5)   # os.utime, +5 s en ns
    assert sampling_for(p, True) == {"top_k": 30}

def test_avertit_une_fois_par_version(tmp_path, capsys):
    p = _ecrire(tmp_path, {"topk": 5})
    for _ in range(3): sampling_for(p, True)
    assert capsys.readouterr().err.count("topk") == 1
    _ecrire(tmp_path, {"topk": 6}); _decaler_mtime(p, 5); sampling_for(p, True)
    assert capsys.readouterr().err.count("topk") == 1

def test_toml_illisible_ne_leve_pas(tmp_path, capsys):
    p = tmp_path / "model.toml"; p.write_text("[sampling\n", encoding="utf-8")
    assert sampling_for(p, True) == {}
    assert capsys.readouterr().err.count("[loom]") == 1
```

`_ecrire(tmp_path, table)` écrit `repo = "r"` puis la section `[sampling]` (et `[sampling.no_think]` si présente) dans `tmp_path / "model.toml"` et renvoie le chemin.

- [ ] **Étape 2 : vérifier l'échec**

Run : `uv run pytest tests/test_sampling.py -q`
Expected : `ModuleNotFoundError: loom.agent.sampling`.

- [ ] **Étape 3 : implémenter `parse_sampling` et `sampling_for` dans `loom/agent/sampling.py`**

Nombres : `int`/`float` hors `bool`, finis (`math.isfinite`), stockés en `float` ; `top_k` : `int` hors `bool`, stocké en `int`. Clé `no_think` de la base = sous-table validée avec les mêmes règles ; `no_think` imbriqué dans `no_think` = clé inconnue. Cache module `{str(chemin): ((st_mtime_ns, st_size), base, no_think)}` sous un `threading.Lock` ; les avertissements d'une version sont émis au moment où elle est lue, donc une seule fois. Avertissement : une ligne `[loom] échantillonnage ignoré : <chemin> — <détail>` sur `sys.stderr` (`flush=True`) et `log_event("sampling.invalid", level="WARN", fichier=…, detail=…)` (`loom.agent.debuglog`). TOML illisible = un avertissement, `{}`.

- [ ] **Étape 4 : vérifier le passage**

Run : `uv run pytest tests/test_sampling.py -q`
Expected : PASS.

- [ ] **Étape 5 : commit**

```bash
git add loom/agent/sampling.py tests/test_sampling.py
git commit -m "feat(sampling): lecture et validation de [sampling] dans model.toml"
```

---

### Task 3: `build_create_kwargs` applique un jeu de réglages

**Files :**
- Modify : `loom/agent/streaming.py:76-130`
- Test : `tests/test_sampling_kwargs.py`

**Interfaces :**
- Consumes : `TOP_LEVEL_KEYS`, `EXTRA_BODY_KEYS` (tâche 2).
- Produces : `build_create_kwargs(..., id_slot: int | None = None, sampling: dict | None = None) -> dict` (nouveau paramètre en dernier, mot-clé).

- [ ] **Étape 1 : tests en échec**

```python
MSGS = [{"role": "user", "content": "hi"}]
JEU = {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0}

def test_sans_reglage_requete_identique():
    ref = build_create_kwargs("m", MSGS, "sys", 8, thinking=False, id_slot=0)
    assert build_create_kwargs("m", MSGS, "sys", 8, thinking=False, id_slot=0, sampling=None) == ref
    assert build_create_kwargs("m", MSGS, "sys", 8, thinking=False, id_slot=0, sampling={}) == ref
    assert ref["extra_body"] == {"repeat_penalty": 1.1, "repeat_last_n": 64,
                                 "chat_template_kwargs": {"enable_thinking": False}, "id_slot": 0}
    assert "temperature" not in ref

def test_reglages_repartis():
    kw = build_create_kwargs("m", MSGS, "sys", 8, id_slot=0, sampling=JEU)
    assert (kw["temperature"], kw["top_p"], kw["presence_penalty"]) == (0.7, 0.8, 1.5)
    eb = kw["extra_body"]
    assert (eb["top_k"], eb["min_p"], eb["repeat_penalty"], eb["repeat_last_n"], eb["id_slot"]) == (20, 0.0, 1.0, 64, 0)
    assert "top_k" not in kw

def test_aucun_reglage_sans_extras_natifs():
    kw = build_create_kwargs("m", MSGS, "sys", 8, native_extras=False, sampling=JEU)
    assert "temperature" not in kw and "extra_body" not in kw
```

- [ ] **Étape 2 : vérifier l'échec**

Run : `uv run pytest tests/test_sampling_kwargs.py -q`
Expected : `TypeError: build_create_kwargs() got an unexpected keyword argument 'sampling'`.

- [ ] **Étape 3 : ajouter `sampling`**

Dans le bloc `if native_extras:`, après la base `extra_body`, copier les clés présentes de `TOP_LEVEL_KEYS` dans `kwargs` et celles de `EXTRA_BODY_KEYS` dans `extra_body`.

- [ ] **Étape 4 : vérifier le passage et la non-régression**

Run : `uv run pytest tests/test_sampling_kwargs.py tests/test_slot_pinning.py -q`
Expected : PASS.

- [ ] **Étape 5 : commit**

```bash
git add loom/agent/streaming.py tests/test_sampling_kwargs.py
git commit -m "feat(sampling): build_create_kwargs applique un jeu de réglages"
```

---

### Task 4: le client demande les réglages au crochet

**Files :**
- Modify : `loom/agent/client.py` (`_preflight_local` ~166 pour le voisinage, `stream_chat` 1104-1153, `stream_chat_tools` 1553 et 1598-1608)
- Test : `tests/test_sampling_client.py`

**Interfaces :**
- Consumes : `build_create_kwargs(..., sampling=)` (tâche 3).
- Produces : attribut optionnel `LoomClient.local_sampling: Callable[[str, bool], dict]` ; méthode `LoomClient._sampling_for(model: str | None, thinking: bool) -> dict | None`.

- [ ] **Étape 1 : tests en échec**

Fixtures : `make_client`, `turn_text`, `turn_tools`, `collect`, `FakeRegistry` de `tests/fakes.py`.

```python
def test_stream_chat_tools_envoie_les_reglages_du_modele():
    client, fake = make_client([turn_text("ok")])
    seen = []
    client.local_sampling = lambda m, t: seen.append((m, t)) or {"top_k": 20, "temperature": 0.6}
    collect(client.stream_chat_tools(MSGS, "sys", 8, registry=FakeRegistry(), thinking=False))
    assert fake.calls[0]["extra_body"]["top_k"] == 20 and fake.calls[0]["temperature"] == 0.6
    assert seen == [(client.model, False)]

def test_sans_crochet_rien_ne_change():
    client, fake = make_client([turn_text("ok")])
    collect(client.stream_chat_tools(MSGS, "sys", 8, registry=FakeRegistry()))
    assert "temperature" not in fake.calls[0] and fake.calls[0]["extra_body"]["repeat_penalty"] == 1.1

def test_crochet_en_erreur_jamais_bloquant():
    client, fake = make_client([turn_text("ok")])
    def boom(m, t): raise RuntimeError("cassé")
    client.local_sampling = boom
    collect(client.stream_chat_tools(MSGS, "sys", 8, registry=FakeRegistry()))
    assert fake.calls[0]["extra_body"]["repeat_penalty"] == 1.1

def test_stream_chat_fil_principal_recoit_les_reglages():
    client, fake = make_client([turn_text("a")])
    client.local_sampling = lambda m, t: {"top_k": 20}
    list(client.stream_chat(MSGS, "sys", 8, id_slot=0))
    assert fake.calls[0]["extra_body"]["top_k"] == 20

def test_stream_chat_annexe_sans_reglages_meme_sur_le_slot_0():
    client, fake = make_client([turn_text("a")])          # slot_counts par défaut : annexe = slot 0
    client.local_sampling = lambda m, t: {"top_k": 20}
    list(client.stream_chat(MSGS, "sys", 8))
    assert fake.calls[0]["extra_body"]["id_slot"] == 0 and "top_k" not in fake.calls[0]["extra_body"]

def test_jamais_vers_un_distant():
    client, fake = make_client([turn_text("ok")], remote=True)
    client._routes["remote-x"]["enable_thinking_param"] = True
    seen = []
    client.local_sampling = lambda m, t: seen.append(m) or {"top_k": 20, "temperature": 0.6}
    collect(client.stream_chat_tools(MSGS, "sys", 8, model="remote-x", registry=FakeRegistry()))
    assert seen == [] and "top_k" not in fake.calls[0]["extra_body"] and "temperature" not in fake.calls[0]

def test_sous_agent_recoit_les_reglages():
    # Montage identique à test_slot_pinning.py::test_sous_agent_local_va_sur_le_slot_annexe,
    # plus client.local_sampling = lambda m, t: {"top_k": 20}
    ...
    assert [c["extra_body"]["top_k"] for c in fake.calls] == [20, 20, 20]
```

- [ ] **Étape 2 : vérifier l'échec**

Run : `uv run pytest tests/test_sampling_client.py -q`
Expected : les trois tests qui attendent `top_k` / `temperature` échouent (`KeyError`) ; `test_sans_crochet…`, `test_crochet_en_erreur…`, `test_stream_chat_annexe…` et `test_jamais_vers_un_distant` passent déjà (ils gardent le comportement actuel).

- [ ] **Étape 3 : implémenter**

`_sampling_for` : `None` si pas de crochet ou `self.is_remote(model)` ; sinon `hook(model or self.model, thinking) or None`, toute exception avalée et tracée par `_debug("SAMPLING_ERR", …, terminal=False)` comme `_preflight_local`. `stream_chat_tools` : un appel juste après `_resolve`, résultat passé à `build_create_kwargs(..., sampling=…)` dans la boucle. `stream_chat` : `self._sampling_for(model, thinking) if id_slot == 0 else None`, calculé AVANT `if id_slot is None: id_slot = self.annex_slot(model)`, passé aux deux appels de `build_create_kwargs` (normal et reprise `reasoning_history`). `warm_context` (amorçage, `max_tokens = 1`) n'est pas touché.

- [ ] **Étape 4 : vérifier le passage et la non-régression**

Run : `uv run pytest tests/test_sampling_client.py tests/test_slot_pinning.py tests/test_catalogue_sans_reload.py -q`
Expected : PASS.

- [ ] **Étape 5 : commit**

```bash
git add loom/agent/client.py tests/test_sampling_client.py
git commit -m "feat(sampling): conversation et sous-agents demandent les réglages du modèle local"
```

---

### Task 5: branchement `loom.web`, gabarit, CHANGELOG

**Files :**
- Modify : `loom/web/routes/config.py:211-214` (à côté de `_install_swap_preflight`)
- Modify : `loom/web/app.py:613-617`
- Modify : `loom/models/_TEMPLATE/model.toml` (fin de fichier)
- Modify : `CHANGELOG.md` (entrée en tête, sous le `---`)
- Test : `tests/test_sampling_web.py`, `tests/test_catalogue_sans_reload.py:416`

**Interfaces :**
- Consumes : `sampling_for` (tâche 2), `LoomClient.local_sampling` (tâche 4).
- Produces : `_local_sampling(S, model: str, thinking: bool) -> dict`, `_install_local_sampling(S) -> None` dans `loom/web/routes/config.py`.

- [ ] **Étape 1 : tests en échec**

```python
def _S(tmp_path, specs):
    return SimpleNamespace(local_model_specs=specs, client=SimpleNamespace())

def test_crochet_lit_le_model_toml_du_modele(tmp_path):
    (tmp_path / "model.toml").write_text('repo = "r"\n\n[sampling]\ntop_k = 20\n', encoding="utf-8")
    S = _S(tmp_path, [{"id": "bonsai", "dir": str(tmp_path), "size_mb": 1}])   # forme d'un montage à chaud
    _install_local_sampling(S)
    assert S.client.local_sampling("bonsai", True) == {"top_k": 20}
    assert S.client.local_sampling("inconnu", True) == {}

def test_crochet_sans_dossier(tmp_path):
    S = _S(tmp_path, [{"id": "x"}])
    _install_local_sampling(S)
    assert S.client.local_sampling("x", True) == {}
```

Et, dans `test_l_app_branche_le_prealable_sur_le_client`, ajouter : `assert callable(getattr(app.S.client, "local_sampling", None))`.

- [ ] **Étape 2 : vérifier l'échec**

Run : `uv run pytest tests/test_sampling_web.py tests/test_catalogue_sans_reload.py -q`
Expected : `ImportError: _install_local_sampling`, puis l'assertion `local_sampling` en échec.

- [ ] **Étape 3 : implémenter et brancher**

`_local_sampling` cherche la spec par `id` dans `S.local_model_specs` (relue à chaque appel : couvre les montages à chaud) et renvoie `sampling_for(Path(spec["dir"]) / "model.toml", thinking)`, `{}` sans spec ou sans `dir`. `_install_local_sampling` pose `S.client.local_sampling` si `S.client` existe. `app.py` l'appelle juste après `_install_swap_preflight(S)`.

Gabarit, à ajouter en FIN de `_TEMPLATE/model.toml` (texte exact) :

```toml

# --- Échantillonnage (optionnel ; à garder EN FIN de fichier) ---
# Sans section, llama-server applique les valeurs du GGUF puis ses défauts, et Loom
# ajoute repeat_penalty = 1.1. Clés : temperature, top_p, top_k, min_p,
# presence_penalty, repeat_penalty. Valeurs : celles de la fiche du modèle.
# [sampling]               # mode réflexion (défaut de Loom)
# top_k = <entier>
# min_p = <nombre>
# repeat_penalty = <nombre>
# [sampling.no_think]      # mode sans réflexion : remplace les clés ci-dessus
# temperature = <nombre>
```

CHANGELOG, entrée `## 2026-11-30 : échantillonnage par modèle local` : ce qui change (section `[sampling]` / `[sampling.no_think]`, relue à chaud, conversation et sous-agents, ni distants ni appels annexes), ce qui ne change pas (modèle sans section : requête identique), et la correction des écrivains de `model.toml`.

- [ ] **Étape 4 : vérifier, puis suite complète**

Run : `uv run pytest tests/test_sampling_web.py tests/test_catalogue_sans_reload.py -q` → PASS.
Run : `uv run pytest -q` → `0 failed` (référence avant chantier : 1383 passed, 12 skipped).
Run : `uv run ruff check loom tests` et `uv run ruff format --check` sur les fichiers modifiés → propres.

- [ ] **Étape 5 : commit**

```bash
git add loom/web/routes/config.py loom/web/app.py loom/models/_TEMPLATE/model.toml CHANGELOG.md tests/test_sampling_web.py tests/test_catalogue_sans_reload.py docs/superpowers
git commit -m "feat(sampling): branchement loom.web, gabarit et CHANGELOG"
```

---

### Task 6: vérification réelle et réglages de Bonsai

Aucun code. Condition de sortie du contrat.

- [ ] **Étape 1 : préparer le worktree** — copier `config/local.toml` du dossier principal dans le worktree et y fixer `[storage] models_root = "C:/Users/amharrak/Work/loom/loom/models"` (fichier ignoré par git).
- [ ] **Étape 2 : inscrire la fiche dans `C:\Users\amharrak\Work\loom\loom\models\local\text\ternary-bonsai-2.5-27b\model.toml`**, en fin de fichier : `[sampling]` avec `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `min_p = 0.0`, `repeat_penalty = 1.0` ; `[sampling.no_think]` avec `temperature = 0.7`, `top_p = 0.8`, `presence_penalty = 1.5`.
- [ ] **Étape 3 : lancer Loom depuis le worktree** — demander d'abord à Amine l'arrêt de son Loom (même port 8000), puis lancement visible (console PowerShell dédiée, `uv run python -m loom.web --app`).
- [ ] **Étape 4 : tour Bonsai avec réflexion**, puis lire la dernière ligne `sampler params` de `C:\Users\amharrak\Work\loom\var\logs\llama\ternary-bonsai-2.5-27b.log`. Expected : `repeat_penalty = 1.000`, `min_p = 0.000`, `top_k = 20`, `top_p = 0.950`, `temp = 1.000`.
- [ ] **Étape 5 : tour Bonsai sans réflexion.** Expected : `temp = 0.700`, `top_p = 0.800`, `presence_penalty = 1.500`, `min_p = 0.000`, `repeat_penalty = 1.000`.
- [ ] **Étape 6 : tour Ornith (aucune section).** Expected dans `ornith-1.0-35b-uncensored-heretic.log` : `repeat_penalty = 1.100`, `min_p = 0.050`, `top_k = 20` (inchangé).
- [ ] **Étape 7 : rendre la main** — arrêter le Loom du worktree, relancer celui d'Amine s'il le souhaite, rapporter les trois lignes relevées.
