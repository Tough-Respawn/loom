# Échantillonnage par modèle local — conception courte

Date : 2026-11-30. Taille : petit chantier.

## Pourquoi

Les fiches des modèles donnent des réglages d'échantillonnage précis. Celle de Ternary
Bonsai 2.5 27B demande `top_k = 20`, `min_p = 0`, aucune pénalité de répétition, et un
second jeu pour le mode sans réflexion. Loom ne permet aucun réglage par modèle :
`loom/agent/streaming.py` impose `repeat_penalty = 1.1` (`repeat_last_n = 64`) à tous les
modèles locaux. Le reste vient de llama-server, qui lit d'abord les valeurs inscrites
dans le GGUF (`general.sampling.*`) puis ses propres défauts. Relevé dans les journaux
serveur du 2026-11-30 : Bonsai 2.5 tourne avec `top_k = 20`, `top_p = 0.95`, `temp = 1.0`
(son GGUF) mais `min_p = 0.05` et `repeat_penalty = 1.1`. Ornith : mêmes valeurs. Inkling :
`top_k = 40`. L'écart avec la fiche Bonsai porte donc sur `min_p`, `repeat_penalty` et
tout le jeu « sans réflexion ».

## Contrat

- **Objectif observable** : un `model.toml` déclare ses réglages d'échantillonnage et Loom
  les envoie dans les requêtes de la conversation. Preuve : la ligne `sampler params` du
  journal llama-server (`var/logs/llama/<id>.log`) d'un tour Bonsai montre
  `min_p = 0.000` et `repeat_penalty = 1.000` (aujourd'hui 0.050 et 1.100) ; un tour sans
  réflexion montre `temp = 0.700`, `top_p = 0.800`, `presence_penalty = 1.500`.
- **Périmètre** : `model.toml` (et son gabarit), lecture et validation, construction des
  requêtes, branchement côté `loom.web`. Conversation principale et sous-agents. Plus les
  écrivains de `model.toml` qui ajoutent une clé en fin de fichier (bench, marquage
  « non chargeable ») : avec une section `[sampling]`, la clé tomberait dans la section
  (vérifié le 2026-11-30) ; ils doivent l'insérer avant la première section.
- **Condition de sortie** : tests unitaires (lecture, validation, fusion, non-régression,
  écrivains), suite complète verte, vérification réelle sur Bonsai et sur un modèle sans
  déclaration (Ornith, inchangé : `min_p = 0.050`, `repeat_penalty = 1.100`), valeurs de la
  fiche inscrites dans le `model.toml` de Bonsai.

## Approches

- **A, retenue : réglages ajoutés à chaque requête.** Gère le jeu « sans réflexion », ne
  touche que la conversation, se modifie sans recharger le modèle.
- **B, écartée : options de lancement de llama-server.** Moins de code, mais s'applique aussi
  aux appels annexes (titre, résumé), un seul jeu, chaque changement recharge le modèle, et
  le `repeat_penalty` envoyé par requête l'écraserait de toute façon.
- **C, écartée : passage libre de paramètres bruts.** llama-server ignore en silence un nom
  mal écrit : une faute de frappe passerait inaperçue.

## Conception

Format dans `model.toml` :

```toml
[sampling]             # réflexion activée (défaut de Loom)
temperature = 1.0
top_p = 0.95
top_k = 20
min_p = 0.0
repeat_penalty = 1.0

[sampling.no_think]    # mode sans réflexion : remplace les clés ci-dessus
temperature = 0.7
top_p = 0.8
presence_penalty = 1.5
```

- **Clés admises** (noms llama-server) : `temperature` (≥ 0), `top_p` (]0, 1]), `top_k`
  (entier ≥ 0), `min_p` ([0, 1]), `presence_penalty` (nombre), `repeat_penalty` (> 0). Une
  clé inconnue ou une valeur invalide est ignorée seule, avec un avertissement journalisé
  (une fois par fichier et version), jamais une erreur bloquante.
- **Lecture** : à la requête, depuis `<dir>/model.toml` du modèle, mise en cache par date de
  modification. Une modification est prise au tour suivant, sans redémarrer ; les modèles
  ajoutés à chaud sont couverts (leur entrée porte `dir`).
- **Branchement** : un crochet `client.local_sampling(model, thinking)`, posé par `loom.web`
  comme `local_preflight`, résout le dossier du modèle via `S.local_model_specs`. Sans
  crochet (tests, CLI), rien ne change.
- **Où ça s'applique** : `stream_chat_tools` (conversation et sous-agents) et `stream_chat`
  quand le fil principal est explicite (`id_slot = 0`). Pas les appels annexes (titre,
  résumé, reflect, maintenance, skills, decide), qui gardent leurs propres réglages, ni les
  modèles distants.
- **Fusion** dans `build_create_kwargs` (nouveau paramètre `sampling`) : la base actuelle
  `repeat_penalty = 1.1, repeat_last_n = 64` reste, puis les clés déclarées la remplacent.
  `temperature`, `top_p`, `presence_penalty` vont en paramètres standard ; `top_k`, `min_p`,
  `repeat_penalty` dans `extra_body`. Avec `thinking = False`, le jeu `no_think` est fusionné
  par-dessus la base `[sampling]`.
- **Non-régression** : un modèle sans `[sampling]` produit exactement la même requête
  qu'avant.

## Hors périmètre

Modèles distants ; appels annexes ; édition dans la console de configuration ; remplissage
automatique par l'assistant `/add-model` ; options de lancement (MTP, etc.).

## Laissé au constructeur

Emplacement exact du module de lecture/validation, forme des messages d'avertissement,
découpage des tests. Le `model.toml` de Bonsai n'est pas versionné (dossiers de modèles
ignorés par git) : il se complète à part, sur la machine.
