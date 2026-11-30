"""Écriture ligne à ligne de model.toml : où placer une clé de niveau racine.

Une clé ajoutée en FIN de fichier appartient à la dernière table ouverte (`[sampling]`,
`[sampling.no_think]`…) : elle disparaît du niveau racine sans erreur. Les écrivains
qui préservent les commentaires en travaillant ligne à ligne (bench, /rebench,
marquage « non chargeable ») insèrent donc leurs lignes avant la première section."""

from __future__ import annotations

import re

# En-tête de table (`[a.b]`) ou de tableau de tables (`[[a]]`), commentaire final permis.
# Une ligne de tableau multiligne (`  [1, 2],`) ne correspond pas : virgule.
_TABLE_HEADER = re.compile(r"""^\s*\[\[?\s*[A-Za-z0-9_.\-"' ]+\s*\]\]?\s*(#.*)?$""")
# Section [sampling] encore commentée (gabarit) : l'utilisateur la décommente SUR PLACE,
# tout ce qui serait écrit après elle passerait alors dans la table.
_COMMENTED_SAMPLING = re.compile(r"^\s*#\s*\[\[?\s*sampling\b")


def _anchor(lines: list[str]) -> int | None:
    """Index avant lequel insérer : la première section (réelle ou [sampling] commentée),
    remontée au-dessus des commentaires qui lui sont collés (ils la décrivent)."""
    for i, line in enumerate(lines):
        if _TABLE_HEADER.match(line) or _COMMENTED_SAMPLING.match(line):
            while i > 0 and lines[i - 1].lstrip().startswith("#"):
                i -= 1
            return i
    return None


def insert_top_level(lines: list[str], block: list[str]) -> list[str]:
    """`lines` avec `block` placé au niveau racine : avant la première section s'il y en
    a une (séparé par une ligne vide de chaque côté), sinon en fin de fichier."""
    at = _anchor(lines)
    if at is None:
        return [*lines, "", *block]
    head = list(lines[:at])
    while head and not head[-1].strip():
        head.pop()
    return [*head, "", *block, "", *lines[at:]]
