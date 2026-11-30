"""Le client demande au crochet `local_sampling` les réglages du modèle LOCAL, pour la
conversation (avec ou sans outils, fil principal) et les sous-agents ; jamais pour un
modèle distant ni un appel annexe. Sans crochet, ou crochet en erreur : rien ne change."""

from __future__ import annotations

from loom.tools.agent import SubAgentRunner, make_dispatch_agent
from loom.tools.base import ToolRegistry, ToolSpec

from .fakes import FakeRegistry, collect, make_client, turn_text, turn_tools

MSGS = [{"role": "user", "content": "hi"}]


def test_stream_chat_tools_envoie_les_reglages_du_modele():
    client, fake = make_client([turn_text("ok")])
    seen = []
    client.local_sampling = lambda m, t: (
        seen.append((m, t)) or {"top_k": 20, "temperature": 0.6}
    )
    collect(
        client.stream_chat_tools(
            MSGS, "sys", 8, registry=FakeRegistry(), thinking=False
        )
    )
    assert fake.calls[0]["extra_body"]["top_k"] == 20
    assert fake.calls[0]["temperature"] == 0.6
    assert seen == [(client.model, False)]


def test_sans_crochet_rien_ne_change():
    client, fake = make_client([turn_text("ok")])
    collect(client.stream_chat_tools(MSGS, "sys", 8, registry=FakeRegistry()))
    assert "temperature" not in fake.calls[0]
    assert fake.calls[0]["extra_body"]["repeat_penalty"] == 1.1


def test_crochet_en_erreur_jamais_bloquant():
    client, fake = make_client([turn_text("ok")])

    def boom(m, t):
        raise RuntimeError("cassé")

    client.local_sampling = boom
    collect(client.stream_chat_tools(MSGS, "sys", 8, registry=FakeRegistry()))
    assert fake.calls[0]["extra_body"]["repeat_penalty"] == 1.1


def test_stream_chat_fil_principal_recoit_les_reglages():
    client, fake = make_client([turn_text("a")])
    client.local_sampling = lambda m, t: {"top_k": 20}
    list(client.stream_chat(MSGS, "sys", 8, id_slot=0))
    assert fake.calls[0]["extra_body"]["top_k"] == 20


def test_stream_chat_annexe_sans_reglages_meme_sur_le_slot_0():
    # slot_counts par défaut : un seul slot, l'annexe tombe aussi sur le slot 0.
    client, fake = make_client([turn_text("a")])
    client.local_sampling = lambda m, t: {"top_k": 20}
    list(client.stream_chat(MSGS, "sys", 8))
    assert fake.calls[0]["extra_body"]["id_slot"] == 0
    assert "top_k" not in fake.calls[0]["extra_body"]


def test_jamais_vers_un_distant():
    client, fake = make_client([turn_text("ok")], remote=True)
    client._routes["remote-x"]["enable_thinking_param"] = True  # extras natifs
    seen = []
    client.local_sampling = lambda m, t: (
        seen.append(m) or {"top_k": 20, "temperature": 0.6}
    )
    collect(
        client.stream_chat_tools(
            MSGS, "sys", 8, model="remote-x", registry=FakeRegistry()
        )
    )
    assert seen == []
    assert "top_k" not in fake.calls[0]["extra_body"]
    assert "temperature" not in fake.calls[0]


def test_sous_agent_recoit_les_reglages():
    # Montage de test_slot_pinning.py::test_sous_agent_local_va_sur_le_slot_annexe.
    client, fake = make_client(
        [
            turn_tools([("p1", "dispatch_agent", '{"task": "liste"}')]),
            turn_text("sous-résultat"),
            turn_text("fini"),
        ]
    )
    client.slot_counts = {"local": 2}
    client.save_slot = lambda *a, **k: False
    client.restore_slot = lambda *a, **k: None
    client.local_sampling = lambda m, t: {"top_k": 20}

    def sub_registry():
        return ToolRegistry(
            [
                ToolSpec(
                    name="noop",
                    description="rien",
                    parameters={"type": "object", "properties": {}},
                    run=lambda a: "",
                )
            ]
        )

    runner = SubAgentRunner(client, sub_registry, system_prompt="sub", model=None)
    parent = ToolRegistry(
        [make_dispatch_agent(client, sub_registry, system_prompt="sub", runner=runner)]
    )
    collect(client.stream_chat_tools(MSGS, "sys", 8, registry=parent))
    assert [c["extra_body"]["id_slot"] for c in fake.calls] == [0, 1, 0]
    assert [c["extra_body"]["top_k"] for c in fake.calls] == [20, 20, 20]
