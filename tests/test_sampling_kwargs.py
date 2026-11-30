"""build_create_kwargs répartit un jeu de réglages entre paramètres standard et
extensions llama.cpp ; sans jeu, la requête est exactement celle d'avant."""

from __future__ import annotations

from loom.agent.streaming import build_create_kwargs

MSGS = [{"role": "user", "content": "hi"}]
JEU = {
    "temperature": 0.7,
    "top_p": 0.8,
    "presence_penalty": 1.5,
    "top_k": 20,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
}


def test_sans_reglage_requete_identique():
    ref = build_create_kwargs("m", MSGS, "sys", 8, thinking=False, id_slot=0)
    assert (
        build_create_kwargs(
            "m", MSGS, "sys", 8, thinking=False, id_slot=0, sampling=None
        )
        == ref
    )
    assert (
        build_create_kwargs("m", MSGS, "sys", 8, thinking=False, id_slot=0, sampling={})
        == ref
    )
    assert ref["extra_body"] == {
        "repeat_penalty": 1.1,
        "repeat_last_n": 64,
        "chat_template_kwargs": {"enable_thinking": False},
        "id_slot": 0,
    }
    assert "temperature" not in ref


def test_reglages_repartis():
    kw = build_create_kwargs("m", MSGS, "sys", 8, id_slot=0, sampling=JEU)
    assert (kw["temperature"], kw["top_p"], kw["presence_penalty"]) == (0.7, 0.8, 1.5)
    eb = kw["extra_body"]
    assert (
        eb["top_k"],
        eb["min_p"],
        eb["repeat_penalty"],
        eb["repeat_last_n"],
        eb["id_slot"],
    ) == (20, 0.0, 1.0, 64, 0)
    assert "top_k" not in kw


def test_aucun_reglage_sans_extras_natifs():
    kw = build_create_kwargs("m", MSGS, "sys", 8, native_extras=False, sampling=JEU)
    assert "temperature" not in kw and "extra_body" not in kw
