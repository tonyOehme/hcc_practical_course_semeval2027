"""Tests de los conversores de fuentes externas (semeval27/sources.py)."""
import pandas as pd

from semeval27.sources import (balance, gloss_pairs, locate_target, parse_offsets,
                               split_by_word, word_index_to_span)


def test_parse_offsets():
    assert parse_offsets("27:31") == (27, 31)
    assert parse_offsets("27:31;40:44") == (27, 31)
    assert parse_offsets("") is None


def test_locate_target_russian_inflection():
    text = "Какой толстяк был, а ныне подобрался, знать житье не жировое!"
    s, e = locate_target(text, ["подобрать"])
    assert text[s:e] == "подобрался"


def test_locate_target_not_found():
    assert locate_target("ослиная, Anchusa; - собачья", ["морда"]) is None


def test_word_index_to_span():
    tokens = "in Japan most fish is eaten raw".split(" ")
    s, e = word_index_to_span(tokens, 3)
    assert " ".join(tokens)[s:e] == "fish"


def _usages():
    # palabra A: 2 sentidos (3 usos); palabra B: 1 sentido (no da negativos)
    return pd.DataFrame({
        "source": "axolotl", "split": "train", "lang": "FI",
        "word": ["A", "A", "A", "B"], "sense_id": ["a1", "a1", "a2", "b1"],
        "definition": ["def a1", "def a1", "def a2", "def b1"],
        "text": ["x A y"] * 4, "start": 2, "end": 3})


def test_gloss_pairs_labels():
    p = gloss_pairs(_usages())
    assert set(p["word"]) == {"A"}                   # B (1 sentido) fuera
    assert len(p) == 3 * 2                           # 3 usos × 2 glosas
    assert p["label"].sum() == 3                     # un positivo por uso
    # cada positivo lleva la definición de su propio sentido
    assert (p[p["label"] == 1]["definition"].str[-2:] == p[p["label"] == 1]["sense_id"]).all()


def test_gloss_pairs_caps():
    p = gloss_pairs(_usages(), max_usages_per_sense=1, max_neg_per_usage=1)
    assert len(p) == 2 * 2                           # 2 usos (1 por sentido) × (1 pos + 1 neg)


def test_balance_keeps_whole_words():
    df = pd.DataFrame({"lang": ["FI"] * 6, "word": ["a", "a", "b", "b", "c", "c"], "label": 1})
    out = balance(df, max_per_lang=4)
    assert len(out) <= 4 and out.groupby("word").size().eq(2).all()


def test_split_by_word_no_overlap():
    df = pd.DataFrame({"lang": "EN", "word": [f"w{i // 2}" for i in range(200)], "label": 1})
    tr, va = split_by_word(df, val_frac=0.1)
    assert not set(tr["word"]) & set(va["word"]) and len(va) > 0
