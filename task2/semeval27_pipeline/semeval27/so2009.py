"""Svensk ordbok 2009 (SO, webbversion; Språkbanken, CC BY 4.0) → usos de sueco con sentido.

Descarga: Språkbanken Text, "SO 2009 - ord" → so-2009-webbversion.zip (una página HTML por entrada).
Se puede leer el .zip directamente (recomendado: al descomprimir en Windows se pierden ficheros
cuyo nombre solo cambia en mayúsculas/minúsculas) o la carpeta descomprimida.

Estructura de una entrada (lo que usamos):
    span.lemma      un homógrafo (grundform + homonr), p. ej. bank¹ (banco de arena) y bank² (entidad)
      span.lexem    un sentido numerado: span.def (+ span.deft, ampliación de la definición)
        span.cykel  un subsentido: se funde con su sentido (sus ejemplos cuentan para él)
        span.syntex ejemplos de uso (frases o sintagmas) → nuestros "usos"
        span.mx     compuestos (molnbank, blodbank): NO se usan, la palabra va pegada a otra
Todos los homógrafos de una misma forma comparten `word`, así que los negativos (so_pairs)
incluyen los sentidos del otro homógrafo (bank¹ vs bank²): negativos difíciles.

Limitación conocida: los ejemplos son cortos (sintagmas o frases breves de sueco moderno),
no oraciones largas ni históricas como las del dev.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Iterator

import pandas as pd
from bs4 import BeautifulSoup

from semeval27.sources import COLUMNS, locate_target


def clean(text: str) -> str:
    """Quita guiones blandos, marcas de acento (´) y de sílaba (·), y espacios repetidos."""
    text = text.replace("\xad", "").replace("´", "").replace("·", "").replace("​", "")
    return re.sub(r"\s+", " ", text).strip()


def _text(tag) -> str:
    return clean(tag.get_text(" ", strip=True)) if tag is not None else ""


def _definition(node) -> str:
    """def (+ deft) que cuelgan directamente de un lexem o de un cykel."""
    parts = [_text(t) for t in node.find_all("span", class_=["def", "deft"], recursive=False)]
    return clean(" ".join(p for p in parts if p))


def _iter_pages(path: Path) -> Iterator[str]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.endswith(".html"):
                    yield z.read(name).decode("utf-8", errors="replace")
    else:
        for f in sorted(path.rglob("*.html")):
            yield f.read_text(encoding="utf-8", errors="replace")


def parse_page(html: str) -> tuple[list[dict], list[dict]]:
    """Sentidos (con o sin ejemplos) y usos (ejemplo con la palabra localizada) de una página."""
    senses, usages = [], []
    soup = BeautifulSoup(html, "html.parser")
    for lemma in soup.select("span.lemma"):
        word = _text(lemma.select_one("span.grundform"))
        if not word or " " in word or word.startswith("-") or word.endswith("-"):
            continue  # expresiones de varias palabras y afijos (-aktig): fuera
        homonr = _text(lemma.select_one("span.homonr")) or "1"
        for i, lexem in enumerate(lemma.select("span.lexem"), start=1):
            definition = _definition(lexem)
            if not definition:
                continue
            sense_id = f"{word}_{homonr}_{i}"
            senses.append({"word": word, "sense_id": sense_id, "definition": definition})
            # los subsentidos (cykel) se funden con su sentido: separar "banco" de "oficina
            # bancaria" daría negativos demasiado finos (y discutibles) para entrenar
            for ex in dict.fromkeys(_text(x) for x in lexem.select("span.syntex")):
                span = locate_target(ex, [word])
                if span is not None:
                    usages.append({"source": "so2009", "split": "all", "lang": "SV", "word": word,
                                   "sense_id": sense_id, "definition": definition, "text": ex,
                                   "start": span[0], "end": span[1]})
    return senses, usages


def load_so2009(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sentidos, usos) de SO 2009. Los sentidos sin ejemplos sirven igual como negativos."""
    senses, usages = [], []
    for html in _iter_pages(Path(path)):
        s, u = parse_page(html)
        senses += s
        usages += u
    senses = pd.DataFrame(senses, columns=["word", "sense_id", "definition"]).drop_duplicates("sense_id")
    usages = pd.DataFrame(usages, columns=[c for c in COLUMNS if c != "label"])
    return senses.reset_index(drop=True), usages.drop_duplicates(["sense_id", "text"]).reset_index(drop=True)


def so_pairs(senses: pd.DataFrame, usages: pd.DataFrame, max_usages_per_sense: int | None = 3,
             max_neg_per_usage: int = 2, seed: int = 13) -> pd.DataFrame:
    """Como gloss_pairs, pero los negativos salen de TODOS los sentidos de la palabra
    (también los que no tienen ejemplos, p. ej. bank¹ 'banco de arena' para bank² 'entidad')."""
    n = senses.groupby("word")["sense_id"].transform("count")
    multi = senses[n >= 2]
    use = usages[usages["word"].isin(multi["word"])]
    if max_usages_per_sense:
        use = use.sample(frac=1, random_state=seed).groupby("sense_id", group_keys=False).head(max_usages_per_sense)
    use = use.reset_index(drop=True).reset_index(names="usage_idx")
    pairs = use.drop(columns=["definition"]).merge(
        multi.rename(columns={"sense_id": "pair_sense"}), on="word")
    pairs["label"] = (pairs["sense_id"] == pairs["pair_sense"]).astype(int)
    pos = pairs[pairs["label"] == 1]
    neg = (pairs[pairs["label"] == 0].sample(frac=1, random_state=seed)
           .groupby("usage_idx", group_keys=False).head(max_neg_per_usage))
    out = pd.concat([pos, neg]).sort_values(["usage_idx", "label"], ascending=[True, False])
    out["sense_id"] = out["pair_sense"]
    return out[COLUMNS].reset_index(drop=True)
