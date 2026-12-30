"""Fuentes externas de entrenamiento → formato común de pares (definición, uso, etiqueta).

Formato común (una fila por par):
    source, split, lang, word, sense_id, definition, text, start, end, label

- AXOLOTL-24 (FI, RU): cada uso trae su glosa. Pares = el uso con TODAS las glosas de su
  palabra: la suya → 1, las demás → 0 (negativos difíciles: mismo lema, otro sentido).
- WiC-TSV (EN, DE): ya viene como (definición, contexto, T/F).

Ver la nota de Obsidian "Datos de entrenamiento" para el inventario y las decisiones.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd

COLUMNS = ["source", "split", "lang", "word", "sense_id", "definition", "text", "start", "end", "label"]


# ------------------------------------------------------------------ localizar la palabra

def _stem(lemma: str) -> str:
    """Raíz aproximada del lema: quitar las 2 últimas letras (mín. 3). 'kvinna' → 'kvin'."""
    return lemma[:max(3, len(lemma) - 2)].lower()


def locate_target(text: str, lemmas: list[str]) -> tuple[int, int] | None:
    """Primera palabra del texto que empieza como la raíz de alguno de los lemas.

    Para fuentes sin offsets (AXOLOTL ruso). Si la palabra aparece varias veces
    (los ejemplos de diccionario la repiten), vale la primera. Sin coincidencia → None.
    """
    stems = {_stem(l) for l in lemmas if l}
    for m in re.finditer(r"\w+", text):
        if any(m.group().lower().startswith(s) for s in stems):
            return m.start(), m.end()
    return None


def parse_offsets(value: str) -> tuple[int, int] | None:
    """AXOLOTL: '27:31' (o varias separadas por ';' → la primera)."""
    if not value:
        return None
    first = re.split(r"[;,\s]+", value.strip())[0]
    try:
        s, e = first.split(":")
        return int(s), int(e)
    except ValueError:
        return None


# ------------------------------------------------------------------ AXOLOTL-24

AXOLOTL_FILES = {"fi": "finnish", "ru": "russian"}


def load_axolotl(root: str | Path, lang: str, splits=("train", "dev", "test")) -> pd.DataFrame:
    """Usos de AXOLOTL con glosa, texto y offsets. Una fila por uso.

    Usa las tres particiones (no competimos en AXOLOTL; las palabras no se repiten
    entre particiones). Descarta usos sin frase o sin palabra localizable.
    """
    root = Path(root) / "data" / AXOLOTL_FILES[lang]
    rows = []
    for split in splits:
        fn = root / (f"axolotl.{split}.{lang}.gold.tsv" if split == "test" else f"axolotl.{split}.{lang}.tsv")
        df = pd.read_csv(fn, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
        for r in df.itertuples(index=False):
            if not r.example or not r.gloss:
                continue
            span = parse_offsets(r.indices_target_token) or locate_target(r.example, [r.word, r.orth])
            if span is None or not (0 <= span[0] < span[1] <= len(r.example)):
                continue
            rows.append({"source": "axolotl", "split": split, "lang": lang.upper(), "word": r.word,
                         "sense_id": r.sense_id, "definition": r.gloss, "text": r.example,
                         "start": span[0], "end": span[1]})
    return pd.DataFrame(rows)


def gloss_pairs(usages: pd.DataFrame, min_senses: int = 2, max_usages_per_sense: int | None = None,
                max_neg_per_usage: int | None = None, seed: int = 13) -> pd.DataFrame:
    """Uso × glosas de su palabra → pares con etiqueta (la suya 1, las demás 0).

    min_senses: las palabras con un solo sentido no dan negativos; por defecto fuera.
    max_usages_per_sense: como mucho N usos por sentido. Evita que unas pocas palabras
        con cientos de usos se coman el cupo del idioma (más palabras distintas).
    max_neg_per_usage: como mucho K negativos (otras glosas) por uso, elegidos al azar.
        Con K=2 el % de positivos queda en torno a 1/3, como en el dev (36 %).
    """
    senses = usages.drop_duplicates(["word", "sense_id"])[["word", "sense_id", "definition"]]
    n = senses.groupby("word")["sense_id"].transform("count")
    senses = senses[n >= min_senses]
    use = usages[usages["word"].isin(senses["word"])]
    if max_usages_per_sense:
        use = (use.sample(frac=1, random_state=seed)
               .groupby(["word", "sense_id"], group_keys=False).head(max_usages_per_sense))
    use = use.reset_index(drop=True).reset_index(names="usage_idx")
    pairs = use.drop(columns=["definition"]).merge(
        senses.rename(columns={"sense_id": "pair_sense"}), on="word")
    pairs["label"] = (pairs["sense_id"] == pairs["pair_sense"]).astype(int)
    if max_neg_per_usage is not None:
        pos = pairs[pairs["label"] == 1]
        neg = (pairs[pairs["label"] == 0].sample(frac=1, random_state=seed)
               .groupby("usage_idx", group_keys=False).head(max_neg_per_usage))
        pairs = pd.concat([pos, neg]).sort_values(["usage_idx", "label"], ascending=[True, False])
    pairs["sense_id"] = pairs["pair_sense"]
    return pairs[COLUMNS].reset_index(drop=True)


# ------------------------------------------------------------------ WiC-TSV

def word_index_to_span(tokens: list[str], idx: int) -> tuple[int, int]:
    """WiC-TSV da la posición de la PALABRA en el contexto tokenizado → offsets de carácter."""
    start = sum(len(t) + 1 for t in tokens[:idx])
    return start, start + len(tokens[idx])


def load_wictsv(root: str | Path, lang: str, splits=("Training", "Development")) -> pd.DataFrame:
    """Pares de WiC-TSV (EN o DE). El test no tiene etiquetas públicas: no se usa.

    root: carpeta con en/ y de/ (copia de wic-tsv/data).
    """
    rows = []
    for split in splits:
        d = Path(root) / lang.lower() / split
        pre = {"Training": "train", "Development": "dev"}[split]
        with open(d / f"{pre}_examples.txt", encoding="utf-8") as f:
            examples = [l.rstrip("\n").split("\t") for l in f]
        with open(d / f"{pre}_definitions.txt", encoding="utf-8") as f:
            definitions = [l.rstrip("\n") for l in f]
        with open(d / f"{pre}_labels.txt", encoding="utf-8") as f:
            labels = [l.strip() for l in f]
        if not (len(examples) == len(definitions) == len(labels)):
            raise ValueError(f"{d}: nº de líneas distinto en examples/definitions/labels")
        for (word, idx, context), definition, lab in zip(examples, definitions, labels):
            tokens = context.split(" ")
            i = int(idx)
            if not 0 <= i < len(tokens):
                continue
            s, e = word_index_to_span(tokens, i)
            rows.append({"source": "wictsv", "split": pre, "lang": lang.upper(), "word": word,
                         "sense_id": "", "definition": definition, "text": context,
                         "start": s, "end": e, "label": int(lab == "T")})
    return pd.DataFrame(rows, columns=COLUMNS)


# ------------------------------------------------------------------ mezclar y equilibrar

def balance(pairs: pd.DataFrame, max_per_lang: int | None, seed: int = 13) -> pd.DataFrame:
    """Como mucho max_per_lang pares por idioma, muestreando PALABRAS enteras.

    Se muestrean palabras (no pares sueltos) para no quedarse con un uso y sin sus
    negativos. Así ningún idioma (el finés) domina el entrenamiento.
    """
    if not max_per_lang:
        return pairs
    out = []
    for lang, g in pairs.groupby("lang"):
        if len(g) <= max_per_lang:
            out.append(g)
            continue
        sizes = g.groupby("word").size().sample(frac=1, random_state=seed)
        keep = sizes[sizes.cumsum() <= max_per_lang].index
        out.append(g[g["word"].isin(keep)])
    return pd.concat(out, ignore_index=True)


def split_by_word(pairs: pd.DataFrame, val_frac: float = 0.05, seed: int = 13):
    """Train / validación separando por palabra (dentro de cada idioma)."""
    val_words = set()
    for lang, g in pairs.groupby("lang"):
        words = pd.Series(sorted(g["word"].unique())).sample(frac=val_frac, random_state=seed)
        val_words |= {(lang, w) for w in words}
    is_val = [(l, w) in val_words for l, w in zip(pairs["lang"], pairs["word"])]
    return pairs[[not v for v in is_val]].reset_index(drop=True), pairs[is_val].reset_index(drop=True)
