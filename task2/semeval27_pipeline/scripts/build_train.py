"""Construye el conjunto de entrenamiento de M1 a partir de fuentes externas.

Ejemplo:
    python scripts/build_train.py \
        --axolotl data/external/axolotl24_shared_task --axolotl_langs fi ru \
        --wictsv data/external/wictsv --wictsv_langs en de \
        --so2009 data/external/so2009/so-2009-webbversion.zip \
        --steps hist --mark_target --max_per_lang 40000 \
        --exclude_dev data/dev --out outputs/train/m1_v1

Salida (en --out):
    pairs.tsv        todos los pares con metadatos (fuente, idioma, palabra, etiqueta...)
    train.jsonl      formato de entrenamiento de TartuNLP: {"text": "def\\tuso", "label": 0/1}
    val.jsonl        validación (palabras que no están en train)
    stats.tsv        pares, palabras y % positivos por fuente/idioma/partición

Las palabras del dev (y, en enero, las de evaluación: --exclude_words) se quitan
siempre del entrenamiento: regla §3 de la competición y para no medir con trampa.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from semeval27.data import list_languages, load_language
from semeval27.pairs import mark_target
from semeval27.preprocess import change_report, preprocess_usages, resolve_steps
from semeval27.so2009 import load_so2009, so_pairs
from semeval27.sources import balance, gloss_pairs, load_axolotl, load_wictsv, split_by_word


def write_jsonl(df: pd.DataFrame, path: Path, mark: bool) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in df.itertuples(index=False):
            usage = mark_target(r.text, r.start, r.end) if mark else r.text
            f.write(json.dumps({"text": f"{r.definition}\t{usage}", "label": int(r.label)},
                               ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axolotl", help="carpeta del repo axolotl24_shared_task")
    ap.add_argument("--axolotl_langs", nargs="*", default=["fi", "ru"])
    ap.add_argument("--wictsv", help="carpeta con en/ y de/ de WiC-TSV")
    ap.add_argument("--wictsv_langs", nargs="*", default=["en", "de"])
    ap.add_argument("--so2009", help="SO 2009 webbversion (.zip o carpeta) → sueco moderno")
    ap.add_argument("--steps", nargs="*", default=["hist"], help="preprocesado: none | core | hist | all | pasos")
    ap.add_argument("--mark_target", action="store_true", help="marcar la palabra con <t> </t>")
    ap.add_argument("--max_per_lang", type=int, default=40000, help="tope de pares por idioma (0 = sin tope)")
    ap.add_argument("--min_senses", type=int, default=2, help="AXOLOTL: mínimo de sentidos por palabra")
    ap.add_argument("--max_usages_per_sense", type=int, default=3,
                    help="AXOLOTL: tope de usos por sentido (más variedad de palabras; 0 = sin tope)")
    ap.add_argument("--max_neg_per_usage", type=int, default=2,
                    help="AXOLOTL: tope de negativos por uso (≈1/3 positivos como el dev; -1 = sin tope)")
    ap.add_argument("--exclude_dev", help="carpeta del dev (data/dev): sus palabras se excluyen")
    ap.add_argument("--exclude_words", help="fichero con una palabra por línea a excluir (p. ej. las de evaluación)")
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    parts = []
    if args.axolotl:
        for lang in args.axolotl_langs:
            usages = load_axolotl(args.axolotl, lang)
            parts.append(gloss_pairs(usages, min_senses=args.min_senses,
                                     max_usages_per_sense=args.max_usages_per_sense or None,
                                     max_neg_per_usage=None if args.max_neg_per_usage < 0 else args.max_neg_per_usage,
                                     seed=args.seed))
            print(f"AXOLOTL {lang}: {len(usages)} usos → {len(parts[-1])} pares")
    if args.wictsv:
        for lang in args.wictsv_langs:
            parts.append(load_wictsv(args.wictsv, lang))
            print(f"WiC-TSV {lang}: {len(parts[-1])} pares")
    if args.so2009:
        senses, usages = load_so2009(args.so2009)
        parts.append(so_pairs(senses, usages, max_usages_per_sense=args.max_usages_per_sense or None,
                              max_neg_per_usage=max(args.max_neg_per_usage, 0) or 2, seed=args.seed))
        print(f"SO 2009 (SV): {len(senses)} sentidos, {len(usages)} usos → {len(parts[-1])} pares")
    if not parts:
        raise SystemExit("No hay fuentes: usa --axolotl, --wictsv y/o --so2009")
    pairs = pd.concat(parts, ignore_index=True)

    # excluir palabras del dev / de evaluación (en minúsculas, cualquier idioma)
    excluded = set()
    if args.exclude_dev:
        for lang in list_languages(args.exclude_dev):
            excluded |= set(load_language(Path(args.exclude_dev) / lang)["word"].str.lower())
    if args.exclude_words:
        excluded |= {l.strip().lower() for l in open(args.exclude_words, encoding="utf-8") if l.strip()}
    if excluded:
        before = len(pairs)
        pairs = pairs[~pairs["word"].str.lower().isin(excluded)]
        print(f"Excluidas {len(excluded)} palabras (dev/evaluación): {before - len(pairs)} pares fuera")

    # equilibrar idiomas ANTES de preprocesar (menos filas → más rápido)
    pairs = balance(pairs, args.max_per_lang, seed=args.seed).reset_index(drop=True)

    # preprocesado con el idioma de cada fila (mismo pipeline que en predicción)
    steps = resolve_steps(args.steps)
    if steps:
        clean = preprocess_usages(pairs, steps)
        print(f"Preprocesado {steps}: {change_report(pairs, clean)}")
        pairs = clean.drop(columns=["text_raw", "target"], errors="ignore")
    train, val = split_by_word(pairs, args.val_frac, seed=args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs.assign(part=["val" if (l, w) in set(zip(val["lang"], val["word"])) else "train"
                       for l, w in zip(pairs["lang"], pairs["word"])]
                 ).to_csv(out / "pairs.tsv", sep="\t", index=False)
    write_jsonl(train, out / "train.jsonl", args.mark_target)
    write_jsonl(val, out / "val.jsonl", args.mark_target)

    stats = (pd.concat([train.assign(part="train"), val.assign(part="val")])
             .groupby(["part", "source", "lang"])
             .agg(pares=("label", "size"), palabras=("word", "nunique"), positivos=("label", "mean"))
             .round(3).reset_index())
    stats.to_csv(out / "stats.tsv", sep="\t", index=False)
    print("\n" + stats.to_string(index=False))
    print(f"\n→ {out}/train.jsonl ({len(train)}), val.jsonl ({len(val)}), pairs.tsv, stats.tsv")


if __name__ == "__main__":
    main()
