"""P1: ¿distingue sentidos el modelo? AUC medio por palabra, por idioma, y veredicto por tramos.

Ejemplo:
    python scripts/evaluate_auc.py \
        --pred val=models/m1_v1/val_preds.tsv SV_m1=preds/SV.m1_v1.tsv SV_ru=preds/SV.tartunlp_ru.tsv \
        --low 0.65 --high 0.75 --out results/p1_auc.tsv

Cada fichero necesita las columnas word, label, prob (y lang; si falta, se usa el nombre dado).
El AUC se calcula por palabra (como en el dev) y se promedia por idioma; las palabras con una
sola clase se saltan. Tramos (los fija Athanasios antes de ver resultados):
    AUC < low            → el núcleo no sirve (cambiar a LLM juez o XL-LEXEME)
    low ≤ AUC < high     → sirve solo si los módulos suman
    AUC ≥ high           → núcleo sólido
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score


def verdict(auc: float, low: float, high: float) -> str:
    if auc < low:
        return "no sirve"
    return "depende de los módulos" if auc < high else "sólido"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True, help="nombre=fichero.tsv")
    ap.add_argument("--low", type=float, default=0.65)
    ap.add_argument("--high", type=float, default=0.75)
    ap.add_argument("--out", help="tsv con la tabla final")
    args = ap.parse_args()

    rows = []
    for item in args.pred:
        name, path = item.split("=", 1)
        df = pd.read_csv(path, sep="\t", dtype={"sentence_id": str})
        df = df[df["label"].notna()]
        if "lang" not in df:
            df["lang"] = name
        for lang, g in df.groupby("lang"):
            aucs = [roc_auc_score(w["label"].astype(int), w["prob"])
                    for _, w in g.groupby("word") if w["label"].nunique() == 2]
            if not aucs:
                continue
            s = pd.Series(aucs)
            rows.append({"modelo": name, "idioma": lang, "palabras": len(s),
                         "AUC medio": round(s.mean(), 3), "AUC mediana": round(s.median(), 3),
                         "palabras < 0.6": int((s < 0.6).sum()),
                         "tramo": verdict(s.mean(), args.low, args.high)})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(args.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
