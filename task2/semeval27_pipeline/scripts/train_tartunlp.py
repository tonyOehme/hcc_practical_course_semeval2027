"""P1 / M1: entrenar el examinador (XLM-R + adaptador, como TartuNLP) con nuestros datos.

Se ejecuta con el Python del entorno de TartuNLP (adapters==0.1.0), en GPU:
    /content/venv/bin/python scripts/train_tartunlp.py \
        --train_dir /content/drive/MyDrive/semeval27/train/m1_v1 \
        --adapter_config /content/drive/MyDrive/axolotl_models/ru/classification/adapter_config.json \
        --out /content/drive/MyDrive/semeval27/models/m1_v1

Entrada (en --train_dir, salida de build_train.py):
    train.jsonl / val.jsonl   {"text": "definición\\tuso", "label": 0/1}
    pairs.tsv                 metadatos (idioma, palabra...) para evaluar la val por idioma
Salida (en --out):
    classification/           adaptador + cabeza (mismo formato que el de TartuNLP-ru,
                              se carga con predict_tartunlp.py --adapter_dir <out>/classification)
    val_preds.tsv             predicciones sobre la val (lang, word, label, prob)
    train_info.json           argumentos, % de pares truncados y métricas de la val

Qué se entrena: solo el adaptador y la cabeza; XLM-R queda congelado (como TartuNLP).
Arquitectura: por defecto, la del adaptador ruso (--adapter_config con su json) → misma
configuración exacta. Con --init_adapter se parte de los pesos de TartuNLP-ru en vez de cero.
"""
import argparse
import json
from pathlib import Path

import adapters
import numpy as np
import pandas as pd
import torch
from adapters import AdapterConfig, AdapterTrainer, AutoAdapterModel
from datasets import Dataset, load_dataset
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoTokenizer, DataCollatorWithPadding, TrainingArguments, set_seed

from semeval27.pairs import mark_target

NAME = "classification"  # nombre que espera predict_tartunlp.py


def compute_metrics(p):
    logits = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    y = p.label_ids
    return {"auc": roc_auc_score(y, probs),
            "f1_at_0.5": f1_score(y, probs >= 0.5, zero_division=0),
            "pos_pred_rate": float((probs >= 0.5).mean())}


def val_frame(train_dir: Path, mark: bool) -> pd.DataFrame:
    """Filas de validación con idioma y palabra, para el AUC por idioma."""
    p = pd.read_csv(train_dir / "pairs.tsv", sep="\t", dtype={"sentence_id": str})
    v = p[p["part"] == "val"].copy()
    usage = ([mark_target(t, int(s), int(e)) for t, s, e in zip(v["text"], v["start"], v["end"])]
             if mark else v["text"])
    v["pair_text"] = v["definition"].str.cat(pd.Series(usage, index=v.index), sep="\t")
    return v[["lang", "word", "label", "pair_text"]].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True, help="carpeta de build_train.py (train/val.jsonl, pairs.tsv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base_model", default="xlm-roberta-base")
    ap.add_argument("--adapter_config", default="seq_bn",
                    help="json del adaptador de TartuNLP-ru (misma arquitectura) o un nombre de adapters")
    ap.add_argument("--init_adapter", help="carpeta 'classification' de TartuNLP-ru: partir de sus pesos")
    ap.add_argument("--no_mark", action="store_true", help="los datos NO llevan <t> </t> (m1_v1 sí los lleva)")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4, help="los adaptadores suelen ir bien con 1e-4 a 5e-4")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--max_train_samples", type=int, help="solo para la prueba rápida")
    ap.add_argument("--max_eval_samples", type=int, help="solo para la prueba rápida")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    set_seed(args.seed)
    train_dir, out = Path(args.train_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- datos
    raw = load_dataset("json", data_files={"train": str(train_dir / "train.jsonl"),
                                           "validation": str(train_dir / "val.jsonl")})
    if args.max_train_samples:
        raw["train"] = raw["train"].shuffle(seed=args.seed).select(range(args.max_train_samples))
    if args.max_eval_samples:
        raw["validation"] = raw["validation"].shuffle(seed=args.seed).select(range(args.max_eval_samples))

    tok = AutoTokenizer.from_pretrained(args.base_model)
    n_tok = [len(x) for x in tok(raw["train"]["text"])["input_ids"]]
    truncated = float(np.mean(np.array(n_tok) > args.max_length))
    print(f"Tokens por par: mediana {int(np.median(n_tok))}, p95 {int(np.percentile(n_tok, 95))}; "
          f"truncados con max_length={args.max_length}: {truncated:.1%}")

    def encode(batch):
        return tok(batch["text"], truncation=True, max_length=args.max_length)

    data = raw.map(encode, batched=True, remove_columns=["text"])

    # ---------------- modelo: XLM-R congelado + adaptador + cabeza de 2 capas (como TartuNLP)
    model = AutoAdapterModel.from_pretrained(args.base_model)
    adapters.init(model)
    if args.init_adapter:
        cfg = AdapterConfig.load(str(Path(args.init_adapter) / "adapter_config.json"))
        model.load_adapter(args.init_adapter, config=cfg, with_head=True)
        print("Partiendo de los pesos de", args.init_adapter)
    else:
        cfg = AdapterConfig.load(args.adapter_config)
        model.add_adapter(NAME, config=cfg)
        model.add_classification_head(NAME, num_labels=2, layers=2, activation_function="tanh")
    model.train_adapter(NAME)          # congela XLM-R; entrena solo adaptador + cabeza
    model.set_active_adapters(NAME)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"Parámetros entrenables: {n_train / 1e6:.2f} M de {n_all / 1e6:.0f} M ({n_train / n_all:.2%})")

    # ---------------- entrenamiento (se guarda el mejor epoch según el AUC de la val)
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        warmup_ratio=0.06,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="auc",
        greater_is_better=True,
        logging_steps=100,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=args.seed,
    )
    trainer = AdapterTrainer(model=model, args=targs, train_dataset=data["train"],
                             eval_dataset=data["validation"], tokenizer=tok,
                             data_collator=DataCollatorWithPadding(tok),
                             compute_metrics=compute_metrics)
    trainer.train()
    final = trainer.evaluate()
    print("Val (mejor epoch):", json.dumps(final, indent=2))
    model.save_adapter(str(out / NAME), NAME, with_head=True)

    # ---------------- predicciones de la val con idioma y palabra
    v = val_frame(train_dir, mark=not args.no_mark)
    if args.max_eval_samples:
        v = v.sample(min(len(v), args.max_eval_samples), random_state=args.seed).reset_index(drop=True)
    pred = trainer.predict(Dataset.from_dict({"text": v["pair_text"].tolist()})
                           .map(encode, batched=True, remove_columns=["text"]))
    logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
    v["prob"] = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    v.drop(columns=["pair_text"]).to_csv(out / "val_preds.tsv", sep="\t", index=False)

    info = {"args": vars(args), "truncated_frac": truncated, "val": final,
            "trainable_params": n_train}
    (out / "train_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"→ {out / NAME} · {out / 'val_preds.tsv'} · {out / 'train_info.json'}")


if __name__ == "__main__":
    main()
