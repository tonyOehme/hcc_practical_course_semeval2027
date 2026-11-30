## P1 – TartuNLP-style core on Subtask 2 (Swedish dev) – results

Notebook: `task2/semeval27_pipeline/notebooks/05_p1_train_m1.ipynb`.
Model: XLM-R base (frozen) + adapter + 2-layer head (TartuNLP architecture), target word marked `<t> </t>`, `hist` preprocessing.
Metric: mean AUC per word (does the model rank the correct usages above the wrong ones? 0.5 = chance).
Criterion fixed before seeing results: < 0.65 not useful · 0.65–0.75 depends · ≥ 0.75 solid.

### Runs

| Run | Training data | DE | EN | FI | RU | SV val | **SV dev** |
|---|---|---|---|---|---|---|---|
| TartuNLP-ru (original, no retraining) | RU (AXOLOTL) | – | – | – | – | – | 0.583 |
| v1 (lr 2e-4, 3 epochs) | 61k pairs FI/RU/DE/EN | 0.719 | 0.723 | 0.633 | 0.700 | – | 0.607 |
| B1 (lr 1e-3, 10 epochs) | same as v1 | 0.500 | 0.510 | 0.512 | 0.509 | – | 0.526 |
| v2 (lr 2e-4, 3 epochs) | v1 + ~20k Swedish pairs (SO 2009) | 0.562 | 0.792 | 0.646 | 0.721 | 0.755 | 0.611 |

DE/EN/FI/RU/SV val = held-out words (not seen in training). SV dev = the official 10 Swedish words.

### Findings
- **The method learns in its own domain.** On the 9 Russian words of the AXOLOTL test split (unseen by both models): original TartuNLP-ru 0.69, our v1 0.77.
- **It does not transfer to the Swedish dev** (0.61 → "not useful").
- **Adding modern Swedish does not fix it.** v2 reaches 0.755 on Swedish validation (SO 2009: short, modern sentences) but only 0.611 on the dev (+0.004 vs v1). With 10 words, ±0.04 is noise; per word, v2 wins on 6 and loses on 4.
  → Same language, ~0.14 gap: the main problem is the **domain** (historical text, expert hypotheses with nuances), not the language.
- **B1 collapsed:** it always predicts the majority class (predicted-positive rate 0 in every epoch, AUC ≈ 0.50). lr 1e-3 is too high; B1 is not evidence about "training longer".
- The DE drop in v2 (0.719 → 0.562) is unreliable: 16 words with few usages each.

### Per word, SV dev (AUC)

| Word | TartuNLP-ru | v1 | v2 |
|---|---|---|---|
| dumpa | 0.47 | 0.54 | 0.50 |
| exportera | 0.49 | 0.65 | 0.71 |
| fru | 0.38 | 0.54 | 0.60 |
| fröken | 0.56 | 0.65 | 0.57 |
| förort | 0.63 | 0.59 | 0.52 |
| herre | 0.85 | 0.74 | 0.71 |
| kvinna | 0.73 | 0.66 | 0.67 |
| motiv | 0.61 | 0.74 | 0.75 |
| skär | 0.52 | 0.50 | 0.61 |
| suga | 0.59 | 0.46 | 0.47 |

### Decision
This core alone does not reach 0.65 on the Swedish dev. It stays as a component (see `combination_and_next_ideas.md`), not as the main system.
Predictions are in Drive: `MyDrive/semeval27/preds/SV.m1_v1.tsv`, `SV.m1_v2.tsv`, `SV.tartunlp_ru.tsv`.
