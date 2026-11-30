## Training data sources and competition rules (Subtask 2)

Status: 2026-11-30. Not a systematic literature search; built from the task pages, the LSCDBenchmark catalogue and AXOLOTL-24 papers.

### Competition rules – what they mean for us
| Rule | What it says | Consequence |
|---|---|---|
| §4 External resources | Public resources allowed: pretrained models, corpora, dictionaries, lexical resources, libraries | AXOLOTL, WiC-TSV, SemCor, Wiktionary, XL-WSD, XLM-R, LLMs OK. **Document all of them in the paper** |
| §3 Use of data | Evaluation data may not be annotated by hand, added to training data or used to train, evaluate or improve models | No training on evaluation sentences/definitions or on data generated from them. **Remove the 132 evaluation words from all training data when published (10 and 21 Jan) and retrain if needed** |
| §3 Licences | Respect dataset licences | GWSD comes from the OED; Wiktionary is CC BY-SA |
| §5 Submissions | Automatic predictions only; several submissions, the best counts | No manual label edits; we can submit several variants |
| §6 Fair play | No reverse engineering of evaluation data | – |
| §9 Reproducibility | Code release recommended | Keep repo, tests and notes tidy |

The task page says both subtasks are **designed as unsupervised**, gives the 10 Swedish words to tune parameters, and explicitly encourages using other datasets (e.g. their English synthetic set).

**Grey zone – ask Jana / organizers:**
- Unsupervised adjustments on evaluation predictions (per-word z-score, per-word threshold from the prediction distribution, clustering test usages without labels).
- Generating example sentences from evaluation definitions and comparing them with the usages (prediction only, no training) – the organizers' own prototype approach.
- Any conditions on using LLMs.

Evaluation set: **132 words** in EN, SV, IT, ES, NL, RU; **exactly one definition per word**; same format as the dev (`usages.jsonl` + `definitions.jsonl`); submission `{"word", "sentence_id", "label"}`.

### Sources with real definitions (definition + usage → our format)
| Source | Languages | Notes |
|---|---|---|
| AXOLOTL-24 (`ltgoslo/axolotl24_shared_task`) | RU, FI (+ DE test) | What TartuNLP was trained on. Used in M1 v1 |
| SO 2009 web version (Svensk ordbok) | SV | CC BY 4.0. Used in M1 v2 (~20k modern Swedish pairs) |
| WiC-TSV | EN | Exactly our format, but small (< 4,000) |
| SemCor + WordNet glosses | EN | Standard WSD training corpus |
| XL-WSD | 18 languages incl. NL, EN, IT (not SV, RU) | BabelNet glosses; silver training data |
| FEWS | EN | Wiktionary glosses, many rare senses |
| **Wiktionary (Dbnary / wiktextract)** | all, **incl. Swedish** | Possible source of Swedish definitions + examples. Dbnary was used by Fedorova et al. 2025 to train definition generators |
| LLM-generated | any | Risk: sentences too "clean" vs real OCR text |

### Sources without definitions (pairs of usages, WiC-style)
- **DWUG** (DE, EN, **SV**, ES), DiscoWUG, RefWUG, NorDiaChange (NO): usage pairs with graded judgments + sense clusters. **DWUG SV: high contamination risk** (same organizers, overlapping periods) – check our words.
- **MCL-WiC, XL-WiC**: multilingual usage pairs.
- **GWSD** (organizers' synthetic English, already in `data/GWSD/`): ~1,940 words × ~300 generated sentences, with `sense_id` (OED-like IDs), offsets and year, **no definitions** (OED definitions are not freely distributable).
- **Janus** (`ChangeIsKey/llama3-janus`): generates period-style sentences for a word sense; English only.

### Swedish historical text
- **Kubhist 2** (1645–1926, CC BY 4.0): use only from 1880 (dev periods start in 1880).
- SO covers ~80 % of historical usages (Lautenschlager et al. 2024: 21.1 % of 1790–1830 usages have no sense in SO).
- SAOB: licence unclear. NRS: discarded.

### What other AXOLOTL-24 teams used
- TartuNLP: task data + Wiktionary definitions, GlossBERT-style with adapters.
- Deep-change: fine-tuned GlossReader on AXOLOTL RU + FI.
