## Subtask 2 – Plan overview (TartuNLP line + XL-LEXEME)

Status: 2026-11-30. Owner: Athanasios. Detailed working notes live in Obsidian; this is the shared summary.

**Rule:** questions and success criteria are fixed **before** looking at results.

**Background hypothesis:** the models judge the **topic** of the sentence, not the **sense** of the word. (The 10-error review only partly supports this: topic explains ~3/10 errors; see `error_review_10_cases.md`.)

### Structure: one core + modules

| | Question | Status |
|---|---|---|
| **P0** | How were the labels annotated? One sense shown → yes/no (U-S), or all senses shown → choose (U-SI)? | Open – ask Jana / organizers. The organizers' annotation paper (*Annotating Word Meanings Over Time*) tests both with *motiv* and *konduktör* and recommends U-SI. Also: what happened to "cannot decide" usages (OCR noise / ambiguous)? |
| **P1** | Does the examiner (TartuNLP-style cross-encoder: definition + sentence → probability) separate senses if trained well? | **Done:** no on the Swedish dev (best 0.611 AUC). See `p1_tartunlp_core_sv.md` |
| **P2** | Does giving **alternative senses** to choose from (instead of verifying one sense yes/no) help? | Idea. 71 % of the original errors were another sense of the same word. Alternatives from SO/SAOB, Wiktionary or an LLM (filter overlaps). Value depends on P0 |
| **P3** | Does forcing **coherence between similar usages** (decide per group of usages, XL-LEXEME neighbours) help? | Idea, doubtful. Cheap test first: for each dev usage, how often do its nearest XL-LEXEME neighbours share its gold label? ~90 % → worth it; ~60 % → drop. Clusters ≠ senses (Giulianelli 2020) |
| **P4** | Does forcing attention to what reveals the sense (syntax / dependency heads, masked-word substitutes) help? | On hold. Parsers (Stanza, UDPipe, spaCy) are trained on modern text → check on ~20 historical dev sentences first |
| **P5** | How do we go from a score to yes/no? | Decided last. With the same scores, a good per-word threshold would raise F1 0.443 → 0.535; "always yes" gets 0.472. Options: threshold calibrated on multilingual val (never on dev), winning sense (P2), per-group decision (P3), use model doubt |
| **T** | Always measure per language, per period and per word | Accept only what improves on average **without clearly hurting any language**. Nothing tuned on the 10 Swedish words. With 10 words, ±0.03–0.04 is noise. Word difficulty varies for humans too (agreement 0.55 on *twist*, 0.89 on *motiv*) |

### Overlaps between modules (test them together, not only one by one)
- P1 × P2: implicit contrast (hard negatives in training) vs explicit contrast (at prediction). P2's alternatives can be P1's training negatives.
- P2 × P3: alternatives can be definitions **or** groups of usages.
- P2 × P5 and P3 × P5: choosing the winning sense / deciding per group already **is** a decision rule.
- P1 × P4: syntax or substitutes may just change the examiner's input.
- P0 × P2: if annotation was U-SI, P2 imitates how labels were made.

### Ideas without their own module yet
1. **Decide per group** of usages (→ P3).
2. **"Which sense is it?"** instead of yes/no (→ P2).
3. **Use time.** Senses appear and grow gradually: smooth the share of "yes" across neighbouring periods, or assume a sense cannot exist before some date. Risk: shortcuts ("old text → sense X") that fail on test words changing in the other direction. Time as soft evidence, never as a rule learned from the dev.
4. **Human-centered: disagreement as signal.** An LLM that judges, explains and says when it doubts – do its doubts match the cases that are hard for people?
5. **Yes/no prototypes with Kubhist + LLM** (2026-11-29): take ~50 real sentences per word that are **not** from the test (Kubhist 2 for 1880–1926, CC BY 4.0; a modern Språkbanken news corpus for 2006–2023), let an LLM label them yes/no with the full hypothesis, embed with XL-LEXEME → a "yes" prototype and a "no" prototype; score = sim(yes) − sim(no), no threshold. Cost ~6,600 LLM calls; grey zone (material generated from test hypotheses) → ask.
6. **Idea A (definition generation)** and **Idea B (synthetic examples → XL-LEXEME prototype)**: see `combination_and_next_ideas.md`.

### Pending decisions (Athanasios)
- Success criteria for P2 and P3.
- Order of modules after P1.
- Ideas 3 and 4: own module or inside another one?

### Dates
Evaluation words: 10 and 21 Jan 2027 (Subtask 2 data with definitions on 21 Jan). Evaluation window 22–31 Jan. Poster 2 Feb 2027.
