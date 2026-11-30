## Combining XL-LEXEME and the TartuNLP core + next ideas (2026-11-30)

### 1. XL-LEXEME and v2 are complementary
Same 1,983 Swedish dev usages, AUC per word (XL-LEXEME = similarity usage–definition, no training; v2 = see `p1_tartunlp_core_sv.md`):

| Word | XL-LEXEME | v2 | Average of ranks |
|---|---|---|---|
| kvinna | 0.33 | **0.67** | 0.49 |
| fru | 0.42 | **0.60** | 0.51 |
| skär | 0.49 | **0.61** | 0.56 |
| förort | 0.54 | 0.52 | 0.53 |
| dumpa | **0.59** | 0.50 | 0.56 |
| fröken | **0.80** | 0.57 | 0.74 |
| herre | **0.81** | 0.71 | 0.84 |
| motiv | **0.97** | 0.75 | 0.90 |
| suga | **0.97** | 0.47 | 0.77 |
| exportera | **0.99** | 0.71 | 0.93 |
| **Mean** | **0.691** | 0.611 | 0.684 |

- The two models barely agree (mean Spearman correlation per word: 0.11). v2 wins exactly where XL-LEXEME fails.
- **Ceiling if we picked the best model per word: 0.755.** But choosing with the dev labels is cheating; we need a rule that does not use labels.
- **Why the first combination always returned XL-LEXEME:** choosing the better model globally always picks XL-LEXEME (0.69 > 0.58/0.61). The gain only exists per word.
- **Simple averaging does not help** (0.684): on *kvinna* XL-LEXEME ranks the wrong way round (AUC 0.33), so averaging destroys the word v2 gets right, and v2 drags down the words where XL-LEXEME is almost perfect.
- **Spread of XL-LEXEME scores is not a reliable selection signal.** It correlates with AUC (Spearman 0.64 over 10 words), but AUC only depends on order: *exportera* has very close scores and AUC 0.99. The real issue on *kvinna* is that correct and wrong usages are mixed (mean similarity 0.84 vs 0.86).
- Open: find a label-free rule on our multilingual validation (~150 words FI/RU/DE/EN), then apply it once to the Swedish dev. Requires XL-LEXEME predictions on that validation set.
- *fru* and *skär* fail with every model.

### 2. Idea A – definition vs definition (serial: output of one model = input of the other)
XL-LEXEME was trained to compare usage with usage (WiC), not usage with definition. Idea: a generator writes what the word means in each sentence, then we compare that generated definition with the target definition.
- Paper: Giulianelli et al. 2023, *Interpretable Word Sense Representations via Definition Generation* – https://aclanthology.org/2023.acl-long.176 (generated definitions beat usage embeddings on WiC-style similarity).
- Follow-up: Fedorova et al. 2025, *Explaining novel senses using definition generation with open language models* – https://arxiv.org/abs/2509.26181 (encoder-decoder ≈ decoder-only; only FI/RU/DE evaluated; generators inherit the biases of the dictionaries they were trained on).
- Free models on Hugging Face: `ltg/mt0-definition-en-xl`, `-no-xl`, `-ru-xl` (no Swedish; Norwegian is close). Fits a Colab T4. Cost 0 €.
- Notebook: `task2/semeval27_pipeline/notebooks/06_idea_a_definiciones.ipynb` (eye test first, then full dev SV, AUC vs XL-LEXEME 0.69). **Not run yet.**
- Risk: dictionary-trained generators write dictionary-style definitions, which usually lack the nuances of our hypotheses (*förort* = immigrant-dense suburb; *herre* = with emphasis on privilege). Check *förort* / *herre* / *kvinna* in the eye test.
- Bonus: interpretable – every decision comes with a readable definition (human-centered).

### 3. Idea B – give XL-LEXEME examples instead of a definition
Generate 15–20 example sentences per target definition (with an LLM), embed them with XL-LEXEME, average them into a prototype and rank the real usages by cosine to the prototype. This is the organizers' approach: Cassotti & Tahmasebi 2025, *A Hypothesis-Driven Framework for Detecting Lexical Semantic Change* – https://aclanthology.org/2025.clicit-1.19 ; synthetic usages also work for training: *Sense-specific Historical Word Usage Generation* (TACL 2025).
- Cheap: the LLM is called once per definition (10 for the dev, ~132 for the test), not per usage → fits the free Gemini tier. XL-LEXEME runs for free.
- Can target nuances: generate examples *with* the nuance (positives) and *without* it (contrast).
- Not implemented yet.

### 4. LLM as a judge – on hold (budget: 50 € total)
One call per usage (thousands for the test). Literature says it is not automatically better: Periti & Tahmasebi 2024 – GPT-4 is comparable to XL-LEXEME on WiC/WSI/GCD (https://arxiv.org/abs/2402.12011). Possibly only for doubtful cases, inside a combination.

### 5. Open questions
- Is label 1 "the usage has this sense" or "the usage fits this hypothesis (sense + condition)"? *herre* = upper-class man *with emphasis on privilege*. Ask Jana (annotation guidelines).
- Time periods: we ignore them. Using them risks shortcuts ("old text → sense X") that break on test words changing in the other direction. What does the date add that the sentence does not?
- Human-centered: who uses the output (a historical linguist with a hypothesis?) and what do they need – yes/no, a ranked list, an explanation? Which error is worse for them?
- Someone reports 0.76 on the Codabench SV dev leaderboard ("with train/dev data"). Unknown method; if dev labels were used it is not comparable (our leaky runs reach 0.98).

### Always report
Positive-class F1 (Codabench), macro-F1, mean AUC per word and % predicted "yes"; compare with "always yes" (0.472 positive-class F1).
