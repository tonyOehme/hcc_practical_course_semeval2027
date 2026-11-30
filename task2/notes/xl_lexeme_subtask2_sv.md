## XL-LEXEME on Subtask 2 (Swedish dev) – results

XL-LEXEME without training: similarity between each usage and the definition, predict 1 if above a threshold.
**Score:** 0.508 positive-class F1 (Codabench metric), vs. 0.472 for "always yes".

| Word | Usages | False positives | False negatives |
|---|---|---|---|
| kvinna | 290 | **210** | 9 |
| förort | 150 | 56 | 22 |
| herre | 283 | 49 | 9 |
| fru | 274 | 26 | 21 |
| dumpa | 145 | 8 | **41** |
| skär | 98 | 4 | **27** |

- **Too many false positives (kvinna, förort, herre):** the model says "yes" too often. In *kvinna*, every sentence is about women, so all of them look similar to the definition "women in general", and the model can't tell it apart from "one specific woman".
- **Too many false negatives (skär, dumpa):** the model almost never says "yes", so it misses the sense even when it's there.
- **Cause:** one threshold for all words, but the similarity level is very different from word to word. For *kvinna* and *skär*, correct and wrong usages even get the same similarity, so no threshold would work.
