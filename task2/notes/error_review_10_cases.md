## Review of 10 errors (topic vs sense) – Swedish dev, original TartuNLP-ru

Date: 2026-11-28. Model: TartuNLP-ru without retraining, threshold 0.35. 8 false positives (one per word, confident but not extreme) and 2 false negatives. Sentences and definitions translated from Swedish.

**Categories:** **T** = driven by the sentence **topic** · **S** = another sense with no topic cue (the model only sees the word) · **C** = nuance of **connotation / reference** (generic vs specific, social class, social load) · **N** = fails on something obvious · **E** = gold label looks doubtful.

| # | Word · period · error | Definition (target sense) | Usage (key word in bold) | Athanasios | Claude |
|---|---|---|---|---|---|
| 1 | herre · 2006 · FP (p 0.68) | Upper-class man, emphasis on privilege and social standing; distinguished, powerful man, magnate, aristocrat; gentleman | Prize money for the winners of both the **men's** (*herr-*) and women's singles at the French championships… | S | S |
| 2 | fröken · 1904 · FP (p 0.61) | Married or unmarried working woman, mainly at school, shop, post office, bank | As substitute teacher at the Huskvarna factory schools, **Miss** (*fröken*) Hilma Alice Mattisson has been admitted… | E | T (teacher ↔ "school"), maybe E – here *fröken* is the title "Miss" |
| 3 | kvinna · 1904 · FP (p 0.64) | General term for womankind / all women of a country or community (often "the woman") | …qualities that, when found together in old **women**, make them repulsive… | S | C (specific old women, not women in general) |
| 4 | motiv · 1880 · FP (p 0.77) | Subject of artistic representation in visual art and literature | (OCR noise) …I only claim that there are **motives** for our will, but the decision itself is more or less free | T / N | S (motive = reason) |
| 5 | förort · 2006 · FP (p 0.60) | Immigrant-dense district outside the inner city; implicitly linked to the Million Programme | …more like a hectic airport than a shopping centre in a **suburb** outside Stockholm | C | C (neutral suburb, no immigration load) |
| 6 | suga · 2018 · FP (p 0.74) | Draw liquid or gas into the mouth by suction; or suck a solid object in the mouth | Air is blown in through the ceiling and then **extracted** (*sugs ut*) through vents in the walls | S | T (air ≈ "gas" in the definition) |
| 7 | dumpa · 2018 · FP (p 0.59) | Let something fall; put or lower down | Products that can no longer be sold in the US risk being **dumped** on the European market | S | S (trade dumping) |
| 8 | skär · 1888 · FP (p 0.73) | Clear, bright, sheer; pure, light and beautiful; shining white, fair-skinned | …it is violet, orange, lilac, steel grey, it is **pink** (*skärt*) like the finest rose petal, and finally white as snow | S (topic of colours, but clearly S) | T (colours, white, beauty) |
| 9 | fru · 1888 · FN (p 0.09) | Wife, married woman (regardless of class) | (short fragment) …says **the lady** (*frun*) thoughtfully. She never wants to go to a ball… | doubtful with such a short fragment | N (or short context) |
| 10 | exportera · 2018 · FN (p 0.21) | Take a product out of a country (to another country) | …thinks it is wrong that Swedish weapons are **exported** to dictatorships | N | N |

**Balance (orientative, 10 cases):** topic explains only ~3/10. "Only sees the word" (S) and connotation (C) weigh as much or more. The N cases (exportera) suggest the Russian model simply does not understand Swedish well.

### Context measured on the whole dev
- **Literal word overlap explains little:** sentence and definition share ~0.1 content words on average; overlap barely predicts the label (AUC ≈ 0.5 for all words). The "lexical overlap shortcut" is weaker than we thought.
- **The model says "yes" almost always:** 1,126 false positives vs 590 true positives.
- **Share of positives varies enormously per word:** fröken 5.7 %, herre 7.1 %, motiv 18 %, kvinna 23 %, förort 49 %, fru 89 %, exportera 95 % → one global threshold cannot work.
- **Several definitions are not dictionary senses but hypotheses with a social load ("facets"):** *förort* (immigration, Million Programme), *herre* (upper class, privilege), *fru* (regardless of class), *kvinna* (generic reference). No training data has negatives of the type "same sense without the nuance".
- **Change over time in the dev** (share of positives per period): *herre* 7–29 % in old periods → 0 % modern; *fröken* 26 % in 1912–15 → 0 % modern; *kvinna* decreases; *fru* rises to ~100 %; *förort* peaks in 2018–19.
- The dev is not the pilot of the annotation paper: only *motiv* overlaps.
