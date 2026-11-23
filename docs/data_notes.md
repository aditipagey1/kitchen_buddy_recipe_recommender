# Data notes

How `data/processed/` was built, and every judgment call behind it. Written by
Shivam (Part 1). Numbers come from `data_pipeline/build_processed.py` and
`data_pipeline/make_splits.py`; the split funnel is in `split_summary.md`.

## 1. Sources

| Source | Where | What it gives us |
| --- | --- | --- |
| Food.com Recipe & Review Data | Kaggle `shuyangli94/food-com-recipes-and-user-interactions` | 231,637 recipes (name, minutes, tags, nutrition, steps, description, ingredients) and 1,132,367 reviews (user, recipe, date, rating, text) |
| RecipePairs 1.5.0 | Hugging Face `lishuyang/recipepairs` | 6,908,697 base to target recipe pairs with name overlap, IOU and target dietary categories, over a 459,052-recipe Food.com dump |

Food.com data was collected for **Majumder et al., "Generating Personalized
Recipes from Historical User Preferences", EMNLP 2019**. RecipePairs was released
with **Li et al., "SHARE: a System for Hierarchical Assistive Recipe Editing",
EMNLP 2022**. Both are research releases of scraped Food.com content: the recipes
are user-submitted, so field quality varies and the nutrition is Food.com's own
estimate, not a measurement.

Download with `python -m data_pipeline.download` (needs a Kaggle token; the
RecipePairs half needs none). Nothing under `data/raw/` is ever edited.

## 2. Nutrition order: verified

The seven-element `nutrition` list is assumed to be
`calories, total_fat_pdv, sugar_pdv, sodium_pdv, protein_pdv, sat_fat_pdv, carbs_pdv`
(PDV = percent daily value). **The assumed order is correct.** Two checks:

1. **Calorie reconstruction.** Turning the PDV columns back into grams with FDA
   daily values (fat 65 g, protein 50 g, carbs 300 g) and computing
   `9*fat + 4*carbs + 4*protein` gives **r = 0.9955** against the stated
   `calories` over 230,407 recipes. Only the documented assignment of fat,
   protein and carbs produces that agreement.
2. **Recipes we can reason about.** `100 chocolate cake`: sugar_pdv 1306,
   sat_fat_pdv 369. `addictive dill pickles`: sodium_pdv 946 with sugar_pdv 9.
   `magic chicken noodle soup`: 316 calories, sodium_pdv 2. Each extreme lands
   in the column the dish predicts.

No renaming was needed, so every downstream file uses these names.

## 3. Ingredient normalization

`shared/text.py: normalize_ingredient` is the only normalizer; nobody writes
their own, or the vocabularies stop agreeing. Steps, in order: lowercase, drop
parenthetical asides, drop digits and punctuation (which also splits hyphens),
remove preparation and size words, remove unit words, strip stopwords at the
ends, singularize, then apply the variant map.

Rules worth stating because they are judgment calls:

* **Unit words are removed only if something else survives.** `fresh garlic
  cloves` becomes `garlic`, but a bare `cloves` stays `clove` -- otherwise the
  clove spice disappears from the vocabulary entirely.
* **Stopwords are stripped at the ends only.** `1 cup of sugar` becomes `sugar`
  while `cream of tartar` is kept whole.
* **Deliberate merges** (`VARIANT_MAP`), all unambiguous synonyms or repairs of
  a token the rules above damaged: `catsup`→`ketchup`, `garbanzo bean`→
  `chickpea`, `scallion`→`green onion`, `aubergine`→`eggplant`, `courgette`→
  `zucchini`, `capsicum`→`bell pepper`, `virgin olive oil`→`olive oil` (from
  "extra virgin olive oil", where `extra` is a size word), `bay`→`bay leaf`
  (from "bay leaves"), `salt black pepper`→`salt and pepper` (Food.com stores
  "salt & freshly ground black pepper" as one entry), `confectioner sugar`→
  `powdered sugar`.
* **`all purpose flour` is deliberately NOT merged into `flour`.** They behave
  differently and Task 3 needs to swap between them. A unit test pins this.

**Conflations we accept.** The prep-word rules merge some pairs a cook would
distinguish: `ground beef`→`beef`, `whole wheat flour`→`wheat flour`,
`crushed red pepper flakes`→`red pepper` (which collides with the vegetable
sense, already ambiguous in the source), `dry mustard`→`mustard`,
`whole milk`→`milk`. Removing "ground" is necessary for spices
(`ground cinnamon`→`cinnamon`), so these come as a package.

14,942 distinct raw Food.com strings collapse to 11,912 normalized forms. The
200 most frequent raw-to-normalized mappings were checked by eye and are saved
in `normalization_audit.csv`; four of the merges above came out of that review.

## 4. Staples

Frequency was computed over all normalized ingredients, and the top 70 by
recipe count were reviewed by hand. The 15 chosen staples are in
`data/processed/staples.json`:

> salt, kosher salt, sea salt, pepper, black pepper, white pepper,
> salt and pepper, water, sugar, butter, flour, all purpose flour, oil,
> olive oil, vegetable oil

They account for **22.3% of all ingredient mentions**. The rule is "a kitchen
is assumed to have it": seasonings, water, fats, sugar and flour.

**`egg`, `milk`, `garlic` and `onion` were excluded even though they are in the
top 10.** They are frequent but recipe-defining -- an omelette is defined by its
eggs -- so dropping them would make core ingredient sets uninformative and let
the pantry task match on almost nothing.

Every recipe therefore carries two lists: `ingredient_ids` (everything) and
`core_ingredient_ids` (staples removed). Task 1 matches on the core list.
After removal the core sets are: 17,626 recipes with 0-2, 147,719 with 3-5,
253,728 with 6-10, 62,463 with 11+. The 316,474 recipes with at least 6 core
ingredients are the eligible pool for pantry queries.

## 5. Vocabularies and outliers

* `ingredient_vocab.json`: 12,368 normalized ingredients, **6,752** kept at
  frequency >= 5. The cutoff drops only 0.23% of all ingredient mentions
  (9,915 of 4,372,695) and leaves no recipe with an empty ingredient list.
* `tag_vocab.json`: 552 tags, **498** kept at frequency >= 5.
* **Nutrition outliers are clipped at the 99.9% quantile, not dropped**, so the
  retrieval pool stays whole. This caps about 230 recipes per nutrient
  (`calories` max 434,360 to a cap of 8,291 -- the extremes are serving-size
  errors in user submissions, e.g. a whole-batch entry).

## 6. Unified recipe table

RecipePairs references recipes Food.com's public CSV does not contain, and every
recipe a pair mentions has to exist or Task 3 breaks. So `recipes.parquet` is the
union of both, tagged by `source`:

| source | recipes | meaning |
| --- | ---: | --- |
| `both` | 209,153 | in Food.com and in the RecipePairs dump |
| `pairs` | 249,899 | only in the RecipePairs dump |
| `foodcom` | 22,484 | only in Food.com |

Total **481,536**. An assertion confirms all 306,086 recipes referenced by
`pairs.parquet` are present.

**Consequence everyone must handle: 51.9% of rows have null `minutes`,
`calories`, the other six nutrients, and `description`.** The RecipePairs dump
ships none of those fields, so every `source='pairs'` recipe is missing them.
Filter on `source` or on `calories.notna()` for anything nutrition-based.
Those recipes also have an empty `tags` list, and their `steps` came as one
string that we split on `;`.

Extra column beyond the contract: **`pairs_categories`**, RecipePairs' own
dietary labels (`vegetarian`, `gluten_free`, `dairy_free`, `low_calorie`,
`low_sugar`, `low_carb`) for the 231,637 recipes it covers. Free cross-check
for the diet-filter stretch, alongside the Food.com tags.

`n_ingredients` and `n_steps` keep Food.com's own counts where they exist (the
raw list length, before normalization deduplicates), so they can differ from
`len(ingredient_ids)`. Use `len()` on the id lists when the exact count matters.

## 7. Interactions

1,132,367 rows, 226,570 users, 231,637 recipes. Deduplicating on
`(user_id, recipe_id, date)` removed **0** rows -- the source is already clean
on that key, but the step stays in the pipeline.

Ratings are heavily skewed: 5 appears 816,364 times, 4 appears 187,360, and
**`rating == 0` appears 60,847 times**. A 0 is a review with no star rating, not
a one-star-equivalent dislike. Positives are `rating >= 4`, so 0s are simply
excluded there, but the optional rating-prediction task
(`task2_ratings_*.parquet`) includes every rating value as specified -- whoever
uses those files should decide whether to drop the 0s and say so.

## 8. Known limitations

* **`minutes` contains sentinels.** The max is 2,147,483,647 (int32 max);
  2,000 recipes claim over a day and 1,094 claim 0 minutes. Left faithful to the
  source rather than silently clipped -- cap it for plots and for any model.
* Nutrition is Food.com's estimate per serving, and serving sizes are
  inconsistent between recipes. Treat nutrition effects as estimates, never
  measurements.
* No quantities anywhere: ingredient lists are names only, so "a pinch of
  saffron" and "two cups of rice" are the same kind of token.
* The two sources normalize differently. RecipePairs ingredients arrive already
  lemmatized and coarse (3,128 distinct strings against Food.com's 14,942), so
  `source='pairs'` recipes have blunter ingredient lists even after our
  normalization.

## 9. Environment note

`requirements.txt` is the shared file and was left untouched. The pipeline needs
two packages not listed there -- **`kaggle`** and **`huggingface_hub`** -- which
should be added when the versions are next pinned. Part 1 ran without `torch`,
`transformers`, `gensim` or `streamlit`; those are installed by whoever needs
them. The venv used Python 3.11 with pandas 3.1.1, numpy 2.4.6 and pyarrow 26.
