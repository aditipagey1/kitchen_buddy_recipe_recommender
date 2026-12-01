# Demo script (for the video)

Three inputs that show each part of the app. **Re-check these once the real models
are connected** (Day 6-7) and replace any that give dull results; note the actual
outputs here so the recording goes smoothly.

Start the app from the repo root: `streamlit run app/app.py`. Open "Model status" in
the sidebar first and confirm every component says "real model".

## 1. Spin up a recipe (Task 1) plus swaps (Task 3)

- Sidebar: keep Calories, Sugar and Sodium on "lower", Protein on "higher".
- Ingredients: `chicken breast`, `rice`, `soy sauce`, `garlic`, `broccoli`
- Click **Find recipes**. Point out: match %, "You have" vs "Missing", and that a near
  match counts (soft matching, e.g. "vanilla (for vanilla extract)").
- Turn on **Show healthier swaps** under the first recipe. Point out: plausibility, the
  estimated nutrient effect, and the health gain. Then change Sodium to weight 2.0
  and show the swap ranking change.

## 2. Soft matching beats exact matching (Task 1)

- Ingredients: `parmesan`, `pasta`, `butter`, `cream`
- Show recipes that need "parmesan cheese" or "heavy cream" still rank high:
  exact-match Jaccard would miss these.

## 3. Cooked before, try this (Task 2)

- Search `lasagna`, add one; search `enchilada`, add one.
- Click **Recommend**. Point out the shared ingredients and tags as the reason for
  each recommendation.

## Notes for recording

- Stay on one input per part; the demo segment is about 2 minutes.
- If a request is slow, mention the first call loads the models (it is cached after).
- Stretch goals: if `shared/diet.py` exists, show the dietary filter in the sidebar;
  if `task3_swaps/textgen.py` exists, show "Rewrite steps" under a swap.
