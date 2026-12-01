"""
Kitchen Buddy demo app (owner: Aditya).

Run from the repo root:
    streamlit run app/app.py

Two tabs:
  1. Spin up a recipe: ingredients in -> matching recipes, each with swap suggestions
  2. Cooked before: recipes you liked -> similar recipes
The sidebar holds the healthy targets that drive the swap suggestions, and the
dietary filter (only shown once the diet stretch goal exists).

Each component uses the teammate's real model when its code and files are
available, and a clearly labelled placeholder otherwise (see app/backends.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root, so `shared`, `task*` import

import pandas as pd
import streamlit as st

from app.backends import NUTRIENTS, load_backends, load_ingredient_names, load_recipe_catalog

st.set_page_config(page_title="Kitchen Buddy", page_icon="🍳", layout="wide")

NUTRIENT_LABELS = {"calories": "Calories", "total_fat_pdv": "Total fat (% DV)", "sugar_pdv": "Sugar (% DV)",
                   "sodium_pdv": "Sodium (% DV)", "protein_pdv": "Protein (% DV)",
                   "sat_fat_pdv": "Saturated fat (% DV)", "carbs_pdv": "Carbs (% DV)"}
DEFAULT_TARGETS = {"calories": "lower", "sugar_pdv": "lower", "sodium_pdv": "lower", "protein_pdv": "higher"}


# ---------------------------------------------------------------------------
# Loading (cached: models and tables load once per app run, not on every click)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading models...")
def get_backends():
    return load_backends()


@st.cache_resource(show_spinner="Loading ingredients...")
def get_ingredients():
    return load_ingredient_names()


@st.cache_resource(show_spinner="Loading recipes...")
def get_catalog():
    return load_recipe_catalog()


backends = get_backends()
ingredient_names, real_vocab = get_ingredients()
catalog, real_catalog = get_catalog()

if "pantry_results" not in st.session_state:
    st.session_state.pantry_results = None
    st.session_state.similar_results = None
    st.session_state.liked = {}               # recipe_id -> name
    st.session_state.swaps = {}               # (recipe_id, targets key) -> swap list
    st.session_state.rewrites = {}            # (recipe_id, swap index) -> steps


# ---------------------------------------------------------------------------
# Sidebar: diet filter and healthy targets
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Your preferences")

    diet = None
    if backends["diets"]:
        diet = st.multiselect("Dietary restrictions", backends["diets"],
                              format_func=lambda d: d.replace("_", " ")) or None

    st.subheader("Healthy targets")
    st.caption("Used to rank the ingredient swaps under each recipe.")
    targets = {}
    for nutrient in NUTRIENTS:
        on = st.checkbox(NUTRIENT_LABELS[nutrient], value=nutrient in DEFAULT_TARGETS, key=f"use_{nutrient}")
        if not on:
            continue
        c1, c2 = st.columns(2)
        direction = c1.radio("Aim", ["lower", "higher"], key=f"dir_{nutrient}",
                             index=0 if DEFAULT_TARGETS.get(nutrient, "lower") == "lower" else 1)
        weight = c2.slider("Weight", 0.0, 2.0, 1.0, 0.1, key=f"w_{nutrient}",
                           help="How much this nutrient counts when ranking swaps")
        limit = None
        if st.toggle("Set a limit", key=f"haslim_{nutrient}"):
            limit = st.number_input("Limit", min_value=0.0, value=500.0 if nutrient == "calories" else 20.0,
                                    key=f"lim_{nutrient}", label_visibility="collapsed")
        targets[nutrient] = {"direction": direction, "weight": weight, "limit": limit}

    with st.expander("Model status"):
        for key in ["pantry", "similar", "swaps", "rewrite"]:
            b = backends[key]
            avg = f", avg {1000 * sum(b.timings) / len(b.timings):.0f} ms" if b.timings else ""
            st.markdown(f"**{b.name}**: {'real model' if b.real else 'placeholder'}{avg}")
            if b.note:
                st.caption(b.note)
        if not real_vocab or not real_catalog:
            st.caption("Ingredient and recipe lists: sample data (processed data not built yet).")

targets_key = repr(sorted((k, v["direction"], v["weight"], v["limit"]) for k, v in targets.items())) + repr(diet)


# ---------------------------------------------------------------------------
# Shared display helpers
# ---------------------------------------------------------------------------

def placeholder_note(*keys):
    fake = [backends[k].name for k in keys if not backends[k].real]
    if fake:
        st.info("Showing placeholder results for: " + ", ".join(fake) + ". See 'Model status' in the sidebar.")


def chips(label, items, color):
    if items:
        st.markdown(f"{label}: " + " ".join(f":{color}-background[{x}]" for x in items))


def show_swaps(recipe_id):
    """Swap suggestions for one recipe, under the current healthy targets."""
    key = (recipe_id, targets_key)
    if key not in st.session_state.swaps:
        st.session_state.swaps[key] = backends["swaps"](recipe_id, targets=targets or None, top_k=5, diet=diet)
    swaps = st.session_state.swaps[key]
    if not targets:
        st.caption("Tip: tick some healthy targets in the sidebar to rank swaps by health gain.")
    if not swaps:
        st.write("No swap suggestions for this recipe.")
        return
    rows = []
    for s in swaps:
        effect = ", ".join(f"{NUTRIENT_LABELS.get(n, n)} {d:+.0f}" for n, d in s["effect"].items() if d)
        rows.append({"Swap": f"{s['ingredient_from']} → {s['ingredient_to']}",
                     "Plausibility": s["plausibility"], "Effect (estimated)": effect or "none",
                     "Health gain": s["gain"], "Score": s["score"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={"Plausibility": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                format="%.2f")})
    # optional stretch goal: rewrite the recipe steps for a chosen swap
    choice = st.selectbox("Rewrite the steps for a swap", ["(choose a swap)"] + [r["Swap"] for r in rows],
                          key=f"rw_choice_{recipe_id}")
    if choice != "(choose a swap)":
        idx = [r["Swap"] for r in rows].index(choice)
        rkey = (recipe_id, targets_key, idx)
        if st.button("Rewrite steps", key=f"rw_btn_{recipe_id}"):
            st.session_state.rewrites[rkey] = backends["rewrite"](recipe_id, swaps[idx])
        for i, step in enumerate(st.session_state.rewrites.get(rkey, []), 1):
            st.markdown(f"{i}. {step}")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.title("🍳 Kitchen Buddy")
st.caption("Skip the \"what do I cook?\" decision.")
tab_pantry, tab_cooked = st.tabs(["Spin up a recipe", "Cooked before, try this"])

# ----- Tab 1: ingredients in, recipes out ------------------------------------
with tab_pantry:
    st.subheader("What's in your kitchen?")
    picked = st.multiselect("Ingredients you have", ingredient_names, placeholder="Start typing an ingredient...")
    extra = st.text_input("Anything not in the list? (comma-separated)", placeholder="e.g. smoked paprika, tofu")
    c1, c2 = st.columns([1, 3])
    top_k = c1.number_input("How many recipes", 1, 30, 10)
    pantry = picked + [x.strip() for x in extra.split(",") if x.strip()]

    if st.button("Find recipes", type="primary", disabled=not pantry):
        with st.spinner("Finding recipes..."):
            st.session_state.pantry_results = backends["pantry"](pantry, top_k=int(top_k), diet=diet)
        st.session_state.pantry_query = pantry

    results = st.session_state.pantry_results
    if results is not None:
        placeholder_note("pantry", "swaps")
        if not results:
            st.warning("No recipes matched. Check the spelling, or add a few more ingredients.")
        for rank, r in enumerate(results, 1):
            with st.container(border=True):
                left, right = st.columns([4, 1])
                left.markdown(f"**{rank}. {r['name'].title()}**")
                right.metric("Match", f"{r['coverage']:.0%}", help="Share of the recipe's main ingredients you have")
                chips("You have", r["matched"], "green")
                chips("Missing", r["missing"], "orange")
                # swaps are computed only when asked for: an expander would run them for every recipe
                if st.toggle("Show healthier swaps", key=f"swaps_{r['recipe_id']}"):
                    with st.spinner("Finding swaps..."):
                        show_swaps(r["recipe_id"])

# ----- Tab 2: recipes cooked before, similar recipes out ---------------------
with tab_cooked:
    st.subheader("Recipes you've cooked and liked")
    query = st.text_input("Search recipes by name", placeholder="e.g. lasagna")
    if query.strip():
        hits = catalog[catalog["name"].str.contains(query.strip(), case=False, regex=False, na=False)].head(15)
        if hits.empty:
            st.caption("No recipes with that name.")
        for rid, name in zip(hits["recipe_id"], hits["name"]):
            c1, c2 = st.columns([5, 1])
            c1.write(name.title())
            if c2.button("Add", key=f"add_{rid}", disabled=int(rid) in st.session_state.liked):
                st.session_state.liked[int(rid)] = name
                st.rerun()

    if st.session_state.liked:
        st.markdown("**Your liked recipes**")
        for rid, name in list(st.session_state.liked.items()):
            c1, c2 = st.columns([5, 1])
            c1.write(f"• {name.title()}")
            if c2.button("Remove", key=f"rm_{rid}"):
                del st.session_state.liked[rid]
                st.rerun()

    if st.button("Recommend", type="primary", disabled=not st.session_state.liked):
        liked_ids = list(st.session_state.liked)
        with st.spinner("Finding similar recipes..."):
            st.session_state.similar_results = backends["similar"](liked_ids, top_k=10, exclude_ids=liked_ids, diet=diet)

    results = st.session_state.similar_results
    if results is not None:
        placeholder_note("similar")
        if not results:
            st.warning("No recommendations for these recipes.")
        for rank, r in enumerate(results, 1):
            with st.container(border=True):
                st.markdown(f"**{rank}. {r['name'].title()}**")
                chips("Shares ingredients", r["shared_ingredients"][:8], "blue")
                chips("Shares tags", r["shared_tags"][:6], "violet")
