"""The one ingredient normalizer. Everyone uses this; nobody writes their own.

``normalize_ingredient`` maps a raw Food.com ingredient string to a canonical
form so that the vocabulary, the staples list and every model agree on what an
ingredient is. The rules and the deliberate merges are documented in
``docs/data_notes.md``.
"""

import re

# Dropped only when something else remains, so the spice "cloves" survives while
# "garlic cloves" loses its unit.
UNITS = {
    "cup", "cups", "tablespoon", "tablespoons", "tbsp", "teaspoon", "teaspoons", "tsp",
    "ounce", "ounces", "oz", "pound", "pounds", "lb", "lbs", "gram", "grams", "g",
    "kg", "ml", "liter", "liters", "pint", "quart", "gallon", "inch", "dash", "pinch",
    "clove", "cloves", "can", "cans", "package", "packages", "pkg", "jar", "bottle",
    "container", "slice", "slices", "piece", "pieces", "stick", "sticks",
}

# Preparation, size and form words that describe the same ingredient.
PREP_WORDS = {
    "chopped", "minced", "diced", "sliced", "shredded", "grated", "crushed", "mashed",
    "ground", "melted", "softened", "cooked", "uncooked", "raw", "peeled", "pitted",
    "seeded", "rinsed", "drained", "thawed", "beaten", "divided", "optional",
    "fresh", "freshly", "frozen", "dried", "dry", "canned", "prepared", "packed",
    "large", "small", "medium", "extra", "jumbo", "baby", "whole", "halves", "half",
    "boneless", "skinless", "lean", "ripe", "coarse", "coarsely", "finely", "thin",
    "thinly", "leaves", "leaf", "sprig", "sprigs", "kernels", "cubes", "flakes",
    "granulated", "unsalted", "salted", "sweetened", "unsweetened", "warm", "cold",
    "hot", "room", "temperature", "firmly", "about", "plus", "more", "needed", "taste",
}

# Deliberate synonym merges (spelling and regional variants only -- we do not
# merge things that cook differently, so "all purpose flour" stays distinct
# from "flour").
VARIANT_MAP = {
    "catsup": "ketchup",
    "garbanzo bean": "chickpea",
    "scallion": "green onion",
    "aubergine": "eggplant",
    "courgette": "zucchini",
    "capsicum": "bell pepper",
    # "extra virgin olive oil" loses "extra" as a size word; "bay leaves" loses
    # "leaves" as a form word. Both land on a token that needs repairing.
    "virgin olive oil": "olive oil",
    "bay": "bay leaf",
    # "salt & freshly ground black pepper" is one Food.com entry for the pair.
    "salt black pepper": "salt and pepper",
    "confectioner sugar": "powdered sugar",
}

# Stripped from the ends only, so "1 cup of sugar" -> "sugar" while the "of"
# inside "cream of tartar" stays.
EDGE_STOPWORDS = {"of", "a", "an", "the", "and", "or", "with", "to", "in", "for"}

# Words whose trailing "s" is part of the word.
PLURAL_EXCEPTIONS = {"molasses", "asparagus", "hummus", "couscous", "watercress", "swiss"}

# Plurals the suffix rules below get wrong ("chilies" -> "chily").
IRREGULAR_PLURALS = {"chilies": "chili", "chillies": "chili", "chiles": "chili", "chilis": "chili"}


def _singularize(word: str) -> str:
    if word in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[word]
    if word in PLURAL_EXCEPTIONS or len(word) <= 3 or not word.endswith("s"):
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("oes"):
        return word[:-2]
    if word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    if word.endswith(("ss", "us", "is")):
        return word
    return word[:-1]


def normalize_ingredient(raw: str) -> str:
    """Canonical form of one ingredient string ("Fresh Chopped Tomatoes" -> "tomato")."""
    if not isinstance(raw, str):
        return ""
    text = raw.lower()
    text = re.sub(r"\([^)]*\)", " ", text)       # drop parenthetical asides
    text = re.sub(r"[^a-z\s]", " ", text)        # drop digits and punctuation, split hyphens
    words = text.split()

    kept = [w for w in words if w not in PREP_WORDS]
    stripped = [w for w in kept if w not in UNITS]
    kept = stripped or kept or words             # never return nothing
    while kept and kept[0] in EDGE_STOPWORDS:
        kept.pop(0)
    while kept and kept[-1] in EDGE_STOPWORDS:
        kept.pop()
    kept = [_singularize(w) for w in kept]

    out = " ".join(kept)
    return VARIANT_MAP.get(out, out)
