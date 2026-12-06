"""Rule-based skincare recommendations (AM / PM routine + product types)."""
from __future__ import annotations

# Product *types* per step, keyed by concern. No brand names on purpose.
STEP_PRODUCTS = {
    "Cleanse": {
        "default": ("Gentle Gel Cleanser", "A mild cleanser to remove impurities without stripping natural moisture.", ["For All Skin Types", "Daily Use"]),
        "Acne": ("Salicylic Acid Cleanser", "0.5-2% salicylic acid cleanser that unclogs pores and reduces breakouts.", ["Acne-Prone", "Daily Use"]),
        "Hydration": ("Creamy Hydrating Cleanser", "Soap-free, cream-based cleanser that cleans without tightness.", ["Dry Skin", "Daily Use"]),
        "Pores": ("Foaming BHA Cleanser", "Oil-controlling cleanser that keeps pores clear.", ["Oily Skin", "Daily Use"]),
    },
    "Treat": {
        "default": ("Niacinamide Serum", "Balances oil, refines pores and evens tone.", ["Evening Tone", "AM / PM"]),
        "Acne": ("Adapalene 0.1% / Benzoyl Peroxide Spot Gel", "Targets active breakouts. Introduce slowly, a few nights a week.", ["Acne Treatment", "PM"]),
        "Pigmentation": ("Vitamin C + Azelaic Acid", "Brightens dark spots and evens skin tone over time.", ["Dark Spots", "AM / PM"]),
        "Fine Lines": ("Retinol Serum (0.25-0.5%)", "Encourages cell turnover to soften early fine lines. Night use only.", ["Anti-Aging", "PM"]),
        "Texture": ("AHA/PHA Gentle Exfoliant", "Smooths rough texture. Use 1-2 times a week.", ["Smoothing", "PM"]),
        "Pores": ("2% BHA Liquid Exfoliant", "Clears sebum from pores to reduce their appearance.", ["Pore Care", "PM"]),
    },
    "Moisturize": {
        "default": ("Lightweight Gel Moisturizer", "Oil-free hydration that absorbs quickly.", ["All Skin Types", "AM / PM"]),
        "Hydration": ("Hyaluronic Acid + Ceramide Cream", "Plumps and rebuilds the moisture barrier.", ["Dehydrated Skin", "AM / PM"]),
        "Fine Lines": ("Peptide Moisturizer", "Supports firmness and smooths fine lines.", ["Anti-Aging", "PM"]),
    },
    "Protect": {
        "default": ("Broad-Spectrum SPF 50 Sunscreen", "Daily UV protection - the single best step against pigmentation and fine lines.", ["SPF 50", "AM Only"]),
        "Acne": ("Oil-Free SPF 50 Gel Sunscreen", "Non-comedogenic sun protection for breakout-prone skin.", ["Non-Comedogenic", "AM Only"]),
    },
}

AM_ROUTINE = {
    "base": ["Cleanse: gentle cleanser (or just water if skin is dry)", "Moisturize: lightweight moisturizer", "Protect: SPF 50 broad-spectrum, reapply every 2-3 hours outdoors"],
    "Acne": "Treat: niacinamide serum before moisturizer to calm oil and redness",
    "Pigmentation": "Treat: vitamin C serum on clean skin for brightening",
    "Hydration": "Treat: hyaluronic acid serum on damp skin, then seal with moisturizer",
    "Pores": "Treat: niacinamide serum to refine the look of pores",
}

PM_ROUTINE = {
    "base": ["Cleanse: remove sunscreen/makeup, then cleanse again", "Moisturize: barrier-supporting moisturizer"],
    "Acne": "Treat: spot treatment or adapalene on 2-3 nights/week (start slow)",
    "Pigmentation": "Treat: azelaic acid or a gentle brightening serum",
    "Fine Lines": "Treat: retinol 2-3 nights/week, build up slowly",
    "Texture": "Treat: AHA/PHA exfoliant 1-2 nights/week (not on retinol nights)",
    "Pores": "Treat: BHA exfoliant 2 nights/week",
}

LIFESTYLE = {
    "Acne": "Avoid picking, change pillowcases weekly, and keep hair/phone away from the face.",
    "Pigmentation": "Strict daily sunscreen - UV worsens dark spots even on cloudy days.",
    "Hydration": "Drink enough water and avoid very hot showers; use a humidifier in dry weather.",
    "Pores": "Do not over-scrub; over-cleansing makes pores look bigger.",
    "Texture": "Be gentle: exfoliate only 1-2 times per week.",
    "Fine Lines": "Sleep well, avoid smoking, and protect your skin from UV every day.",
}


def _pick(step: str, concerns: list[str]):
    table = STEP_PRODUCTS[step]
    for c in concerns:
        if c in table:
            return c, table[c]
    return None, table["default"]


def build_recommendations(scores: dict, skin_type: str = "Unknown") -> dict:
    """Return {'concerns': [...], 'steps': {...}, 'am': [...], 'pm': [...], 'tips': [...]}"""
    # worst categories first, only the ones that actually need attention (score < 85)
    concerns = [c for c, s in sorted(scores.items(), key=lambda kv: kv[1]) if s < 85]

    steps = {}
    for step in ("Cleanse", "Treat", "Moisturize", "Protect"):
        focus, (name, desc, tags) = _pick(step, concerns)
        steps[step] = {"name": name, "description": desc, "tags": tags, "for": focus}

    am = list(AM_ROUTINE["base"])
    for c in concerns[:2]:
        if c in AM_ROUTINE:
            am.insert(1, AM_ROUTINE[c])
    pm = list(PM_ROUTINE["base"])
    for c in concerns[:3]:
        if c in PM_ROUTINE:
            pm.insert(1, PM_ROUTINE[c])

    tips = [LIFESTYLE[c] for c in concerns[:3] if c in LIFESTYLE]
    if not concerns:
        tips = ["Your skin looks healthy. Keep your current routine and use sunscreen daily."]
    if skin_type in ("Oily", "Combination"):
        tips.append("Choose gel / oil-free textures for oily areas.")
    elif skin_type == "Dry":
        tips.append("Choose cream textures and avoid foaming, high-pH cleansers.")

    return {"concerns": concerns, "steps": steps, "am": am, "pm": pm, "tips": tips}
