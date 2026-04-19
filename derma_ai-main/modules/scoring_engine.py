"""
DERMAI — Scoring + Recommendation Engine
Uses ONLY data from model_loader (which reads dataset-derived ingredient_db.json).
No hardcoded ingredient data here.
"""

import logging
from modules.model_loader import get_ingredient_db, get_skin_profiles

logger = logging.getLogger(__name__)


# ── scoring ───────────────────────────────────────────────────────────────────

def score_product(skin_result: dict, ingredient_result: dict) -> dict:
    skin_type  = skin_result.get('skin_type', 'normal')
    conditions = skin_result.get('conditions', [skin_type])
    has_acne   = skin_result.get('has_acne', False)
    matched    = ingredient_result.get('matched_ingredients', {})

    score = 0
    max_p = 0
    positives, negatives, neutral, warnings = [], [], [], []

    for name, data in matched.items():
        good = data.get('good', [])
        bad  = data.get('bad',  [])
        cat  = data.get('category', '')

        is_good = (skin_type in good or 'all' in good or
                   any(c in good for c in conditions))
        is_bad  = (skin_type in bad  or
                   any(c in bad  for c in conditions))

        # Acne-specific adjustments from dataset classifications
        if has_acne:
            if cat in ('BHA', 'Anti-acne') and is_good:
                score += 1   # extra bonus for known acne fighters
            if data.get('comedogenic', False) or (
                is_bad and 'acne-prone' in conditions
            ):
                score -= 1
                warnings.append({
                    'ingredient': name,
                    'reason':     'May worsen acne based on dataset analysis',
                    'severity':   'high',
                })

        # Fragrance flag (category from dataset)
        if cat == 'Fragrance':
            warnings.append({
                'ingredient': name,
                'reason':     'Common irritant — flagged in Sephora reviews',
                'severity':   'medium',
            })

        if is_good and not is_bad:
            score += 2
            max_p += 2
            positives.append({
                'ingredient': name,
                'category':   cat,
                'benefits':   data.get('benefits', []),
                'impact':     '+2',
                'reason':     f'Dataset: good for {skin_type} skin',
                'appearances': data.get('appearances', 0),
            })
        elif is_bad:
            score -= 2
            max_p += 2
            negatives.append({
                'ingredient': name,
                'category':   cat,
                'benefits':   data.get('benefits', []),
                'impact':     '-2',
                'reason':     f'Dataset: not recommended for {skin_type} skin',
                'appearances': data.get('appearances', 0),
            })
        else:
            max_p += 1
            neutral.append({
                'ingredient': name,
                'category':   cat,
                'benefits':   data.get('benefits', []),
                'impact':     '0',
                'reason':     'Dataset: neutral for your skin type',
            })

    # Normalise to 0–10
    norm = round(((score + max_p) / (2 * max_p)) * 10, 1) if max_p > 0 else 5.0
    norm = max(0.0, min(10.0, norm))

    if norm >= 7.5:
        verdict, vcolor = 'Highly Recommended',     'green'
    elif norm >= 5.0:
        verdict, vcolor = 'Moderate Compatibility', 'yellow'
    elif norm >= 3.0:
        verdict, vcolor = 'Use With Caution',       'orange'
    else:
        verdict, vcolor = 'Not Recommended',        'red'

    return {
        'score':          norm,
        'raw_score':      score,
        'max_possible':   max_p,
        'verdict':        verdict,
        'verdict_color':  vcolor,
        'positives':      positives,
        'negatives':      negatives,
        'neutral':        neutral,
        'warnings':       warnings,
        'total_analyzed': len(matched),
    }


# ── recommendations from dataset-derived profiles ────────────────────────────

def generate_recommendations(skin_type: str, conditions: list, has_acne: bool) -> dict:
    profiles = get_skin_profiles()  # from ingredient_db.json
    profile  = profiles.get(skin_type, profiles.get('normal', {}))

    db = get_ingredient_db()

    # Enrich key_ingredients with full data from the DB
    seek_detail = []
    for ing in profile.get('key_ingredients', []):
        d = db.get(ing, {})
        seek_detail.append({
            'ingredient':  ing,
            'category':    d.get('category', ''),
            'benefits':    d.get('benefits', []),
            'appearances': d.get('appearances', 0),
        })

    avoid_detail = []
    for ing in profile.get('avoid', []):
        d = db.get(ing, {})
        avoid_detail.append({
            'ingredient': ing,
            'category':   d.get('category', ''),
            'reason':     f'Not suitable for {skin_type} skin (dataset-derived)',
        })

    return {
        'skin_type':               skin_type,
        'description':             profile.get('description', ''),
        'focus_areas':             profile.get('focus', []),
        'recommended_ingredients': seek_detail,
        'avoid_ingredients':       avoid_detail,
        'routine_tips': {
            'am': profile.get('am', []),
            'pm': profile.get('pm', []),
        },
    }


# ── combined ──────────────────────────────────────────────────────────────────

def full_analysis(skin_result: dict, ingredient_result: dict) -> dict:
    skin_type  = skin_result.get('skin_type', 'normal')
    conditions = skin_result.get('conditions', [skin_type])
    has_acne   = skin_result.get('has_acne', False)

    scoring         = score_product(skin_result, ingredient_result)
    recommendations = generate_recommendations(skin_type, conditions, has_acne)

    return {
        'success': True,
        'skin_profile': {
            'skin_type':     skin_type,
            'conditions':    conditions,
            'has_acne':      has_acne,
            'acne_severity': skin_result.get('acne_severity', 'none'),
            'confidence':    skin_result.get('confidence', {}),
            'scores':        skin_result.get('scores', {}),
        },
        'product_analysis': {
            'total_ingredients_found':   ingredient_result.get('total_extracted', 0),
            'ingredients_matched_in_db': ingredient_result.get('total_matched', 0),
            'unmatched':                 ingredient_result.get('unmatched_ingredients', []),
        },
        'scoring':         scoring,
        'recommendations': recommendations,
        'final_output': {
            'skin_type':               skin_type,
            'product_score':           scoring['score'],
            'verdict':                 scoring['verdict'],
            'recommended_ingredients': [p['ingredient'] for p in scoring['positives']],
            'avoid_ingredients':       [n['ingredient'] for n in scoring['negatives']],
            'warnings':                [w['ingredient'] for w in scoring['warnings']],
        },
    }
