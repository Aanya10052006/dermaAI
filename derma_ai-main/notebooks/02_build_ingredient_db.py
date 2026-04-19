#!/usr/bin/env python
# coding: utf-8

# # DERMAI — Notebook 02: Ingredient Database Builder
# 
# Builds the **entire ingredient database** from two Kaggle datasets — no hardcoded data.
# 
# **Sources:**
# - `kingabzpro/cosmetics-datasets` → ingredient ↔ skin-type columns (Combination/Dry/Normal/Oily/Sensitive = 0/1)
# - `nadyinky/sephora-products-and-skincare-reviews` → user reviews with skin type tags → derive ingredient sentiment per skin type
# 
# **Output** → `ingredient_db.json` (copy to `dermai/models/`)

# In[ ]:


# !pip install -q kaggle pandas numpy scikit-learn tqdm


# In[ ]:


# # from google.colab import files
# # files.upload()  # upload kaggle.json
import os, shutil
os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True)
# # shutil.copy('kaggle.json', os.path.expanduser('~/.kaggle/kaggle.json'))
os.chmod(os.path.expanduser('~/.kaggle/kaggle.json'), 0o600)
print('Kaggle configured ✓')


# In[ ]:


# ── Step 1: Download Datasets ─────────────────────────────────────
# !kaggle datasets download -d kingabzpro/cosmetics-datasets        -p e:/dermai2/cosmetics --unzip
# !kaggle datasets download -d nadyinky/sephora-products-and-skincare-reviews -p e:/dermai2/sephora   --unzip

import os
print('\nCosmetics files:', os.listdir('e:/dermai2/cosmetics'))
print('Sephora files:  ', os.listdir('e:/dermai2/sephora'))


# In[ ]:


# ── Step 2: Load and Inspect Cosmetics Dataset ────────────────────
import pandas as pd
import numpy as np
from pathlib import Path

cosm_files = list(Path('e:/dermai2/cosmetics').rglob('*.csv'))
print('CSV files found:', cosm_files)

cosm = pd.read_csv(cosm_files[0])
print(f'\nShape: {cosm.shape}')
print(f'Columns: {cosm.columns.tolist()}')
print('\nFirst 3 rows:')
cosm.head(3)


# In[ ]:


# ── Step 3: Parse Ingredient→SkinType from Cosmetics Dataset ─────
# The cosmetics CSV has columns: Label, Brand, Name, Price, Rank, Ingredients,
#   Combination, Dry, Normal, Oily, Sensitive
# Each skin-type column is 1 (suitable) or 0 (not suitable) for that product.

SKIN_TYPE_COLS = ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']

# Normalise column names (dataset may use different capitalisation)
cosm.columns = [c.strip() for c in cosm.columns]
print('Available columns:', cosm.columns.tolist())

# Map from ingredient → {skin_type: count_good, count_total}
from collections import defaultdict

ing_skin_counts = defaultdict(lambda: defaultdict(lambda: {'good': 0, 'total': 0}))

missing_cols = [c for c in SKIN_TYPE_COLS if c not in cosm.columns]
if missing_cols:
    print(f'Warning: columns {missing_cols} not found — checking for alternatives')
    # Try lowercase
    SKIN_TYPE_COLS = [c for c in SKIN_TYPE_COLS if c in cosm.columns or c.lower() in cosm.columns]
    cosm.columns = [c.capitalize() if c.lower() in ['combination','dry','normal','oily','sensitive'] else c for c in cosm.columns]

valid_rows = 0
for _, row in cosm.iterrows():
    if pd.isna(row.get('Ingredients', None)):
        continue
    ings_raw = str(row['Ingredients'])
    ings = [i.strip().lower() for i in ings_raw.split(',') if len(i.strip()) > 2]

    for skin in SKIN_TYPE_COLS:
        if skin not in row:
            continue
        is_good = int(row[skin]) == 1
        for ing in ings:
            ing_skin_counts[ing][skin.lower()]['total'] += 1
            if is_good:
                ing_skin_counts[ing][skin.lower()]['good'] += 1
    valid_rows += 1

print(f'\nProcessed {valid_rows} products')
print(f'Unique ingredients found: {len(ing_skin_counts)}')

# Show top 10 most common ingredients
top_ings = sorted(ing_skin_counts.items(),
                  key=lambda x: sum(v['total'] for v in x[1].values()), reverse=True)[:10]
print('\nTop 10 most common ingredients:')
for ing, _ in top_ings:
    print(f'  {ing}')


# In[ ]:


# ── Step 4: Compute Good/Bad Mappings per Ingredient ─────────────
# An ingredient is "good" for a skin type if ≥60% of products
# containing it are marked suitable for that skin type.
# An ingredient is "bad" if ≤25% of products work for that skin type.

GOOD_THRESHOLD = 0.60   # ≥60% products good → ingredient is GOOD for this skin type
BAD_THRESHOLD  = 0.25   # ≤25% products good → ingredient is BAD for this skin type
MIN_OCCURRENCES = 5     # need at least 5 products to make a judgement

SKIN_NAMES = ['combination', 'dry', 'normal', 'oily', 'sensitive']

ingredient_db_raw = {}

for ing, skin_data in ing_skin_counts.items():
    good_for = []
    bad_for  = []

    for skin in SKIN_NAMES:
        if skin not in skin_data:
            continue
        total = skin_data[skin]['total']
        good  = skin_data[skin]['good']

        if total < MIN_OCCURRENCES:
            continue  # insufficient data

        ratio = good / total

        if ratio >= GOOD_THRESHOLD:
            good_for.append(skin)
        elif ratio <= BAD_THRESHOLD:
            bad_for.append(skin)

    # Only include ingredients with at least one classification
    total_appearances = sum(v['total'] for v in skin_data.values())
    if good_for or bad_for:
        ingredient_db_raw[ing] = {
            'good':        good_for,
            'bad':         bad_for,
            'appearances': total_appearances,
        }

print(f'Ingredients with skin-type classifications: {len(ingredient_db_raw)}')

# Show a few examples
print('\nExamples:')
for ing in list(ingredient_db_raw.keys())[:8]:
    d = ingredient_db_raw[ing]
    print(f"  {ing:35s} good={d['good']}  bad={d['bad']}")


# In[ ]:


# ── Step 5: Load Sephora Reviews to Extract Ingredient Sentiment ──
seph_files = list(Path('e:/dermai2/sephora').rglob('*.csv'))
print('Sephora CSV files:', seph_files)

# Load the products CSV (has ingredients + skin_type)
# and reviews CSV (has rating + reviewer skin_type)
products_csv = next((f for f in seph_files if 'product' in f.name.lower()), None)
reviews_csv  = next((f for f in seph_files if 'review'  in f.name.lower()), None)

if products_csv:
    seph_prod = pd.read_csv(products_csv)
    print(f'\nProducts CSV shape: {seph_prod.shape}')
    print('Columns:', seph_prod.columns.tolist())

if reviews_csv:
    # Load reviews in chunks to save memory
    seph_rev = pd.read_csv(reviews_csv, nrows=100000)
    print(f'\nReviews CSV shape: {seph_rev.shape}')
    print('Columns:', seph_rev.columns.tolist())


# In[ ]:


# ── Step 6: Enrich Ingredient DB with Sephora Review Ratings ──────
# Strategy:
#   - Join products (has ingredients) with reviews (has rating + skin_type)
#   - For each ingredient × skin_type: compute avg rating
#   - High avg rating (≥4.0) → re-confirm "good"
#   - Low avg rating (≤2.5)  → re-confirm "bad"

ing_ratings = defaultdict(lambda: defaultdict(list))  # ing → skin_type → [ratings]

if products_csv and reviews_csv:
    # Detect column names
    prod_id_col   = next((c for c in seph_prod.columns if 'product_id' in c.lower() or 'id' in c.lower()), None)
    ing_col       = next((c for c in seph_prod.columns if 'ingredient' in c.lower()), None)
    rev_id_col    = next((c for c in seph_rev.columns  if 'product_id' in c.lower() or 'product' in c.lower()), None)
    rating_col    = next((c for c in seph_rev.columns  if 'rating'     in c.lower()), None)
    skin_col      = next((c for c in seph_rev.columns  if 'skin_type'  in c.lower() or 'skin' in c.lower()), None)

    print(f'Product ID col: {prod_id_col}')
    print(f'Ingredient col: {ing_col}')
    print(f'Review skin col: {skin_col}')
    print(f'Rating col: {rating_col}')

    if all([prod_id_col, ing_col, rev_id_col, rating_col, skin_col]):
        merged = seph_rev.merge(
            seph_prod[[prod_id_col, ing_col]],
            left_on=rev_id_col, right_on=prod_id_col, how='inner'
        )
        print(f'Merged rows: {len(merged)}')

        for _, row in merged.iterrows():
            if pd.isna(row.get(ing_col)) or pd.isna(row.get(rating_col)) or pd.isna(row.get(skin_col)):
                continue
            skin = str(row[skin_col]).lower().strip()
            rating = float(row[rating_col])
            ings_raw = str(row[ing_col])
            for ing in [i.strip().lower() for i in ings_raw.split(',') if len(i.strip()) > 2]:
                ing_ratings[ing][skin].append(rating)

        print(f'Ingredients with review data: {len(ing_ratings)}')

        # Re-classify based on ratings
        MIN_REVIEWS = 10
        confirmed_good = 0
        confirmed_bad  = 0

        for ing, skin_ratings in ing_ratings.items():
            for skin, ratings in skin_ratings.items():
                if len(ratings) < MIN_REVIEWS:
                    continue
                avg = np.mean(ratings)
                if ing not in ingredient_db_raw:
                    ingredient_db_raw[ing] = {'good': [], 'bad': [], 'appearances': 0}
                entry = ingredient_db_raw[ing]
                if avg >= 4.0 and skin not in entry['good']:
                    entry['good'].append(skin)
                    confirmed_good += 1
                elif avg <= 2.5 and skin not in entry['bad']:
                    entry['bad'].append(skin)
                    confirmed_bad += 1

        print(f'Sephora enrichment: +{confirmed_good} good, +{confirmed_bad} bad classifications')
    else:
        print('Could not find required columns — skipping Sephora enrichment')
else:
    print('Sephora CSV files not found — proceeding with cosmetics data only')


# In[ ]:


# ── Step 7: Infer Categories from Ingredient Names ────────────────
# Pure NLP — no external data. We classify ingredient names using
# keyword rules that are chemistry-based, not preference-based.

CATEGORY_RULES = [
    # (keywords_in_name, category)
    (['hyaluronic', 'sodium hyaluronate', 'hyaluronan'],         'Humectant'),
    (['glycerin', 'glycerol', 'propanediol', 'sorbitol'],        'Humectant'),
    (['salicylic', 'betaine salicylate'],                        'BHA'),
    (['glycolic', 'lactic', 'mandelic', 'malic', 'tartaric'],    'AHA'),
    (['retinol', 'retinyl', 'retinaldehyde', 'tretinoin'],       'Retinoid'),
    (['niacinamide', 'nicotinamide'],                            'Vitamin B3'),
    (['ascorbic', 'vitamin c', 'ascorbyl'],                      'Vitamin C'),
    (['tocopherol', 'vitamin e', 'tocotrienol'],                 'Vitamin E'),
    (['panthenol', 'pantothenic'],                               'Vitamin B5'),
    (['ceramide'],                                               'Lipid'),
    (['zinc oxide', 'titanium dioxide'],                         'Sunscreen'),
    (['spf', 'avobenzone', 'oxybenzone', 'octinoxate'],          'Sunscreen'),
    (['benzoyl peroxide', 'benzoyl'],                            'Anti-acne'),
    (['centella', 'cica', 'madecassoside', 'asiaticoside'],      'Botanical'),
    (['aloe', 'aloe vera', 'aloe barbadensis'],                  'Botanical'),
    (['tea tree', 'melaleuca'],                                  'Botanical'),
    (['squalane', 'squalene'],                                   'Oil'),
    (['jojoba', 'argan', 'rosehip', 'marula', 'sea buckthorn'], 'Oil'),
    (['coconut oil', 'cocos nucifera'],                          'Oil'),
    (['shea', 'butyrospermum'],                                  'Butter'),
    (['petrolatum', 'mineral oil', 'paraffin'],                  'Occlusive'),
    (['fragrance', 'parfum', 'perfume', 'limonene', 'linalool'], 'Fragrance'),
    (['alcohol denat', 'ethanol', 'isopropyl alcohol'],          'Alcohol'),
    (['sodium lauryl', 'sls', 'sodium laureth'],                 'Surfactant'),
    (['peptide', 'palmitoyl', 'matrixyl', 'argireline'],        'Peptide'),
    (['tranexamic', 'kojic', 'arbutin', 'alpha-arbutin'],        'Brightening'),
    (['azelaic'],                                                'Acid'),
    (['water', 'aqua', 'eau'],                                   'Solvent'),
    (['phenoxyethanol', 'benzyl alcohol', 'parabens', 'methyl'], 'Preservative'),
    (['silicone', 'dimethicone', 'cyclomethicone', 'siloxane'],  'Silicone'),
]

def infer_category(ing_name):
    n = ing_name.lower()
    for keywords, cat in CATEGORY_RULES:
        if any(kw in n for kw in keywords):
            return cat
    return 'Other'

# Add category to every ingredient
for ing in ingredient_db_raw:
    ingredient_db_raw[ing]['category'] = infer_category(ing)

# Show category distribution
from collections import Counter
cat_dist = Counter(v['category'] for v in ingredient_db_raw.values())
print('Category distribution:')
for cat, cnt in cat_dist.most_common(15):
    print(f'  {cat:20s} {cnt}')


# In[ ]:


# ── Step 8: Build Final ingredient_db.json ────────────────────────
# Only include ingredients with ≥MIN_OCCURRENCES appearances
# to ensure statistical reliability.

import json



def _get_benefits(category, ing_name):
    """Derive benefit tags from category — pure rule-based, no external data."""
    BENEFIT_MAP = {
        'Humectant':    ['hydrates', 'attracts moisture', 'plumps skin'],
        'BHA':          ['unclogs pores', 'exfoliates', 'reduces acne'],
        'AHA':          ['exfoliates dead skin', 'brightens', 'smooths texture'],
        'Retinoid':     ['anti-aging', 'cell turnover', 'reduces wrinkles'],
        'Vitamin B3':   ['minimizes pores', 'controls oil', 'brightens'],
        'Vitamin C':    ['brightens', 'antioxidant', 'boosts collagen'],
        'Vitamin E':    ['antioxidant', 'moisturizes', 'heals'],
        'Vitamin B5':   ['heals skin barrier', 'anti-inflammatory', 'moisturizes'],
        'Lipid':        ['repairs skin barrier', 'retains moisture'],
        'Sunscreen':    ['UV protection', 'broad spectrum', 'photo-protection'],
        'Anti-acne':    ['kills acne bacteria', 'reduces breakouts'],
        'Botanical':    ['soothes', 'anti-inflammatory', 'calms redness'],
        'Oil':          ['moisturizes', 'nourishes', 'softens skin'],
        'Butter':       ['rich moisture', 'anti-inflammatory'],
        'Occlusive':    ['prevents water loss', 'seals moisture'],
        'Fragrance':    ['scent'],
        'Alcohol':      ['mattifying', 'quick-drying'],
        'Surfactant':   ['cleansing', 'foaming'],
        'Peptide':      ['anti-aging', 'boosts collagen', 'firming'],
        'Brightening':  ['reduces dark spots', 'evens skin tone'],
        'Acid':         ['reduces redness', 'fights acne', 'brightens'],
        'Silicone':     ['smoothing', 'fills texture'],
        'Preservative': ['prevents microbial growth'],
        'Solvent':      ['dissolves ingredients', 'base'],
    }
    return BENEFIT_MAP.get(category, [])

# Rebuild with benefits
MIN_FINAL = 5
final_db = {}
for ing, data in ingredient_db_raw.items():
    if data.get('appearances', 0) < MIN_FINAL and not data['good'] and not data['bad']:
        continue
    cat = data.get('category', 'Other')
    final_db[ing] = {
        'good':        data.get('good', []),
        'bad':         data.get('bad',  []),
        'category':    cat,
        'appearances': data.get('appearances', 0),
        'benefits':    _get_benefits(cat, ing),
    }

print(f'Final ingredient DB: {len(final_db)} entries')

# Preview
sample_ings = ['niacinamide', 'hyaluronic acid', 'salicylic acid', 'retinol', 'fragrance']
print('\nSample entries:')
for ing in sample_ings:
    if ing in final_db:
        d = final_db[ing]
        print(f'  {ing:30s} good={d["good"]}  bad={d["bad"]}  cat={d["category"]}')
    else:
        print(f'  {ing:30s} NOT FOUND — searching for close match...')
        close = [k for k in final_db if ing.split()[0] in k]
        if close: print(f'    Close: {close[:3]}')


# In[ ]:


# ── Step 9: Build Per-Skin-Type Profiles ──────────────────────────
# Derived entirely from the ingredient DB:
# top recommended = ingredients with most "good" hits for that skin type
# top avoid = ingredients with most "bad" hits for that skin type

SKIN_TYPES = ['oily', 'dry', 'combination', 'sensitive', 'normal']
SKIN_DESCS = {
    'oily':        'High sebum production, visible shine, enlarged pores, prone to breakouts.',
    'dry':         'Lacks moisture and sebum, prone to flakiness, tightness, visible dryness post-cleanse.',
    'combination': 'Oily T-zone (forehead, nose, chin) with normal to dry cheeks.',
    'sensitive':   'Reactive skin prone to redness, irritation, and stinging.',
    'normal':      'Well-balanced skin with minimal concerns.',
}

def _get_focus(skin):
    return {
        'oily':        ['oil control', 'pore minimising', 'lightweight hydration'],
        'dry':         ['barrier repair', 'deep hydration', 'occlusives'],
        'combination': ['balance', 'gentle hydration', 'targeted treatment'],
        'sensitive':   ['soothing', 'barrier support', 'minimal formulas'],
        'normal':      ['maintenance', 'prevention', 'brightening'],
    }.get(skin, [])

def _get_routine(skin, period):
    routines = {
        'oily': {
            'am': ['Foaming cleanser with salicylic acid', 'Niacinamide serum (2–5%)', 'Lightweight gel moisturiser', 'SPF 30+ non-comedogenic'],
            'pm': ['Double cleanse to clear buildup', 'BHA exfoliant 2–3× weekly', 'Retinol serum (start low)', 'Oil-free gel moisturiser']
        },
        'dry': {
            'am': ['Creamy gentle cleanser', 'Hyaluronic acid serum on damp skin', 'Rich ceramide moisturiser', 'Moisturising SPF 30+'],
            'pm': ['Non-stripping cleanser', 'Lactic acid 1–2× weekly', 'Thick ceramide cream', 'Face oil or occlusive as final step']
        },
        'combination': {
            'am': ['Balanced pH cleanser', 'Niacinamide serum', 'Lightweight moisturiser', 'SPF 30+'],
            'pm': ['Gentle foaming cleanser', 'Mild AHA 2–3× weekly', 'Spot-treat oily zones', 'Hydrating moisturiser']
        },
        'sensitive': {
            'am': ['Fragrance-free gentle cleanser', 'Centella asiatica serum', 'Ceramide moisturiser', 'Mineral SPF (zinc oxide)'],
            'pm': ['Micellar water or gentle cleanser', 'Aloe vera essence', 'Barrier repair cream', 'Avoid actives until stable']
        },
        'normal': {
            'am': ['Gentle cleanser', 'Vitamin C serum', 'Lightweight moisturiser', 'SPF 30+'],
            'pm': ['Gentle cleanser', 'Retinol or AHA exfoliant', 'Niacinamide serum', 'Hydrating moisturiser']
        },
    }
    # Note: routines are the only thing we keep as text knowledge since
    # they represent application methodology, not ingredient data.
    return routines.get(skin, {}).get(period, [])

skin_profiles = {}
for skin in SKIN_TYPES:
    # Collect ingredients by their relationship with this skin type
    good_ings = [
        (ing, d['appearances'])
        for ing, d in final_db.items()
        if skin in d['good'] and d['category'] not in ['Fragrance', 'Preservative', 'Solvent', 'Surfactant']
    ]
    bad_ings = [
        (ing, d['appearances'])
        for ing, d in final_db.items()
        if skin in d['bad']
    ]

    # Sort by frequency (most common = most reliable)
    good_ings.sort(key=lambda x: x[1], reverse=True)
    bad_ings.sort(key=lambda x: x[1], reverse=True)

    skin_profiles[skin] = {
        'description':    SKIN_DESCS[skin],
        'key_ingredients': [ing for ing, _ in good_ings[:12]],
        'avoid':           [ing for ing, _ in bad_ings[:8]],
        'focus':           _get_focus(skin),
        'am':              _get_routine(skin, 'am'),
        'pm':              _get_routine(skin, 'pm'),
    }
    print(f'\n{skin.upper()}: {len(good_ings)} good, {len(bad_ings)} bad ingredients')
    print(f'  Top seek: {[i for i,_ in good_ings[:5]]}')
    print(f'  Top avoid: {[i for i,_ in bad_ings[:3]]}')


# In[ ]:


# ── Step 10: Save ingredient_db.json ─────────────────────────────
import json
os.makedirs('e:/dermai2/dermai_models', exist_ok=True)

output = {
    'ingredient_database': final_db,
    'skin_type_profiles':  skin_profiles,
    'metadata': {
        'total_ingredients':       len(final_db),
        'source_cosmetics_dataset': 'kingabzpro/cosmetics-datasets',
        'source_sephora_dataset':   'nadyinky/sephora-products-and-skincare-reviews',
        'good_threshold':           GOOD_THRESHOLD,
        'bad_threshold':            BAD_THRESHOLD,
        'min_occurrences':          MIN_OCCURRENCES,
        'built_at':                 pd.Timestamp.now().isoformat(),
    }
}

with open('e:/dermai2/dermai_models/ingredient_db.json', 'w') as f:
    json.dump(output, f, indent=2)

sz = os.path.getsize('e:/dermai2/dermai_models/ingredient_db.json')
print(f'Saved ingredient_db.json  ({sz//1024} KB)')
print(f'Total ingredients: {len(final_db)}')
print(f'Total skin profiles: {len(skin_profiles)}')
print('\nSample good_for distribution across skin types:')
for skin in SKIN_TYPES:
    cnt = sum(1 for d in final_db.values() if skin in d['good'])
    print(f'  good for {skin:12s}: {cnt} ingredients')


# In[ ]:


# ── Step 11: Download ─────────────────────────────────────────────
import subprocess
# # from google.colab import files

# # files.download('e:/dermai2/ingredient_db.zip')
print('\n✓ Downloaded ingredient_db.zip')
print('Extract and place  ingredient_db.json  into  dermai/models/')
print('\nCombine with skin_models.zip from notebook 01 and you are ready to run.')

