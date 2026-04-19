#!/usr/bin/env python
# coding: utf-8

# # DERMAI — Notebook 01: Skin Analysis Model Training
# 
# **Trains two models from scratch:**
# 1. **Acne Classifier** — from `nayanchaure/acne-dataset`
# 2. **Skin Type Classifier** — feature-derived from `jessicali9530/celeba-dataset`
# 
# **Output files** (copy to `dermai/models/`):
# - `acne_model.pkl`
# - `skin_type_model.pkl`
# - `label_encoders.json`
# - `model_metadata.json`

# In[ ]:


# ── Step 0: Install dependencies ─────────────────────────────────
# !pip install -q kaggle scikit-learn scikit-image opencv-python-headless \
#                joblib mediapipe pandas numpy matplotlib seaborn tqdm Pillow


# In[ ]:


# ── Step 1: Kaggle API setup ──────────────────────────────────────
# Upload your kaggle.json (from https://www.kaggle.com/settings → API → Create New Token)
# # from google.colab import files
# # uploaded = files.upload()  # select kaggle.json

import os, shutil
os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True)
# # shutil.copy('kaggle.json', os.path.expanduser('~/.kaggle/kaggle.json'))
os.chmod(os.path.expanduser('~/.kaggle/kaggle.json'), 0o600)
print('Kaggle API configured ✓')


# In[ ]:


# ── Step 2: Download Datasets ─────────────────────────────────────
import os

# Acne Dataset
# !kaggle datasets download -d nayanchaure/acne-dataset -p e:/dermai2/acne_raw --unzip
print('Acne dataset files:', os.listdir('e:/dermai2/acne_raw'))

# CelebA (we only need a sample for skin feature distribution)
# Full CelebA is ~1.3GB — we use 10k images for speed
# !kaggle datasets download -d jessicali9530/celeba-dataset -p e:/dermai2/celeba_raw --unzip
print('CelebA downloaded')


# In[ ]:


# ── Step 3: Explore Dataset Structures ───────────────────────────
from pathlib import Path

acne_root = Path('e:/dermai2/acne_raw')
celeba_root = Path('e:/dermai2/celeba_raw')

print('=== ACNE DATASET ===')
for p in sorted(acne_root.rglob('*'))[:30]:
    print(' ', p.relative_to(acne_root))

print('\n=== CELEBA DATASET ===')
for p in sorted(celeba_root.rglob('*'))[:20]:
    print(' ', p.relative_to(celeba_root))

# Find all subdirectories (class folders) in acne dataset
acne_classes = [d for d in acne_root.rglob('*') if d.is_dir()]
print(f'\nAcne class folders: {[d.name for d in acne_classes]}')


# In[ ]:


# ── Step 4: Feature Extraction Functions ─────────────────────────
# These mirror the functions in modules/skin_analyzer.py
# So the trained model uses the EXACT same features at inference time.

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
import warnings
warnings.filterwarnings('ignore')

def extract_features(img_path, img_size=224):
    """
    Extract 28-dimensional feature vector from a face image.
    These MUST match exactly what skin_analyzer.py computes at runtime.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return None

    # Preprocessing (same as pipeline)
    img  = cv2.resize(img, (img_size, img_size))
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(blur)
    hsv  = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # ── Feature 1: Oil score (high-brightness pixel ratio) ───────
    oil = np.sum(gray > 200) / gray.size

    # ── Feature 2: LBP Texture ───────────────────────────────────
    lbp     = local_binary_pattern(gray, 24, 3, method='uniform')
    texture = np.var(lbp) / 5000

    # ── Feature 3: Redness (R-G channel delta) ───────────────────
    redness = (np.mean(r) - np.mean(g)) / 255.0

    # ── Feature 4: Acne proxy (Canny edge density) ───────────────
    # Code from architecture: edges = cv2.Canny(gray, 50, 150)
    #                         acne_score = np.sum(edges)/gray.size
    edges     = cv2.Canny(gray, 50, 150)
    acne_edge = np.sum(edges > 0) / gray.size

    # ── Feature 5: Moisture proxy (HSV saturation) ───────────────
    saturation = np.mean(hsv[:, :, 1]) / 255.0
    brightness = np.mean(hsv[:, :, 2]) / 255.0

    # ── Feature 6–11: RGB channel statistics ─────────────────────
    r_mean, g_mean, b_mean = np.mean(r)/255, np.mean(g)/255, np.mean(b)/255
    r_std,  g_std,  b_std  = np.std(r)/255,  np.std(g)/255,  np.std(b)/255

    # ── Feature 12–27: Grayscale histogram (16 bins) ─────────────
    hist = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-8)

    feats = np.array([
        oil, texture, redness, acne_edge,
        saturation, brightness,
        r_mean, g_mean, b_mean,
        r_std,  g_std,  b_std,
    ] + hist.tolist(), dtype=np.float32)

    return np.clip(feats, 0, 1)

# Quick sanity check
sample = next(acne_root.rglob('*.jpg'), next(acne_root.rglob('*.png'), None))
if sample:
    f = extract_features(sample)
    print(f'Feature vector shape: {f.shape} — OK ✓')
    print(f'Feature names: oil, texture, redness, acne_edge, sat, brightness,',
          'r/g/b mean, r/g/b std, hist[0..15]')
else:
    print('No sample image found — check dataset path')


# In[ ]:


# ── Step 5: Build Acne Dataset ────────────────────────────────────
# The acne dataset has class folders (acne / non-acne or severity levels)
# We auto-detect folder structure.

from tqdm import tqdm
import json

import concurrent.futures

X_acne, y_acne = [], []
acne_label_map  = {}   # int → folder name

# Find class directories (any dir that contains images)
all_imgs = list(acne_root.rglob('*.jpg')) + list(acne_root.rglob('*.png')) + list(acne_root.rglob('*.jpeg'))
acne_classes_dict = {}

import re
for p in all_imgs:
    m = re.match(r'([a-zA-Z-]+)', p.name)
    cls = m.group(1).lower().replace('-', '_') if m else 'unknown'
    cls = cls.rstrip('_')
    if len(cls) < 3: cls = 'unknown'
    acne_classes_dict.setdefault(cls, []).append(p)

valid_classes = {k: v for k, v in acne_classes_dict.items() if len(v) >= 50}

print(f'Found {len(valid_classes)} valid class(es):')

def process_acne_image(img_path, i):
    f = extract_features(img_path)
    if f is not None:
        return f, i
    return None

for i, (cls_name, imgs) in enumerate(valid_classes.items()):
    print(f'  [{i}] {cls_name} — {len(imgs)} images')
    acne_label_map[i] = cls_name

    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = {executor.submit(process_acne_image, p, i): p for p in imgs[:800]}
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=cls_name, leave=False):
            res = future.result()
            if res is not None:
                X_acne.append(res[0])
                y_acne.append(res[1])

X_acne = np.array(X_acne)
y_acne = np.array(y_acne)
print(f'\nAcne dataset: {X_acne.shape[0]} samples × {X_acne.shape[1]} features')
print(f'Label map: {acne_label_map}')
print(f'Class distribution: {dict(zip(*np.unique(y_acne, return_counts=True)))}')


# In[ ]:


# ── Step 6: Build Skin-Type Dataset from CelebA ───────────────────
# CelebA doesn't have skin-type labels, so we derive them from
# the FEATURE VALUES themselves using unsupervised clustering
# + rule-based labelling (same logic as the runtime classifier).
#
# Rule (mirrors modules/skin_analyzer.py → _classify()):
#   oil > 0.55                        → oily
#   moisture < 0.35 AND texture > 0.4 → dry
#   t_zone_oil - cheek_oil > 0.15     → combination
#   redness > 0.3                     → sensitive
#   else                              → normal

celeba_img_dir = next(
    (p for p in [celeba_root/'img_align_celeba', celeba_root/'img_celeba', celeba_root]
     if any(p.rglob('*.jpg'))), None
)
print(f'CelebA images at: {celeba_img_dir}')

celeba_imgs  = (list(celeba_img_dir.rglob('*.jpg')) +
                list(celeba_img_dir.rglob('*.png')))[:8000]
print(f'Using {len(celeba_imgs)} CelebA images for skin-type model')

SKIN_TYPES    = ['oily', 'dry', 'combination', 'sensitive', 'normal']
skin_label_map = {i: t for i, t in enumerate(SKIN_TYPES)}

def rule_based_skin_type(feats):
    """Derives skin-type label from features using the same rule-set as runtime."""
    oil        = feats[0]
    texture    = feats[1]
    redness    = feats[2]
    moisture   = feats[4]  # saturation proxy

    if oil > 0.55:
        return 0  # oily
    if moisture < 0.35 and texture > 0.4:
        return 1  # dry
    if redness > 0.30:
        return 3  # sensitive
    if 0.30 < oil < 0.55:
        return 2  # combination
    return 4  # normal

X_skin, y_skin = [], []

def process_skin_image(img_path):
    f = extract_features(img_path)
    if f is not None:
        return f, rule_based_skin_type(f)
    return None

with concurrent.futures.ThreadPoolExecutor() as executor:
    futures = {executor.submit(process_skin_image, p): p for p in celeba_imgs}
    for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc='CelebA features'):
        res = future.result()
        if res is not None:
            X_skin.append(res[0])
            y_skin.append(res[1])

X_skin = np.array(X_skin)
y_skin = np.array(y_skin)
print(f'\nSkin-type dataset: {X_skin.shape[0]} samples')
for i, name in skin_label_map.items():
    count = np.sum(y_skin == i)
    print(f'  {name}: {count} ({100*count/len(y_skin):.1f}%)')


# In[ ]:


# ── Step 7: Train Models ──────────────────────────────────────────
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

from sklearn.preprocessing import LabelEncoder

def train_best(X, y, label_map, name):
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    active_label_map = {int(i): label_map[c] for i, c in enumerate(le.classes_)}
    
    Xtr, Xte, ytr, yte = train_test_split(X, y_enc, test_size=0.2,
                                           random_state=42, stratify=y_enc)

    rf = Pipeline([
        ('sc',  StandardScaler()),
        ('clf', RandomForestClassifier(
            n_estimators=300, max_depth=18,
            class_weight='balanced', random_state=42, n_jobs=-1
        ))
    ])
    gb = Pipeline([
        ('sc',  StandardScaler()),
        ('clf', XGBClassifier(
            n_estimators=300, learning_rate=0.08,
            max_depth=6, random_state=42,
            tree_method='hist', device='cuda',
            eval_metric='mlogloss', use_label_encoder=False
        ))
    ])

    print(f'\nTraining {name}...')
    rf.fit(Xtr, ytr)
    rf_acc = rf.score(Xte, yte)

    gb.fit(Xtr, ytr)
    gb_acc = gb.score(Xte, yte)

    print(f'  RandomForest:      {rf_acc:.4f}')
    print(f'  XGBoost (GPU):     {gb_acc:.4f}')

    best      = rf if rf_acc >= gb_acc else gb
    best_name = 'RandomForest' if rf_acc >= gb_acc else 'XGBoost (GPU)'
    best_acc  = max(rf_acc, gb_acc)

    print(f'  Best → {best_name} ({best_acc:.4f})')
    print(classification_report(yte, best.predict(Xte),
                                 target_names=[active_label_map[k] for k in sorted(active_label_map)]))
    return best, best_name, best_acc, active_label_map

# Train acne model
acne_model, acne_algo, acne_acc, acne_label_map = train_best(
    X_acne, y_acne, acne_label_map, 'Acne Classifier'
)

# Train skin-type model
skin_model, skin_algo, skin_acc, skin_label_map = train_best(
    X_skin, y_skin, skin_label_map, 'Skin Type Classifier'
)


# In[ ]:


# ── Step 8: Feature Importance Plots ─────────────────────────────
import matplotlib.pyplot as plt

FEAT_NAMES = [
    'oil', 'texture', 'redness', 'acne_edge',
    'saturation', 'brightness',
    'r_mean', 'g_mean', 'b_mean',
    'r_std',  'g_std',  'b_std',
] + [f'hist_{i}' for i in range(16)]

for model, title in [(acne_model, 'Acne'), (skin_model, 'Skin Type')]:
    if hasattr(model['clf'], 'feature_importances_'):
        imp = model['clf'].feature_importances_
        top = np.argsort(imp)[-12:]
        plt.figure(figsize=(10, 4))
        plt.barh([FEAT_NAMES[i] for i in top], imp[top], color='#b8963e')
        plt.title(f'{title} — Top Feature Importances')
        plt.tight_layout()
        plt.savefig(f'e:/dermai2/{title.lower()}_importances.png', dpi=130)
        # # plt.show()


# In[ ]:


# ── Step 9: Save Everything ───────────────────────────────────────
import json, joblib
from datetime import datetime

os.makedirs('e:/dermai2/dermai_models', exist_ok=True)

joblib.dump(acne_model, 'e:/dermai2/dermai_models/acne_model.pkl')
joblib.dump(skin_model, 'e:/dermai2/dermai_models/skin_type_model.pkl')

label_encoders = {
    'acne':      acne_label_map,
    'skin_type': skin_label_map
}
with open('e:/dermai2/dermai_models/label_encoders.json', 'w') as f:
    json.dump(label_encoders, f, indent=2)

metadata = {
    'trained_at':      datetime.now().isoformat(),
    'n_features':      int(X_acne.shape[1]),
    'feature_names':   FEAT_NAMES,
    'acne_model': {
        'algorithm': acne_algo,
        'accuracy':  round(float(acne_acc), 4),
        'n_classes': len(acne_label_map),
        'classes':   acne_label_map,
        'n_train':   int(len(X_acne) * 0.8)
    },
    'skin_type_model': {
        'algorithm': skin_algo,
        'accuracy':  round(float(skin_acc), 4),
        'n_classes': len(skin_label_map),
        'classes':   skin_label_map,
        'n_train':   int(len(X_skin) * 0.8)
    }
}
with open('e:/dermai2/dermai_models/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print('Saved:')
for fn in os.listdir('e:/dermai2/dermai_models'):
    sz = os.path.getsize(f'e:/dermai2/dermai_models/{fn}')
    print(f'  {fn}  ({sz//1024} KB)')


# In[ ]:


# ── Step 10: Package and Download ────────────────────────────────
import subprocess
# # files.download('e:/dermai2/skin_models.zip')
print('\n✓ Download started.')
print('Extract and place all files into  dermai/models/')
print('Then run:  python app.py')

