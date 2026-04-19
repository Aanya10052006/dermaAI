"""
DERMAI — Model Loader
Loads trained .pkl models and dataset-derived ingredient_db.json at startup.
All data originates from the two Colab notebooks — nothing is hardcoded here.
"""

import os
import json
import joblib
import logging

logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

# Module-level singletons (loaded once on first import)
_acne_model      = None
_skin_type_model = None
_label_encoders  = None
_ingredient_db   = None
_skin_profiles   = None
_metadata        = None
_loaded          = False


def _load_all():
    global _acne_model, _skin_type_model, _label_encoders
    global _ingredient_db, _skin_profiles, _metadata, _loaded

    if _loaded:
        return

    # ── Skin / Acne models ────────────────────────────────────────
    acne_path  = os.path.join(MODELS_DIR, 'acne_model.pkl')
    skin_path  = os.path.join(MODELS_DIR, 'skin_type_model.pkl')
    enc_path   = os.path.join(MODELS_DIR, 'label_encoders.json')
    meta_path  = os.path.join(MODELS_DIR, 'model_metadata.json')
    ing_path   = os.path.join(MODELS_DIR, 'ingredient_db.json')

    if os.path.exists(acne_path):
        _acne_model = joblib.load(acne_path)
        logger.info('Acne model loaded ✓')
    else:
        logger.warning('acne_model.pkl not found — run Colab notebook 01')

    if os.path.exists(skin_path):
        _skin_type_model = joblib.load(skin_path)
        logger.info('Skin-type model loaded ✓')
    else:
        logger.warning('skin_type_model.pkl not found — run Colab notebook 01')

    if os.path.exists(enc_path):
        with open(enc_path) as f:
            _label_encoders = json.load(f)
    else:
        _label_encoders = {
            'acne':      {'0': 'no_acne', '1': 'acne'},
            'skin_type': {'0': 'combination', '1': 'dry', '2': 'normal', '3': 'oily', '4': 'sensitive'}
        }

    if os.path.exists(meta_path):
        with open(meta_path) as f:
            _metadata = json.load(f)

    # ── Ingredient database (from Colab notebook 02) ──────────────
    if os.path.exists(ing_path):
        with open(ing_path) as f:
            data = json.load(f)
        _ingredient_db = data.get('ingredient_database', {})
        _skin_profiles = data.get('skin_type_profiles', {})
        logger.info(f'Ingredient DB loaded: {len(_ingredient_db)} ingredients ✓')
    else:
        logger.warning('ingredient_db.json not found — run Colab notebook 02')
        _ingredient_db = {}
        _skin_profiles = {}

    _loaded = True


def get_acne_model():
    _load_all()
    return _acne_model


def get_skin_type_model():
    _load_all()
    return _skin_type_model


def get_label_encoders():
    _load_all()
    return _label_encoders or {}


def get_ingredient_db() -> dict:
    _load_all()
    return _ingredient_db or {}


def get_skin_profiles() -> dict:
    _load_all()
    return _skin_profiles or {}


def get_metadata() -> dict:
    _load_all()
    return _metadata or {}


def models_ready() -> dict:
    """Return dict of which models are available."""
    _load_all()
    return {
        'acne_model':       _acne_model      is not None,
        'skin_type_model':  _skin_type_model is not None,
        'ingredient_db':    bool(_ingredient_db),
        'skin_profiles':    bool(_skin_profiles),
        'n_ingredients':    len(_ingredient_db) if _ingredient_db else 0,
    }
