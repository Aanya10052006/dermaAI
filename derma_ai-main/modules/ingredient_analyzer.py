"""
DERMAI — Ingredient Analyzer
OCR pipeline + matching against the dataset-derived ingredient_db.json.
No hardcoded ingredient data — everything comes from model_loader.
"""

import re
import cv2
import numpy as np
import base64
import logging

logger = logging.getLogger(__name__)

try:
    import pytesseract
    _OCR = True
except ImportError:
    _OCR = False

from modules.model_loader import get_ingredient_db


# ── image decode ──────────────────────────────────────────────────────────────

def _decode(image_data) -> np.ndarray:
    if isinstance(image_data, str):
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        image_data = base64.b64decode(image_data)
    arr = np.frombuffer(image_data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


# ── OCR preprocessing ─────────────────────────────────────────────────────────

def _ocr_variants(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    big  = cv2.resize(gray, (int(w*2), int(h*2)))

    _, thresh = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive  = cv2.adaptiveThreshold(big, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    inverted  = cv2.bitwise_not(thresh)
    kernel    = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
    sharpened = cv2.filter2D(big, -1, kernel)

    return [thresh, adaptive, inverted, sharpened]


def _best_ocr(img) -> str:
    if not _OCR:
        return ''
    best = ''
    for variant in _ocr_variants(img):
        for cfg in ['--oem 3 --psm 6', '--oem 3 --psm 3', '--oem 3 --psm 11']:
            try:
                txt = pytesseract.image_to_string(variant, config=cfg)
                if len(txt) > len(best):
                    best = txt
            except Exception:
                pass
    return best


# ── text parsing ──────────────────────────────────────────────────────────────

def _parse_ingredients(raw: str) -> list:
    text = raw.lower()

    for pat in [
        r'ingredients?[:\s]+(.*?)(?=directions|usage|warning|how to|storage|$)',
        r'inci[:\s]+(.*?)(?=directions|$)',
        r'contains?[:\s]+(.*?)(?=directions|$)',
    ]:
        m = re.search(pat, text, re.DOTALL | re.IGNORECASE)
        if m:
            text = m.group(1)
            break

    text  = re.sub(r'[^\w\s,.()\-\/]', ' ', text)
    parts = re.split(r'[,\n]+', text)

    cleaned = []
    for p in parts:
        p = re.sub(r'\s+', ' ', p).strip()
        p = re.sub(r'^\d+[\.\)]\s*', '', p)
        p = re.sub(r'\d+\.?\d*\s*%', '', p).strip()
        if 2 < len(p) < 80:
            cleaned.append(p)
    return cleaned


# ── matching against dataset-derived DB ──────────────────────────────────────

def _match(extracted: list) -> tuple:
    db        = get_ingredient_db()          # loaded from ingredient_db.json
    db_keys   = list(db.keys())
    matched   = {}
    unmatched = []

    for raw in extracted:
        ing   = raw.lower().strip()
        found = False

        # 1. Exact
        if ing in db:
            matched[ing] = db[ing]
            found = True
            continue

        # 2. Substring
        if not found:
            for key in db_keys:
                if key in ing or ing in key:
                    matched[key] = db[key]
                    found = True
                    break

        # 3. Word overlap
        if not found:
            ing_words = set(ing.split())
            for key in db_keys:
                kw = set(key.split())
                overlap = ing_words & kw
                if overlap and len(overlap) >= min(2, len(kw)):
                    matched[key] = db[key]
                    found = True
                    break

        if not found and len(ing) > 4:
            unmatched.append(raw)

    return matched, unmatched


# ── public API ────────────────────────────────────────────────────────────────

def analyze_product_image(image_data) -> dict:
    try:
        img = _decode(image_data)
        if img is None:
            return {'success': False, 'error': 'Could not decode image'}

        raw_text = _best_ocr(img)
        if not raw_text:
            return {
                'success': False,
                'error':   'No text detected — upload a clearer label photo',
                'raw_text': '', 'extracted_ingredients': [],
                'matched_ingredients': {}, 'unmatched_ingredients': [],
            }

        extracted          = _parse_ingredients(raw_text)
        matched, unmatched = _match(extracted)

        return {
            'success':               True,
            'raw_text':              raw_text[:2000],
            'extracted_ingredients': extracted,
            'matched_ingredients':   matched,
            'unmatched_ingredients': unmatched,
            'total_extracted':       len(extracted),
            'total_matched':         len(matched),
            'message': f'Extracted {len(extracted)} ingredients, matched {len(matched)}.',
        }

    except Exception as exc:
        logger.exception('Product image analysis failed')
        return {'success': False, 'error': str(exc),
                'matched_ingredients': {}, 'unmatched_ingredients': []}


def analyze_text_ingredients(text: str) -> dict:
    if not text or not text.strip():
        return {'success': False, 'error': 'No text provided'}

    simple    = [i.strip().lower() for i in text.split(',') if len(i.strip()) > 2]
    extracted = simple if simple else _parse_ingredients(text)
    matched, unmatched = _match(extracted)

    return {
        'success':               True,
        'raw_text':              text,
        'extracted_ingredients': extracted,
        'matched_ingredients':   matched,
        'unmatched_ingredients': unmatched,
        'total_extracted':       len(extracted),
        'total_matched':         len(matched),
        'message': f'Matched {len(matched)} of {len(extracted)} ingredients.',
    }
