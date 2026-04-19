"""
DERMAI — Skin Analyzer
Uses the trained acne_model.pkl + skin_type_model.pkl loaded by model_loader.
Feature extraction is IDENTICAL to what the Colab notebooks used for training.
"""

import cv2
import numpy as np
import base64
import logging

logger = logging.getLogger(__name__)

try:
    from skimage.feature import local_binary_pattern
    _LBP = True
except ImportError:
    _LBP = False

try:
    import mediapipe as mp
    import mediapipe.python.solutions.face_mesh as mp_face_mesh
    _MP = True
except ImportError:
    _MP = False

from modules.model_loader import get_acne_model, get_skin_type_model, get_label_encoders


# ── image helpers ─────────────────────────────────────────────────────────────

def _decode(image_data) -> np.ndarray:
    if isinstance(image_data, str):
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        image_data = base64.b64decode(image_data)
    arr = np.frombuffer(image_data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _preprocess(img, size=224):
    resized = cv2.resize(img, (size, size))
    blurred = cv2.GaussianBlur(resized, (5, 5), 0)
    return resized, blurred


# ── feature extraction (MUST match notebook exactly) ─────────────────────────

def _extract_features(img: np.ndarray) -> np.ndarray:
    """
    28-dimensional feature vector — identical to extract_features() in Colab notebooks.
    oil, texture, redness, acne_edge, saturation, brightness,
    r/g/b mean, r/g/b std, hist[0..15]
    """
    blur = img  # already blurred by caller
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(blur)
    hsv  = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # Feature 1: Oil (brightness threshold) — from architecture
    oil = np.sum(gray > 200) / gray.size

    # Feature 2: Texture via LBP variance — from architecture: texture = np.var(lbp)
    if _LBP:
        lbp     = local_binary_pattern(gray, 24, 3, method='uniform')
        texture = np.var(lbp) / 5000
    else:
        lap     = cv2.Laplacian(gray, cv2.CV_64F)
        texture = np.var(lap) / 2000

    # Feature 3: Redness — from architecture: red = np.mean(img[:,:,2])
    redness = (np.mean(r) - np.mean(g)) / 255.0

    # Feature 4: Acne edge density — from architecture:
    #   edges = cv2.Canny(gray, 50, 150)
    #   acne_score = np.sum(edges)/gray.size
    edges     = cv2.Canny(gray, 50, 150)
    acne_edge = np.sum(edges > 0) / gray.size

    # Feature 5–6: HSV saturation + brightness
    saturation = np.mean(hsv[:, :, 1]) / 255.0
    brightness = np.mean(hsv[:, :, 2]) / 255.0

    # Feature 7–12: RGB channel stats
    r_mean, g_mean, b_mean = np.mean(r)/255, np.mean(g)/255, np.mean(b)/255
    r_std,  g_std,  b_std  = np.std(r)/255,  np.std(g)/255,  np.std(b)/255

    # Feature 13–28: Grayscale histogram (16 bins)
    hist = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-8)

    feats = np.array([
        oil, texture, redness, acne_edge,
        saturation, brightness,
        r_mean, g_mean, b_mean,
        r_std,  g_std,  b_std,
    ] + hist.tolist(), dtype=np.float32)

    return np.clip(feats, 0, 1)


# ── region extraction ─────────────────────────────────────────────────────────

def _extract_regions(img: np.ndarray) -> dict:
    h, w = img.shape[:2]
    regions = {}

    if _MP:
        mp_fm = mp_face_mesh
        with mp_fm.FaceMesh(static_image_mode=True, max_num_faces=1,
                            min_detection_confidence=0.5) as fm:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = fm.process(rgb)
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark

                def crop(idx, pad=5):
                    pts = [(int(lm[i].x*w), int(lm[i].y*h)) for i in idx]
                    x0 = max(0, min(p[0] for p in pts)-pad)
                    x1 = min(w, max(p[0] for p in pts)+pad)
                    y0 = max(0, min(p[1] for p in pts)-pad)
                    y1 = min(h, max(p[1] for p in pts)+pad)
                    c  = img[y0:y1, x0:x1]
                    return c if c.size > 0 else None

                regions['forehead']    = crop([10, 338, 297, 332, 284])
                regions['nose']        = crop([1, 2, 98, 327, 168])
                regions['left_cheek']  = crop([234, 93, 132, 58])
                regions['right_cheek'] = crop([454, 323, 361, 288])

    if not regions:
        regions['forehead']    = img[0:int(h*.3),  int(w*.2):int(w*.8)]
        regions['nose']        = img[int(h*.3):int(h*.7), int(w*.35):int(w*.65)]
        regions['left_cheek']  = img[int(h*.4):int(h*.75), 0:int(w*.4)]
        regions['right_cheek'] = img[int(h*.4):int(h*.75), int(w*.6):w]

    return {k: v for k, v in regions.items() if v is not None and v.size > 0}


# ── model prediction ──────────────────────────────────────────────────────────

def _predict_with_models(features_flat: np.ndarray) -> dict:
    """Run trained models if available; fall back to rule-based classification."""
    encoders    = get_label_encoders()
    acne_model  = get_acne_model()
    skin_model  = get_skin_type_model()

    X = features_flat.reshape(1, -1)

    # ── Acne prediction ───────────────────────────────────────────
    if acne_model is not None:
        acne_pred   = int(acne_model.predict(X)[0])
        acne_proba  = acne_model.predict_proba(X)[0]
        acne_label  = encoders.get('acne', {}).get(str(acne_pred), str(acne_pred))
        has_acne    = 'acne' in acne_label.lower() and acne_label != 'no_acne'
        acne_conf   = float(max(acne_proba))
    else:
        # Rule-based fallback (architecture spec)
        acne_edge = float(features_flat[3])
        oil       = float(features_flat[0])
        has_acne  = acne_edge > 0.12 or (oil > 0.35 and acne_edge > 0.08)
        acne_conf = acne_edge

    # Acne severity from edge density
    acne_score = float(features_flat[3])
    if not has_acne:
        severity = 'none'
    elif acne_score > 0.20:
        severity = 'severe'
    elif acne_score > 0.12:
        severity = 'moderate'
    else:
        severity = 'mild'

    # ── Skin type prediction ──────────────────────────────────────
    if skin_model is not None:
        skin_pred   = int(skin_model.predict(X)[0])
        skin_proba  = skin_model.predict_proba(X)
        skin_classes = skin_model.classes_
        skin_label  = encoders.get('skin_type', {}).get(str(skin_pred), str(skin_pred))
        confidence  = {
            encoders.get('skin_type', {}).get(str(cls), str(cls)): round(float(prob)*100, 1)
            for cls, prob in zip(skin_classes, skin_proba[0])
        }
    else:
        # Rule-based fallback (from architecture spec)
        oil        = float(features_flat[0])
        texture    = float(features_flat[1])
        redness    = float(features_flat[2])
        moisture   = float(features_flat[4])  # saturation

        oily_s   = oil * .40 + texture * .20
        dry_s    = (1-moisture) * .40 + (1-oil) * .30 + texture * .30
        comb_s   = (oil * .5) if 0.25 < oil < 0.55 else 0.0
        sens_s   = redness * .60 + texture * .20

        scores    = {'oily': oily_s, 'dry': dry_s, 'combination': comb_s, 'sensitive': sens_s}
        skin_label = max(scores, key=scores.get)
        confidence = {k: round(v*100, 1) for k, v in scores.items()}
        confidence['normal'] = max(0, round(50 - max(oily_s, dry_s)*50, 1))

    conditions = [skin_label] + (['acne-prone'] if has_acne else [])

    return {
        'skin_type':     skin_label,
        'conditions':    conditions,
        'has_acne':      has_acne,
        'acne_severity': severity,
        'confidence':    confidence,
        'acne_conf':     round(acne_conf, 3),
    }


# ── public API ────────────────────────────────────────────────────────────────

def analyze_skin(image_data) -> dict:
    try:
        img = _decode(image_data)
        if img is None:
            return {'success': False, 'error': 'Could not decode image'}

        _, img_blur = _preprocess(img)
        regions     = _extract_regions(img_blur)

        if not regions:
            return {'success': False, 'error': 'No face detected'}

        # Compute features per region
        region_features = {}
        region_scores   = {}

        for name, region in regions.items():
            _, r_blur = _preprocess(region)
            f = _extract_features(r_blur)
            region_features[name] = f
            region_scores[name]   = {
                'oil':      round(float(f[0]), 3),
                'texture':  round(float(f[1]), 3),
                'redness':  round(float(f[2]), 3),
                'acne':     round(float(f[3]), 3),
                'moisture': round(float(f[4]), 3),
            }

        # Aggregate features (mean across all regions)
        all_feats  = np.stack(list(region_features.values()))
        mean_feats = np.mean(all_feats, axis=0)

        # T-zone vs cheek oil (for combination detection)
        t_oil  = np.mean([region_features.get('forehead', mean_feats)[0],
                          region_features.get('nose',     mean_feats)[0]])
        ch_oil = np.mean([region_features.get('left_cheek',  mean_feats)[0],
                          region_features.get('right_cheek', mean_feats)[0]])

        # Blend T-zone contrast into features (helps combination classifier)
        augmented = mean_feats.copy()
        augmented[0] = float(np.mean([t_oil * 0.6 + ch_oil * 0.4]))  # weighted oil

        # Predict
        pred = _predict_with_models(augmented)

        agg_scores = {
            'oil_score':      round(float(mean_feats[0]), 3),
            'texture_score':  round(float(mean_feats[1]), 3),
            'redness_score':  round(float(mean_feats[2]), 3),
            'acne_score':     round(float(mean_feats[3]), 3),
            'moisture_score': round(float(mean_feats[4]), 3),
            't_zone_oil':     round(float(t_oil),  3),
            'cheek_oil':      round(float(ch_oil), 3),
        }

        return {
            'success':          True,
            'skin_type':        pred['skin_type'],
            'conditions':       pred['conditions'],
            'has_acne':         pred['has_acne'],
            'acne_severity':    pred['acne_severity'],
            'confidence':       pred['confidence'],
            'scores':           agg_scores,
            'region_detail':    region_scores,
            'regions_detected': list(regions.keys()),
            'model_used':       get_acne_model() is not None,
            'message': (
                f"Detected {pred['skin_type']} skin"
                + (f" with {pred['acne_severity']} acne." if pred['has_acne'] else '.')
            ),
        }

    except Exception as exc:
        logger.exception('Skin analysis failed')
        return {
            'success':       False,
            'error':         str(exc),
            'skin_type':     'normal',
            'conditions':    ['normal'],
            'has_acne':      False,
            'acne_severity': 'none',
            'scores':        {},
        }
