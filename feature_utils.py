"""
feature_utils.py
────────────────
Shared feature extraction used by BOTH train_landmarks.py and webcam_predict.py.
MUST be kept identical in both — this file is the single source of truth.

Feature vector layout (225 floats total):
  Per hand (111 floats × 2 hands):
    [0:63]    XYZ coords (normalised)
    [63:78]   Finger bend angles (15)
    [78:88]   Fingertip pairwise distances (10)
    [88:93]   Palm-to-fingertip distances (5)
    [93:96]   Hand orientation vector (3)
    [96:101]  Finger curl ratios (5)          ← NEW
    [101:105] Inter-finger spread angles (4)  ← NEW
    [105:106] Palm aspect ratio (1)           ← NEW
    [106:111] Z-depth rank per fingertip (5)  ← NEW

  Inter-hand (3 floats):
    [222:225] Wrist distance vector, or zeros if only 1 hand
"""

import numpy as np

# ── Landmark indices ──────────────────────────────────────────────────────────
FINGER_TIPS = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky tips

# MCP (base) joints for each finger
FINGER_MCPS = [1, 5, 9, 13, 17]    # thumb CMC, index MCP, middle MCP, ring MCP, pinky MCP

# Joint-angle triplets: (parent, joint, child) → angle at joint
# Each finger chain has 4 landmarks → 3 angles
FINGER_CHAINS = [
    [0,  1,  2,  3,  4],   # Thumb
    [0,  5,  6,  7,  8],   # Index
    [0,  9, 10, 11, 12],   # Middle
    [0, 13, 14, 15, 16],   # Ring
    [0, 17, 18, 19, 20],   # Pinky
]
TRIPLETS = []
for chain in FINGER_CHAINS:
    for i in range(len(chain) - 2):
        TRIPLETS.append((chain[i], chain[i + 1], chain[i + 2]))
# 3 angles per finger × 5 fingers = 15 angles

HAND_FEAT_SIZE = 111   # features per hand
FEAT_SIZE      = 225   # total: 111×2 + 3 inter-hand


# ── Helpers ───────────────────────────────────────────────────────────────────
def _angle(p1, p2, p3):
    """Angle in radians at vertex p2 formed by the sequence p1-p2-p3."""
    v1 = p1 - p2
    v2 = p3 - p2
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(np.arccos(np.clip(cos_a, -1.0, 1.0)))


def _normalize_coords(raw):
    """
    Translate so wrist (index 0) is at origin, then scale to unit bounding box.
    raw: np.float32 array (21, 3)
    Returns: (21, 3) ndarray, normalised.
    """
    c = raw - raw[0]             # translate wrist to origin
    s = np.max(np.abs(c)) + 1e-6
    return c / s


def hand_features(lms_list):
    """
    Build 111-float feature vector from one hand's 21-landmark list
    (MediaPipe NormalizedLandmark objects).

    Layout:
      0:63   – normalised XYZ coords (63)
      63:78  – finger bend angles     (15)
      78:88  – fingertip pairwise distances (10)
      88:93  – palm-to-fingertip distances   (5)
      93:96  – hand orientation vector       (3)
      96:101 – finger curl ratios            (5)  ← NEW
      101:105– inter-finger spread angles    (4)  ← NEW
      105:106– palm aspect ratio             (1)  ← NEW
      106:111– Z-depth rank per fingertip    (5)  ← NEW
    """
    raw    = np.array([[lm.x, lm.y, lm.z] for lm in lms_list], dtype=np.float32)
    coords = _normalize_coords(raw)

    # ── Original features ────────────────────────────────────────────────────
    flat   = coords.flatten()                                          # 63

    angles = np.array(
        [_angle(coords[t[0]], coords[t[1]], coords[t[2]]) for t in TRIPLETS],
        dtype=np.float32,
    )                                                                  # 15

    tips      = coords[FINGER_TIPS]
    tip_dists = np.array(
        [np.linalg.norm(tips[i] - tips[j])
         for i in range(5) for j in range(i + 1, 5)],
        dtype=np.float32,
    )                                                                  # 10

    palm_dists = np.array(
        [np.linalg.norm(coords[t]) for t in FINGER_TIPS],
        dtype=np.float32,
    )                                                                  # 5

    orient = coords[12] / (np.linalg.norm(coords[12]) + 1e-6)         # 3

    # ── NEW: Finger curl ratios ──────────────────────────────────────────────
    # Ratio of straight-line tip-to-MCP distance vs. summed bone lengths.
    # Low ratio = curled finger, high ratio = extended finger.
    curl_ratios = np.zeros(5, dtype=np.float32)
    for fi, chain in enumerate(FINGER_CHAINS):
        # summed bone lengths along the chain (excluding wrist→MCP)
        bone_len = 0.0
        for bi in range(1, len(chain) - 1):
            bone_len += np.linalg.norm(coords[chain[bi + 1]] - coords[chain[bi]])
        bone_len = max(bone_len, 1e-6)
        # straight-line distance from MCP to tip
        tip_dist = np.linalg.norm(coords[chain[-1]] - coords[chain[1]])
        curl_ratios[fi] = tip_dist / bone_len                         # 5

    # ── NEW: Inter-finger spread angles ──────────────────────────────────────
    # Angle between adjacent finger vectors (MCP → tip), in radians.
    # Helps distinguish U/V (small spread) from W/K (large spread).
    spread_angles = np.zeros(4, dtype=np.float32)
    for fi in range(4):
        # vector from MCP to tip for finger fi and fi+1
        v1 = coords[FINGER_TIPS[fi + 1]] - coords[FINGER_MCPS[fi + 1]]
        v2 = coords[FINGER_TIPS[fi + 2]] - coords[FINGER_MCPS[fi + 2]] if fi + 2 < 5 else \
             coords[FINGER_TIPS[fi + 1]] - coords[FINGER_MCPS[fi + 1]]
        # actually use pairs: (thumb-index), (index-middle), (middle-ring), (ring-pinky)
        v_a = coords[FINGER_TIPS[fi]]   - coords[FINGER_MCPS[fi]]
        v_b = coords[FINGER_TIPS[fi+1]] - coords[FINGER_MCPS[fi+1]]
        cos_a = np.dot(v_a, v_b) / (np.linalg.norm(v_a) * np.linalg.norm(v_b) + 1e-6)
        spread_angles[fi] = np.arccos(np.clip(cos_a, -1.0, 1.0))      # 4

    # ── NEW: Palm aspect ratio ───────────────────────────────────────────────
    # Width (MCP span) vs height (wrist to middle MCP).
    palm_pts  = coords[[0, 5, 9, 13, 17]]   # wrist + 4 MCPs
    palm_bbox = palm_pts.max(axis=0) - palm_pts.min(axis=0)
    palm_w    = max(palm_bbox[0], 1e-6)
    palm_h    = max(palm_bbox[1], 1e-6)
    palm_ar   = np.array([palm_w / palm_h], dtype=np.float32)          # 1

    # ── NEW: Z-depth rank per fingertip ──────────────────────────────────────
    # Normalised Z values of each fingertip relative to the palm centre.
    # Helps when some fingers point towards/away from the camera.
    palm_z      = coords[[0, 5, 9, 13, 17], 2].mean()
    tip_zdepth  = np.array(
        [coords[t, 2] - palm_z for t in FINGER_TIPS],
        dtype=np.float32,
    )
    # Normalise to [-1, 1] range
    z_range     = max(np.abs(tip_zdepth).max(), 1e-6)
    tip_zdepth /= z_range                                             # 5

    return np.concatenate([
        flat, angles, tip_dists, palm_dists, orient,                   # 96 (original)
        curl_ratios, spread_angles, palm_ar, tip_zdepth,               # 15 (new)
    ])  # 111 total


def extract_features(result):
    """
    Build full 225-float feature vector from a MediaPipe
    HandLandmarker detection result (can have 1 or 2 hands).

    Returns None if no hand is detected.
    """
    if not result.hand_landmarks:
        return None

    h1    = hand_features(result.hand_landmarks[0])                    # 111

    if len(result.hand_landmarks) > 1:
        h2 = hand_features(result.hand_landmarks[1])                   # 111
        c1 = np.array([[lm.x, lm.y, lm.z]
                       for lm in result.hand_landmarks[0]], dtype=np.float32)
        c2 = np.array([[lm.x, lm.y, lm.z]
                       for lm in result.hand_landmarks[1]], dtype=np.float32)
        inter = (c1[0] - c2[0]).astype(np.float32)                     # 3
    else:
        h2    = np.zeros(HAND_FEAT_SIZE, dtype=np.float32)
        inter = np.zeros(3, dtype=np.float32)

    return np.concatenate([h1, h2, inter])                             # 225
