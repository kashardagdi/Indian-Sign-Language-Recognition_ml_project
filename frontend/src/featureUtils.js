/**
 * featureUtils.js
 * ────────────────
 * Port of feature_utils.py — extracts a 225-float feature vector from
 * MediaPipe HandLandmarker results, for use with the ISL TF.js model.
 *
 * Feature vector layout (225 floats total):
 *   Per hand (111 floats × 2 hands):
 *     [0:63]    XYZ coords (normalised)
 *     [63:78]   Finger bend angles (15)
 *     [78:88]   Fingertip pairwise distances (10)
 *     [88:93]   Palm-to-fingertip distances (5)
 *     [93:96]   Hand orientation vector (3)
 *     [96:101]  Finger curl ratios (5)
 *     [101:105] Inter-finger spread angles (4)
 *     [105:106] Palm aspect ratio (1)
 *     [106:111] Z-depth rank per fingertip (5)
 *   Inter-hand (3 floats):
 *     [222:225] Wrist distance vector, or zeros if only 1 hand
 */

// ── Landmark indices ──
const FINGER_TIPS = [4, 8, 12, 16, 20];
const FINGER_MCPS = [1, 5, 9, 13, 17];

const FINGER_CHAINS = [
    [0, 1, 2, 3, 4],    // Thumb
    [0, 5, 6, 7, 8],    // Index
    [0, 9, 10, 11, 12], // Middle
    [0, 13, 14, 15, 16],// Ring
    [0, 17, 18, 19, 20],// Pinky
];

// Joint-angle triplets: (parent, joint, child)
const TRIPLETS = [];
for (const chain of FINGER_CHAINS) {
    for (let i = 0; i < chain.length - 2; i++) {
        TRIPLETS.push([chain[i], chain[i + 1], chain[i + 2]]);
    }
}
// 3 angles per finger × 5 fingers = 15 angles

export const HAND_FEAT_SIZE = 111;
export const FEAT_SIZE = 225;  // 111×2 + 3 inter-hand

// ── Math helpers ──
function vecSub(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function vecDot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function vecNorm(v) {
    return Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

function angleBetween(p1, p2, p3) {
    // Angle in radians at vertex p2 formed by p1-p2-p3
    const v1 = vecSub(p1, p2);
    const v2 = vecSub(p3, p2);
    const cosA = vecDot(v1, v2) / (vecNorm(v1) * vecNorm(v2) + 1e-6);
    return Math.acos(Math.max(-1, Math.min(1, cosA)));
}

function normalizeCoords(raw) {
    // Translate wrist (index 0) to origin, scale to unit bounding box
    // raw: array of 21 [x,y,z] arrays
    const coords = raw.map(p => [p[0] - raw[0][0], p[1] - raw[0][1], p[2] - raw[0][2]]);
    let maxAbs = 1e-6;
    for (const c of coords) {
        for (const v of c) {
            if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
        }
    }
    return coords.map(c => [c[0] / maxAbs, c[1] / maxAbs, c[2] / maxAbs]);
}

/**
 * Build 111-float feature vector from one hand's 21 landmarks.
 * @param {Array} landmarks - Array of 21 {x, y, z} objects (MediaPipe normalized landmarks)
 * @returns {Float32Array} 111-float feature vector
 */
export function handFeatures(landmarks) {
    const raw = landmarks.map(lm => [lm.x, lm.y, lm.z]);
    const coords = normalizeCoords(raw);

    const features = [];

    // 1. Flattened normalised XYZ coords (63 floats)
    for (const c of coords) {
        features.push(c[0], c[1], c[2]);
    }

    // 2. Finger bend angles (15 floats)
    for (const [i, j, k] of TRIPLETS) {
        features.push(angleBetween(coords[i], coords[j], coords[k]));
    }

    // 3. Fingertip pairwise distances (10 floats)
    const tips = FINGER_TIPS.map(i => coords[i]);
    for (let i = 0; i < 5; i++) {
        for (let j = i + 1; j < 5; j++) {
            features.push(vecNorm(vecSub(tips[i], tips[j])));
        }
    }

    // 4. Palm-to-fingertip distances (5 floats)
    for (const t of FINGER_TIPS) {
        features.push(vecNorm(coords[t])); // distance from wrist (origin)
    }

    // 5. Hand orientation vector (3 floats)
    const mid = coords[12]; // middle finger tip
    const midNorm = vecNorm(mid) + 1e-6;
    features.push(mid[0] / midNorm, mid[1] / midNorm, mid[2] / midNorm);

    // 6. Finger curl ratios (5 floats)
    for (let fi = 0; fi < FINGER_CHAINS.length; fi++) {
        const chain = FINGER_CHAINS[fi];
        let boneLen = 0;
        for (let bi = 1; bi < chain.length - 1; bi++) {
            boneLen += vecNorm(vecSub(coords[chain[bi + 1]], coords[chain[bi]]));
        }
        boneLen = Math.max(boneLen, 1e-6);
        const tipDist = vecNorm(vecSub(coords[chain[chain.length - 1]], coords[chain[1]]));
        features.push(tipDist / boneLen);
    }

    // 7. Inter-finger spread angles (4 floats)
    for (let fi = 0; fi < 4; fi++) {
        const vA = vecSub(coords[FINGER_TIPS[fi]], coords[FINGER_MCPS[fi]]);
        const vB = vecSub(coords[FINGER_TIPS[fi + 1]], coords[FINGER_MCPS[fi + 1]]);
        const cosA = vecDot(vA, vB) / (vecNorm(vA) * vecNorm(vB) + 1e-6);
        features.push(Math.acos(Math.max(-1, Math.min(1, cosA))));
    }

    // 8. Palm aspect ratio (1 float)
    const palmIndices = [0, 5, 9, 13, 17];
    const palmPts = palmIndices.map(i => coords[i]);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of palmPts) {
        if (p[0] < minX) minX = p[0];
        if (p[0] > maxX) maxX = p[0];
        if (p[1] < minY) minY = p[1];
        if (p[1] > maxY) maxY = p[1];
    }
    const palmW = Math.max(maxX - minX, 1e-6);
    const palmH = Math.max(maxY - minY, 1e-6);
    features.push(palmW / palmH);

    // 9. Z-depth rank per fingertip (5 floats)
    const palmZ = palmPts.reduce((sum, p) => sum + p[2], 0) / palmPts.length;
    const tipZDepth = FINGER_TIPS.map(t => coords[t][2] - palmZ);
    let zMax = 1e-6;
    for (const z of tipZDepth) {
        if (Math.abs(z) > zMax) zMax = Math.abs(z);
    }
    for (const z of tipZDepth) {
        features.push(z / zMax);
    }

    return new Float32Array(features); // 111 total
}

/**
 * Build full 225-float feature vector from MediaPipe HandLandmarker results.
 * @param {Array} allHandLandmarks - Array of hand landmark arrays (1 or 2 hands)
 * @returns {Float32Array|null} 225-float feature vector, or null if no hands
 */
export function extractFeatures(allHandLandmarks) {
    if (!allHandLandmarks || allHandLandmarks.length === 0) return null;

    const h1 = handFeatures(allHandLandmarks[0]); // 111

    let h2, inter;
    if (allHandLandmarks.length > 1) {
        h2 = handFeatures(allHandLandmarks[1]); // 111
        const w1 = allHandLandmarks[0][0];
        const w2 = allHandLandmarks[1][0];
        inter = new Float32Array([w1.x - w2.x, w1.y - w2.y, w1.z - w2.z]); // 3
    } else {
        h2 = new Float32Array(HAND_FEAT_SIZE); // zeros
        inter = new Float32Array(3); // zeros
    }

    // Concatenate: h1 (111) + h2 (111) + inter (3) = 225
    const result = new Float32Array(FEAT_SIZE);
    result.set(h1, 0);
    result.set(h2, HAND_FEAT_SIZE);
    result.set(inter, 2 * HAND_FEAT_SIZE);

    return result;
}

/** Class labels A–Z */
export const CLASS_LABELS = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z'
];
