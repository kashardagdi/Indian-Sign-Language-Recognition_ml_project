/**
 * modelBuilder.js
 * ────────────────
 * Builds the ISL ResNet model architecture in TF.js and loads
 * pre-trained weights from the exported binary file.
 * This avoids all Keras 3 → TF.js conversion issues.
 *
 * Architecture (matches train_landmarks.py):
 *   Input(225) → Dense(512) → BN → ReLU → Dropout(0.4)
 *   → ResBlock1(512→512, skip=identity)
 *   → ResBlock2(512→256, skip=Dense(256))
 *   → ResBlock3(256→128, skip=Dense(128))
 *   → Dense(64) → BN → ReLU → Dropout(0.2)
 *   → Dense(26, softmax)  [output]
 */
import * as tf from '@tensorflow/tfjs';

/**
 * Build the model architecture. Layers are named to match the weight manifest.
 */
function buildModel() {
    const input = tf.input({ shape: [225], name: 'input' });

    // ── Stem ──
    let x = tf.layers.dense({ units: 512, name: 'stem_dense', useBias: true }).apply(input);
    x = tf.layers.batchNormalization({ name: 'stem_bn' }).apply(x);
    x = tf.layers.activation({ activation: 'relu', name: 'stem_relu' }).apply(x);
    x = tf.layers.dropout({ rate: 0.4, name: 'stem_drop' }).apply(x);

    // ── Residual Block 1 (512 → 512, identity shortcut) ──
    let shortcut = x;
    x = tf.layers.dense({ units: 512, name: 'res1_dense1', useBias: true }).apply(x);
    x = tf.layers.batchNormalization({ name: 'res1_bn1' }).apply(x);
    x = tf.layers.activation({ activation: 'relu', name: 'res1_relu1' }).apply(x);
    x = tf.layers.dropout({ rate: 0.35, name: 'res1_drop1' }).apply(x);
    x = tf.layers.dense({ units: 512, name: 'res1_dense2', useBias: true }).apply(x);
    x = tf.layers.batchNormalization({ name: 'res1_bn2' }).apply(x);
    x = tf.layers.add({ name: 'res1_add' }).apply([x, shortcut]);
    x = tf.layers.activation({ activation: 'relu', name: 'res1_relu2' }).apply(x);

    // ── Residual Block 2 (512 → 256, projection shortcut) ──
    shortcut = tf.layers.dense({ units: 256, name: 'res2_proj', useBias: true }).apply(x);
    x = tf.layers.dense({ units: 256, name: 'res2_dense1', useBias: true }).apply(x);
    x = tf.layers.batchNormalization({ name: 'res2_bn1' }).apply(x);
    x = tf.layers.activation({ activation: 'relu', name: 'res2_relu1' }).apply(x);
    x = tf.layers.dropout({ rate: 0.3, name: 'res2_drop1' }).apply(x);
    x = tf.layers.dense({ units: 256, name: 'res2_dense2', useBias: true }).apply(x);
    x = tf.layers.batchNormalization({ name: 'res2_bn2' }).apply(x);
    x = tf.layers.add({ name: 'res2_add' }).apply([x, shortcut]);
    x = tf.layers.activation({ activation: 'relu', name: 'res2_relu2' }).apply(x);

    // ── Residual Block 3 (256 → 128, projection shortcut) ──
    shortcut = tf.layers.dense({ units: 128, name: 'res3_proj', useBias: true }).apply(x);
    x = tf.layers.dense({ units: 128, name: 'res3_dense1', useBias: true }).apply(x);
    x = tf.layers.batchNormalization({ name: 'res3_bn1' }).apply(x);
    x = tf.layers.activation({ activation: 'relu', name: 'res3_relu1' }).apply(x);
    x = tf.layers.dropout({ rate: 0.25, name: 'res3_drop1' }).apply(x);
    x = tf.layers.dense({ units: 128, name: 'res3_dense2', useBias: true }).apply(x);
    x = tf.layers.batchNormalization({ name: 'res3_bn2' }).apply(x);
    x = tf.layers.add({ name: 'res3_add' }).apply([x, shortcut]);
    x = tf.layers.activation({ activation: 'relu', name: 'res3_relu2' }).apply(x);

    // ── Final layers ──
    x = tf.layers.dense({ units: 64, name: 'final_dense', useBias: true }).apply(x);
    x = tf.layers.batchNormalization({ name: 'final_bn' }).apply(x);
    x = tf.layers.activation({ activation: 'relu', name: 'final_relu' }).apply(x);
    x = tf.layers.dropout({ rate: 0.2, name: 'final_drop' }).apply(x);
    const output = tf.layers.dense({ units: 26, activation: 'softmax', name: 'output', useBias: true }).apply(x);

    return tf.model({ inputs: input, outputs: output, name: 'ISL_ResNet' });
}

/**
 * Load the pre-trained weights into the model.
 * @param {string} weightsUrl - URL to the weights manifest JSON
 * @returns {Promise<tf.LayersModel>}
 */
export async function loadISLModel(weightsUrl = '/tfjs_model/weights_manifest.json') {
    console.log('Building ISL model architecture...');
    const model = buildModel();

    console.log('Loading weight manifest...');
    const manifestResp = await fetch(weightsUrl);
    const manifest = await manifestResp.json();

    // Load the binary weights
    const binUrl = weightsUrl.replace('weights_manifest.json', manifest.paths[0]);
    console.log('Loading weights from', binUrl);
    const binResp = await fetch(binUrl);
    const buffer = await binResp.arrayBuffer();

    // Parse the buffer into named tensors
    const weightMap = {};
    let offset = 0;
    for (const spec of manifest.weights) {
        const numElements = spec.shape.reduce((a, b) => a * b, 1);
        const byteLength = numElements * 4; // float32
        const arr = new Float32Array(buffer, offset, numElements);
        offset += byteLength;

        // Map weight name to the model's layer weights
        // Manifest format: "layer_name/var_name"
        const [layerName, varName] = spec.name.split('/');
        if (!weightMap[layerName]) weightMap[layerName] = {};
        weightMap[layerName][varName] = tf.tensor(arr, spec.shape);
    }

    // Set weights on each layer
    for (const layer of model.layers) {
        const layerWeights = weightMap[layer.name];
        if (!layerWeights) continue;

        const currentWeights = layer.getWeights();
        const newWeights = [];

        if (layer.getClassName() === 'Dense') {
            newWeights.push(layerWeights['kernel']);
            if (layerWeights['bias']) newWeights.push(layerWeights['bias']);
        } else if (layer.getClassName() === 'BatchNormalization') {
            // BN weights order in TF.js: [gamma, beta, moving_mean, moving_variance]
            newWeights.push(layerWeights['gamma']);
            newWeights.push(layerWeights['beta']);
            newWeights.push(layerWeights['moving_mean']);
            newWeights.push(layerWeights['moving_variance']);
        }

        if (newWeights.length > 0) {
            layer.setWeights(newWeights);
        }
    }

    console.log('Model loaded with pre-trained weights!');
    return model;
}
