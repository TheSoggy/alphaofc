/**
 * Compact Int8-quantized AlphaZero ResNet inference engine for browser & Node/Vitest.
 * Binary format (`AOFC` v1) matches PyTorch exporter & C++20 `nn_infer.hpp` identically.
 */

export const NN_MAGIC = 0x43464f41; // "AOFC" little-endian
export const NN_VERSION = 1;
export const NN_VALUE_SCALE = 20.0;

export interface QuantizedLinear {
  outFeatures: number;
  inFeatures: number;
  weights: Int8Array; // row-major [out * in]
  scales: Float32Array; // [out]
  bias: Float32Array; // [out]
}

export interface LayerNormParams {
  dim: number;
  gamma: Float32Array;
  beta: Float32Array;
}

export interface ResBlockWeights {
  fc1: QuantizedLinear;
  ln1: LayerNormParams;
  fc2: QuantizedLinear;
  ln2: LayerNormParams;
}

export interface AlphaOFCModel {
  inputDim: number;
  hiddenDim: number;
  numBlocks: number;
  fcIn: QuantizedLinear;
  lnIn: LayerNormParams;
  blocks: ResBlockWeights[];
  fcHead: QuantizedLinear;
}

export interface NNEvalOutput {
  ev: number;
  foulProb: number;
  flProb: number;
  policyLogit: number;
}

class BinaryReader {
  private view: DataView;
  private bytes: Uint8Array;
  private offset = 0;

  constructor(buf: ArrayBuffer) {
    this.view = new DataView(buf);
    this.bytes = new Uint8Array(buf);
  }

  readU32(): number {
    const v = this.view.getUint32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readI8Array(len: number): Int8Array {
    const out = new Int8Array(len);
    out.set(new Int8Array(this.bytes.buffer, this.bytes.byteOffset + this.offset, len));
    this.offset += len;
    return out;
  }

  readF32Array(len: number): Float32Array {
    const out = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      out[i] = this.view.getFloat32(this.offset + i * 4, true);
    }
    this.offset += len * 4;
    return out;
  }

  readLinear(outFeatures: number, inFeatures: number): QuantizedLinear {
    const weights = this.readI8Array(outFeatures * inFeatures);
    const scales = this.readF32Array(outFeatures);
    const bias = this.readF32Array(outFeatures);
    return { outFeatures, inFeatures, weights, scales, bias };
  }

  readLayerNorm(dim: number): LayerNormParams {
    const gamma = this.readF32Array(dim);
    const beta = this.readF32Array(dim);
    return { dim, gamma, beta };
  }
}

export function loadModelFromBuffer(buf: ArrayBuffer): AlphaOFCModel {
  const r = new BinaryReader(buf);
  const magic = r.readU32();
  if (magic !== NN_MAGIC) {
    throw new Error(`Invalid model magic: 0x${magic.toString(16)}`);
  }
  const version = r.readU32();
  if (version !== NN_VERSION) {
    throw new Error(`Unsupported model version: ${version}`);
  }
  const inputDim = r.readU32();
  const hiddenDim = r.readU32();
  const numBlocks = r.readU32();

  const fcIn = r.readLinear(hiddenDim, inputDim);
  const lnIn = r.readLayerNorm(hiddenDim);
  const blocks: ResBlockWeights[] = [];
  for (let b = 0; b < numBlocks; b++) {
    const fc1 = r.readLinear(hiddenDim, hiddenDim);
    const ln1 = r.readLayerNorm(hiddenDim);
    const fc2 = r.readLinear(hiddenDim, hiddenDim);
    const ln2 = r.readLayerNorm(hiddenDim);
    blocks.push({ fc1, ln1, fc2, ln2 });
  }
  const fcHead = r.readLinear(4, hiddenDim);

  return { inputDim, hiddenDim, numBlocks, fcIn, lnIn, blocks, fcHead };
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

function applyLayerNormReLU(
  vec: Float32Array,
  ln: LayerNormParams,
  dim: number,
  residual?: Float32Array,
): void {
  let mean = 0;
  for (let i = 0; i < dim; i++) {
    mean += vec[i];
  }
  mean /= dim;

  let variance = 0;
  for (let i = 0; i < dim; i++) {
    const d = vec[i] - mean;
    variance += d * d;
  }
  variance /= dim;
  const invStd = 1.0 / Math.sqrt(variance + 1e-5);

  const gamma = ln.gamma;
  const beta = ln.beta;
  if (residual) {
    for (let i = 0; i < dim; i++) {
      const norm = (vec[i] - mean) * invStd * gamma[i] + beta[i] + residual[i];
      vec[i] = norm > 0 ? norm : 0;
    }
  } else {
    for (let i = 0; i < dim; i++) {
      const norm = (vec[i] - mean) * invStd * gamma[i] + beta[i];
      vec[i] = norm > 0 ? norm : 0;
    }
  }
}

function applyLinearDense(
  input: Float32Array,
  layer: QuantizedLinear,
  out: Float32Array,
): void {
  const { outFeatures, inFeatures, weights, scales, bias } = layer;
  const end4 = inFeatures - (inFeatures & 3);
  for (let r = 0; r < outFeatures; r++) {
    const rowOff = r * inFeatures;
    let a0 = 0;
    let a1 = 0;
    let a2 = 0;
    let a3 = 0;
    let c = 0;
    for (; c < end4; c += 4) {
      const idx = rowOff + c;
      a0 += weights[idx] * input[c];
      a1 += weights[idx + 1] * input[c + 1];
      a2 += weights[idx + 2] * input[c + 2];
      a3 += weights[idx + 3] * input[c + 3];
    }
    let acc = a0 + a1 + a2 + a3;
    for (; c < inFeatures; c++) {
      acc += weights[rowOff + c] * input[c];
    }
    out[r] = acc * scales[r] + bias[r];
  }
}

export interface NNScratch {
  h: Float32Array;
  tmp1: Float32Array;
  tmp2: Float32Array;
  activeIdx: Int32Array;
  headOut: Float32Array;
}

export function createNNScratch(hiddenDim = 320): NNScratch {
  return {
    h: new Float32Array(hiddenDim),
    tmp1: new Float32Array(hiddenDim),
    tmp2: new Float32Array(hiddenDim),
    activeIdx: new Int32Array(208),
    headOut: new Float32Array(4),
  };
}

/**
 * Evaluate a 288- or 352-float afterstate through the quantized ResNet.
 * Uses sparse skip on binary card planes [0..207] for ~3x faster layer-1 inference.
 */
export function evaluateAfterstateNN(
  model: AlphaOFCModel,
  features: Float32Array,
  scratch: NNScratch = createNNScratch(model.hiddenDim),
): NNEvalOutput {
  const dim = model.hiddenDim;
  const { h, tmp1, tmp2, activeIdx, headOut } = scratch;

  // Collect active indices in sparse planes 0..207, then dense tail 208..inputDim-1.
  let activeCount = 0;
  for (let i = 0; i < 208; i++) {
    if (features[i] !== 0) {
      activeIdx[activeCount++] = i;
    }
  }

  // Layer 1: fcIn (sparse 0..207 + dense 208..inputDim) + LayerNorm + ReLU
  const fcIn = model.fcIn;
  const inDim = fcIn.inFeatures;
  const wIn = fcIn.weights;
  const sIn = fcIn.scales;
  const bIn = fcIn.bias;

  for (let r = 0; r < dim; r++) {
    const rowOff = r * inDim;
    let acc = 0;
    for (let k = 0; k < activeCount; k++) {
      const idx = activeIdx[k];
      acc += wIn[rowOff + idx]; // binary 1.0 plane
    }
    for (let c = 208; c < inDim; c++) {
      acc += wIn[rowOff + c] * features[c];
    }
    h[r] = acc * sIn[r] + bIn[r];
  }
  applyLayerNormReLU(h, model.lnIn, dim);

  // Residual Blocks: out = ReLU(LN2(FC2(ReLU(LN1(FC1(h))))) + h)
  for (let b = 0; b < model.numBlocks; b++) {
    const blk = model.blocks[b];
    applyLinearDense(h, blk.fc1, tmp1);
    applyLayerNormReLU(tmp1, blk.ln1, dim);
    applyLinearDense(tmp1, blk.fc2, tmp2);
    applyLayerNormReLU(tmp2, blk.ln2, dim, h);
    h.set(tmp2);
  }

  // Output head
  applyLinearDense(h, model.fcHead, headOut);

  return {
    ev: headOut[0] * NN_VALUE_SCALE,
    foulProb: sigmoid(headOut[1]),
    flProb: sigmoid(headOut[2]),
    policyLogit: headOut[3],
  };
}
