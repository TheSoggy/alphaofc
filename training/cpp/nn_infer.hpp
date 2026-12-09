#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace aofc {

constexpr uint32_t NN_MAGIC = 0x43464F41u; // "AOFC"
constexpr uint32_t NN_VERSION = 1u;
constexpr float NN_VALUE_SCALE = 20.0f;

struct QuantizedLinear {
  int out_features = 0;
  int in_features = 0;
  std::vector<int8_t> weights;
  std::vector<float> scales;
  std::vector<float> bias;
};

struct LayerNormParams {
  int dim = 0;
  std::vector<float> gamma;
  std::vector<float> beta;
};

struct ResBlock {
  QuantizedLinear fc1;
  LayerNormParams ln1;
  QuantizedLinear fc2;
  LayerNormParams ln2;
};

struct NNOutput {
  float ev;
  float foul_prob;
  float fl_prob;
  float policy_logit;
};

inline float sigmoid_f(float x) {
  if (x >= 0.0f) {
    float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  float z = std::exp(x);
  return z / (1.0f + z);
}

class AlphaOFCModel {
 public:
  int input_dim = 0;
  int hidden_dim = 0;
  int num_blocks = 0;
  QuantizedLinear fc_in;
  LayerNormParams ln_in;
  std::vector<ResBlock> blocks;
  QuantizedLinear fc_head;

  static AlphaOFCModel load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open model file: " + path);

    auto read_u32 = [&in]() -> uint32_t {
      uint32_t v = 0;
      in.read(reinterpret_cast<char*>(&v), 4);
      return v;
    };
    auto read_linear = [&in](int out_f, int in_f) -> QuantizedLinear {
      QuantizedLinear l;
      l.out_features = out_f;
      l.in_features = in_f;
      l.weights.resize(static_cast<size_t>(out_f) * in_f);
      l.scales.resize(out_f);
      l.bias.resize(out_f);
      in.read(reinterpret_cast<char*>(l.weights.data()), l.weights.size());
      in.read(reinterpret_cast<char*>(l.scales.data()), l.scales.size() * 4);
      in.read(reinterpret_cast<char*>(l.bias.data()), l.bias.size() * 4);
      return l;
    };
    auto read_ln = [&in](int dim) -> LayerNormParams {
      LayerNormParams ln;
      ln.dim = dim;
      ln.gamma.resize(dim);
      ln.beta.resize(dim);
      in.read(reinterpret_cast<char*>(ln.gamma.data()), dim * 4);
      in.read(reinterpret_cast<char*>(ln.beta.data()), dim * 4);
      return ln;
    };

    uint32_t magic = read_u32();
    if (magic != NN_MAGIC) throw std::runtime_error("Bad AOFC magic in " + path);
    uint32_t ver = read_u32();
    if (ver != NN_VERSION) throw std::runtime_error("Unsupported AOFC version");

    AlphaOFCModel m;
    m.input_dim = static_cast<int>(read_u32());
    m.hidden_dim = static_cast<int>(read_u32());
    m.num_blocks = static_cast<int>(read_u32());
    if (m.hidden_dim <= 0 || m.hidden_dim > 512) {
      throw std::runtime_error("Unsupported AOFC hidden_dim (max 512)");
    }
    if (m.input_dim < 208 || m.input_dim > 512) {
      throw std::runtime_error("Unsupported AOFC input_dim");
    }
    m.fc_in = read_linear(m.hidden_dim, m.input_dim);
    m.ln_in = read_ln(m.hidden_dim);
    m.blocks.resize(m.num_blocks);
    for (int b = 0; b < m.num_blocks; ++b) {
      m.blocks[b].fc1 = read_linear(m.hidden_dim, m.hidden_dim);
      m.blocks[b].ln1 = read_ln(m.hidden_dim);
      m.blocks[b].fc2 = read_linear(m.hidden_dim, m.hidden_dim);
      m.blocks[b].ln2 = read_ln(m.hidden_dim);
    }
    m.fc_head = read_linear(4, m.hidden_dim);
    if (!in) throw std::runtime_error("Truncated model file: " + path);
    return m;
  }

  NNOutput forward(const float* features) const {
    const int dim = hidden_dim;
    // Stack buffers sized up to 512 (supports 192, 256, 384, 512 widths cleanly).
    float h[512], tmp1[512], tmp2[512];
    int active_idx[208];
    int active_cnt = 0;
    for (int i = 0; i < 208; ++i) {
      if (features[i] != 0.0f) active_idx[active_cnt++] = i;
    }

    const int in_f = fc_in.in_features;
    for (int r = 0; r < dim; ++r) {
      const int8_t* w = fc_in.weights.data() + static_cast<size_t>(r) * in_f;
      float acc = 0.0f;
      for (int k = 0; k < active_cnt; ++k) {
        acc += static_cast<float>(w[active_idx[k]]);
      }
      int c = 208;
#ifdef __ARM_NEON
      float32x4_t acc0 = vdupq_n_f32(0.0f);
      float32x4_t acc1 = vdupq_n_f32(0.0f);
      float32x4_t acc2 = vdupq_n_f32(0.0f);
      float32x4_t acc3 = vdupq_n_f32(0.0f);
      for (; c + 16 <= in_f; c += 16) {
        int8x16_t w8 = vld1q_s8(w + c);
        int16x8_t w16_lo = vmovl_s8(vget_low_s8(w8));
        int16x8_t w16_hi = vmovl_s8(vget_high_s8(w8));
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16_lo))), vld1q_f32(features + c));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16_lo))), vld1q_f32(features + c + 4));
        acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16_hi))), vld1q_f32(features + c + 8));
        acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16_hi))), vld1q_f32(features + c + 12));
      }
      acc += vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#endif
      for (; c < in_f; ++c) {
        acc += static_cast<float>(w[c]) * features[c];
      }
      h[r] = acc * fc_in.scales[r] + fc_in.bias[r];
    }
    apply_ln_relu(h, ln_in, dim, nullptr);

    for (int b = 0; b < num_blocks; ++b) {
      const auto& blk = blocks[b];
      apply_linear_dense(h, blk.fc1, tmp1);
      apply_ln_relu(tmp1, blk.ln1, dim, nullptr);
      apply_linear_dense(tmp1, blk.fc2, tmp2);
      apply_ln_relu(tmp2, blk.ln2, dim, h);
      for (int i = 0; i < dim; ++i) h[i] = tmp2[i];
    }

    float head[4];
    apply_linear_dense(h, fc_head, head);

    return NNOutput{
        head[0] * NN_VALUE_SCALE,
        sigmoid_f(head[1]),
        sigmoid_f(head[2]),
        head[3],
    };
  }

  // Batched forward pass processing 4 items simultaneously to reuse int8->f32 weight loads in ARM NEON.
  void forward_batch(const float* feats_flat, int stride, int count, NNOutput* out) const {
    const int dim = hidden_dim;
    const int in_f = fc_in.in_features;
    int idx = 0;

    for (; idx + 4 <= count; idx += 4) {
      alignas(16) float h[4][512];
      alignas(16) float tmp1[4][512];
      alignas(16) float tmp2[4][512];

      const float* f0 = feats_flat + static_cast<size_t>(idx + 0) * stride;
      const float* f1 = feats_flat + static_cast<size_t>(idx + 1) * stride;
      const float* f2 = feats_flat + static_cast<size_t>(idx + 2) * stride;
      const float* f3 = feats_flat + static_cast<size_t>(idx + 3) * stride;

      int active_idx[4][208];
      int active_cnt[4]{};
      for (int i = 0; i < 208; ++i) {
        if (f0[i] != 0.0f) active_idx[0][active_cnt[0]++] = i;
        if (f1[i] != 0.0f) active_idx[1][active_cnt[1]++] = i;
        if (f2[i] != 0.0f) active_idx[2][active_cnt[2]++] = i;
        if (f3[i] != 0.0f) active_idx[3][active_cnt[3]++] = i;
      }

      for (int r = 0; r < dim; ++r) {
        const int8_t* w = fc_in.weights.data() + static_cast<size_t>(r) * in_f;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int k = 0; k < active_cnt[0]; ++k) acc0 += static_cast<float>(w[active_idx[0][k]]);
        for (int k = 0; k < active_cnt[1]; ++k) acc1 += static_cast<float>(w[active_idx[1][k]]);
        for (int k = 0; k < active_cnt[2]; ++k) acc2 += static_cast<float>(w[active_idx[2][k]]);
        for (int k = 0; k < active_cnt[3]; ++k) acc3 += static_cast<float>(w[active_idx[3][k]]);

        int c = 208;
#ifdef __ARM_NEON
        float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
        float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
        float32x4_t v2a = vdupq_n_f32(0.0f), v2b = vdupq_n_f32(0.0f);
        float32x4_t v3a = vdupq_n_f32(0.0f), v3b = vdupq_n_f32(0.0f);
        for (; c + 16 <= in_f; c += 16) {
          int8x16_t w8 = vld1q_s8(w + c);
          int16x8_t w16_lo = vmovl_s8(vget_low_s8(w8));
          int16x8_t w16_hi = vmovl_s8(vget_high_s8(w8));
          float32x4_t wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16_lo)));
          float32x4_t wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16_lo)));
          float32x4_t wf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16_hi)));
          float32x4_t wf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16_hi)));

          v0a = vfmaq_f32(v0a, wf0, vld1q_f32(f0 + c));
          v0b = vfmaq_f32(v0b, wf1, vld1q_f32(f0 + c + 4));
          v0a = vfmaq_f32(v0a, wf2, vld1q_f32(f0 + c + 8));
          v0b = vfmaq_f32(v0b, wf3, vld1q_f32(f0 + c + 12));

          v1a = vfmaq_f32(v1a, wf0, vld1q_f32(f1 + c));
          v1b = vfmaq_f32(v1b, wf1, vld1q_f32(f1 + c + 4));
          v1a = vfmaq_f32(v1a, wf2, vld1q_f32(f1 + c + 8));
          v1b = vfmaq_f32(v1b, wf3, vld1q_f32(f1 + c + 12));

          v2a = vfmaq_f32(v2a, wf0, vld1q_f32(f2 + c));
          v2b = vfmaq_f32(v2b, wf1, vld1q_f32(f2 + c + 4));
          v2a = vfmaq_f32(v2a, wf2, vld1q_f32(f2 + c + 8));
          v2b = vfmaq_f32(v2b, wf3, vld1q_f32(f2 + c + 12));

          v3a = vfmaq_f32(v3a, wf0, vld1q_f32(f3 + c));
          v3b = vfmaq_f32(v3b, wf1, vld1q_f32(f3 + c + 4));
          v3a = vfmaq_f32(v3a, wf2, vld1q_f32(f3 + c + 8));
          v3b = vfmaq_f32(v3b, wf3, vld1q_f32(f3 + c + 12));
        }
        acc0 += vaddvq_f32(vaddq_f32(v0a, v0b));
        acc1 += vaddvq_f32(vaddq_f32(v1a, v1b));
        acc2 += vaddvq_f32(vaddq_f32(v2a, v2b));
        acc3 += vaddvq_f32(vaddq_f32(v3a, v3b));
#endif
        for (; c < in_f; ++c) {
          float wc = static_cast<float>(w[c]);
          acc0 += wc * f0[c];
          acc1 += wc * f1[c];
          acc2 += wc * f2[c];
          acc3 += wc * f3[c];
        }
        const float sc = fc_in.scales[r];
        const float bi = fc_in.bias[r];
        h[0][r] = acc0 * sc + bi;
        h[1][r] = acc1 * sc + bi;
        h[2][r] = acc2 * sc + bi;
        h[3][r] = acc3 * sc + bi;
      }

      for (int k = 0; k < 4; ++k) apply_ln_relu(h[k], ln_in, dim, nullptr);

      for (int b = 0; b < num_blocks; ++b) {
        const auto& blk = blocks[b];
        apply_linear_dense_4(h, blk.fc1, tmp1);
        for (int k = 0; k < 4; ++k) apply_ln_relu(tmp1[k], blk.ln1, dim, nullptr);
        apply_linear_dense_4(tmp1, blk.fc2, tmp2);
        for (int k = 0; k < 4; ++k) {
          apply_ln_relu(tmp2[k], blk.ln2, dim, h[k]);
          for (int i = 0; i < dim; ++i) h[k][i] = tmp2[k][i];
        }
      }

      alignas(16) float heads[4][512];
      apply_linear_dense_4(h, fc_head, heads);
      for (int k = 0; k < 4; ++k) {
        out[idx + k] = NNOutput{
            heads[k][0] * NN_VALUE_SCALE,
            sigmoid_f(heads[k][1]),
            sigmoid_f(heads[k][2]),
            heads[k][3],
        };
      }
    }

    for (; idx < count; ++idx) {
      out[idx] = forward(feats_flat + static_cast<size_t>(idx) * stride);
    }
  }

 private:
  static inline void apply_linear_dense_4(const float x[4][512], const QuantizedLinear& l,
                                          float out[4][512]) {
    const int out_f = l.out_features;
    const int in_f = l.in_features;
    const float* x0 = x[0];
    const float* x1 = x[1];
    const float* x2 = x[2];
    const float* x3 = x[3];
    for (int r = 0; r < out_f; ++r) {
      const int8_t* w = l.weights.data() + static_cast<size_t>(r) * in_f;
      int c = 0;
#ifdef __ARM_NEON
      float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
      float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
      float32x4_t v2a = vdupq_n_f32(0.0f), v2b = vdupq_n_f32(0.0f);
      float32x4_t v3a = vdupq_n_f32(0.0f), v3b = vdupq_n_f32(0.0f);
      for (; c + 16 <= in_f; c += 16) {
        int8x16_t w8 = vld1q_s8(w + c);
        int16x8_t w16_lo = vmovl_s8(vget_low_s8(w8));
        int16x8_t w16_hi = vmovl_s8(vget_high_s8(w8));
        float32x4_t wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16_lo)));
        float32x4_t wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16_lo)));
        float32x4_t wf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16_hi)));
        float32x4_t wf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16_hi)));

        v0a = vfmaq_f32(v0a, wf0, vld1q_f32(x0 + c));
        v0b = vfmaq_f32(v0b, wf1, vld1q_f32(x0 + c + 4));
        v0a = vfmaq_f32(v0a, wf2, vld1q_f32(x0 + c + 8));
        v0b = vfmaq_f32(v0b, wf3, vld1q_f32(x0 + c + 12));

        v1a = vfmaq_f32(v1a, wf0, vld1q_f32(x1 + c));
        v1b = vfmaq_f32(v1b, wf1, vld1q_f32(x1 + c + 4));
        v1a = vfmaq_f32(v1a, wf2, vld1q_f32(x1 + c + 8));
        v1b = vfmaq_f32(v1b, wf3, vld1q_f32(x1 + c + 12));

        v2a = vfmaq_f32(v2a, wf0, vld1q_f32(x2 + c));
        v2b = vfmaq_f32(v2b, wf1, vld1q_f32(x2 + c + 4));
        v2a = vfmaq_f32(v2a, wf2, vld1q_f32(x2 + c + 8));
        v2b = vfmaq_f32(v2b, wf3, vld1q_f32(x2 + c + 12));

        v3a = vfmaq_f32(v3a, wf0, vld1q_f32(x3 + c));
        v3b = vfmaq_f32(v3b, wf1, vld1q_f32(x3 + c + 4));
        v3a = vfmaq_f32(v3a, wf2, vld1q_f32(x3 + c + 8));
        v3b = vfmaq_f32(v3b, wf3, vld1q_f32(x3 + c + 12));
      }
      float acc0 = vaddvq_f32(vaddq_f32(v0a, v0b));
      float acc1 = vaddvq_f32(vaddq_f32(v1a, v1b));
      float acc2 = vaddvq_f32(vaddq_f32(v2a, v2b));
      float acc3 = vaddvq_f32(vaddq_f32(v3a, v3b));
#else
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#endif
      for (; c < in_f; ++c) {
        float wc = static_cast<float>(w[c]);
        acc0 += wc * x0[c];
        acc1 += wc * x1[c];
        acc2 += wc * x2[c];
        acc3 += wc * x3[c];
      }
      const float sc = l.scales[r];
      const float bi = l.bias[r];
      out[0][r] = acc0 * sc + bi;
      out[1][r] = acc1 * sc + bi;
      out[2][r] = acc2 * sc + bi;
      out[3][r] = acc3 * sc + bi;
    }
  }

  static inline void apply_linear_dense(const float* x, const QuantizedLinear& l, float* out) {
    const int out_f = l.out_features;
    const int in_f = l.in_features;
    for (int r = 0; r < out_f; ++r) {
      const int8_t* w = l.weights.data() + static_cast<size_t>(r) * in_f;
      int c = 0;
#ifdef __ARM_NEON
      float32x4_t acc0 = vdupq_n_f32(0.0f);
      float32x4_t acc1 = vdupq_n_f32(0.0f);
      float32x4_t acc2 = vdupq_n_f32(0.0f);
      float32x4_t acc3 = vdupq_n_f32(0.0f);
      for (; c + 16 <= in_f; c += 16) {
        int8x16_t w8 = vld1q_s8(w + c);
        int16x8_t w16_lo = vmovl_s8(vget_low_s8(w8));
        int16x8_t w16_hi = vmovl_s8(vget_high_s8(w8));
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16_lo))), vld1q_f32(x + c));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16_lo))), vld1q_f32(x + c + 4));
        acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16_hi))), vld1q_f32(x + c + 8));
        acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16_hi))), vld1q_f32(x + c + 12));
      }
      float acc = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#else
      float acc = 0.0f;
#endif
      for (; c < in_f; ++c) {
        acc += static_cast<float>(w[c]) * x[c];
      }
      out[r] = acc * l.scales[r] + l.bias[r];
    }
  }

  static inline void apply_ln_relu(float* vec, const LayerNormParams& ln, int dim, const float* res) {
    float mean = 0.0f;
    for (int i = 0; i < dim; ++i) mean += vec[i];
    mean /= static_cast<float>(dim);
    float var = 0.0f;
    for (int i = 0; i < dim; ++i) {
      float d = vec[i] - mean;
      var += d * d;
    }
    var /= static_cast<float>(dim);
    float inv_std = 1.0f / std::sqrt(var + 1e-5f);
    for (int i = 0; i < dim; ++i) {
      float v = (vec[i] - mean) * inv_std * ln.gamma[i] + ln.beta[i];
      if (res) v += res[i];
      vec[i] = v > 0.0f ? v : 0.0f;
    }
  }
};

} // namespace aofc
