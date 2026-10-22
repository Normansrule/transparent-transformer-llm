// The flagship's matrix multiplies for the browser (advanced 9), compiled to WebAssembly with 128-bit SIMD.
// Build:  bash tools/build_kernel.sh      (needs clang with the wasm32 target; writes docs/flagship_kernel.js)
//
// Integer dot products, as llama.cpp does on CPUs:
//   1. each input row x is turned into whole numbers: xq = round(x / sx), with sx = max|x| / 16383 (14 bits)
//   2. each output is an integer dot product of xq with that output's 8-bit weights,
//      8 multiply-adds per instruction (i32x4.dot_i16x8_s), summed in 32-bit integers
//   3. y = dot * sx * (the weight row's scale), plus the bias
// 14 bits, not 16, so a sum of 683 products of at most 127 x 16383 stays below 2^31 (no overflow).
// Weights are stored one output after another (nout rows of nin, padded to a multiple of 8), so each output's
// weights are contiguous; every group of 8 weights is loaded once and used for every token in the batch.
#include <stdint.h>
#include <wasm_simd128.h>

#define EXPORT(name) __attribute__((export_name(name)))
#define RMAX 16

static int16_t xq[RMAX * 1024];        // the batch's inputs as whole numbers (nin <= 1024, padded to 8)
static float sx[RMAX];                 // and their scales

static inline int32_t hsum(v128_t v) {
  return wasm_i32x4_extract_lane(v, 0) + wasm_i32x4_extract_lane(v, 1) + wasm_i32x4_extract_lane(v, 2) + wasm_i32x4_extract_lane(v, 3);
}
#define DOT(acc, w16, x) acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(w16, wasm_v128_load(x)))

static void tile1(const int16_t *x, int nin8, int nout, const int8_t *W, const float *scale, const float *bias, float *Y, const float *s) {
  for (int j = 0; j < nout; j++) {
    const int8_t *w = W + (long)j * nin8;
    v128_t a = wasm_i32x4_splat(0), b = wasm_i32x4_splat(0);
    int i = 0;
    for (; i + 16 <= nin8; i += 16) {                    // two independent sums, so the processor can overlap them
      DOT(a, wasm_i16x8_load8x8(w + i), x + i);
      DOT(b, wasm_i16x8_load8x8(w + i + 8), x + i + 8);
    }
    for (; i < nin8; i += 8) DOT(a, wasm_i16x8_load8x8(w + i), x + i);
    Y[j] = (float)hsum(wasm_i32x4_add(a, b)) * s[0] * scale[j] + (bias ? bias[j] : 0.0f);
  }
}

static void tile2(const int16_t *x, int nin8, int nout, const int8_t *W, const float *scale, const float *bias, float *Y, const float *s) {
  for (int j = 0; j < nout; j++) {
    const int8_t *w = W + (long)j * nin8;
    v128_t a0 = wasm_i32x4_splat(0), a1 = a0;
    for (int i = 0; i < nin8; i += 8) {
      v128_t w16 = wasm_i16x8_load8x8(w + i);            // 8 weights loaded once, used for 2 tokens
      DOT(a0, w16, x + i); DOT(a1, w16, x + nin8 + i);
    }
    float b = bias ? bias[j] : 0.0f;
    Y[j] = (float)hsum(a0) * s[0] * scale[j] + b;
    Y[nout + j] = (float)hsum(a1) * s[1] * scale[j] + b;
  }
}

static void tile4(const int16_t *x, int nin8, int nout, const int8_t *W, const float *scale, const float *bias, float *Y, const float *s) {
  for (int j = 0; j < nout; j++) {
    const int8_t *w = W + (long)j * nin8;
    v128_t a0 = wasm_i32x4_splat(0), a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < nin8; i += 8) {
      v128_t w16 = wasm_i16x8_load8x8(w + i);            // 8 weights loaded once, used for 4 tokens
      DOT(a0, w16, x + i); DOT(a1, w16, x + nin8 + i); DOT(a2, w16, x + 2 * nin8 + i); DOT(a3, w16, x + 3 * nin8 + i);
    }
    float b = bias ? bias[j] : 0.0f;
    Y[j] = (float)hsum(a0) * s[0] * scale[j] + b;
    Y[nout + j] = (float)hsum(a1) * s[1] * scale[j] + b;
    Y[2 * nout + j] = (float)hsum(a2) * s[2] * scale[j] + b;
    Y[3 * nout + j] = (float)hsum(a3) * s[3] * scale[j] + b;
  }
}

// Y[r, j] = sum_i X[r, i] W[j, i] * scale[j] + bias[j]   for r < R (<= 16), j < nout
EXPORT("matmul_q8")
void matmul_q8(const float *X, int R, int nin, int nin8, int nout, const int8_t *W, const float *scale,
               const float *bias, float *Y) {
  for (int r = 0; r < R; r++) {                         // 1. quantize the inputs
    float m = 0.0f;
    for (int i = 0; i < nin; i++) { float a = X[r * nin + i]; a = a < 0 ? -a : a; if (a > m) m = a; }
    float s = m > 0 ? m / 16383.0f : 1.0f, inv = 1.0f / s;
    sx[r] = s;
    for (int i = 0; i < nin8; i++) {
      float v = i < nin ? X[r * nin + i] * inv : 0.0f;
      xq[r * nin8 + i] = (int16_t)(v < 0 ? v - 0.5f : v + 0.5f);
    }
  }
  // 2. one integer dot product per output and token, in tiles of 4, 2 or 1 tokens, so every running sum stays in a
  //    register (a sum kept in an array indexed by the batch size would live in memory, about 3 times slower)
  int r = 0;
  for (; r + 4 <= R; r += 4) tile4(xq + r * nin8, nin8, nout, W, scale, bias, Y + r * nout, sx + r);
  for (; r + 2 <= R; r += 2) tile2(xq + r * nin8, nin8, nout, W, scale, bias, Y + r * nout, sx + r);
  for (; r < R; r++) tile1(xq + r * nin8, nin8, nout, W, scale, bias, Y + r * nout, sx + r);
}

// 32-bit float weights (the 4-bit file, unpacked on load), same layout: Y[r, j] = sum_i X[r, i] W[j, i] + bias[j].
// Same tiles; nin4 = nin rounded up to 4 (the padding holds zeros, and X is read only up to nin).
static inline float fsum(v128_t v) {
  return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) + wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
}
#define FMA(acc, w, x) acc = wasm_f32x4_add(acc, wasm_f32x4_mul(w, wasm_v128_load(x)))

static void ftile(int T, const float *X, int nin, int nin4, int nout, const float *W, const float *bias, float *Y) {
  int full = nin & ~3;
  for (int j = 0; j < nout; j++) {
    const float *w = W + (long)j * nin4;
    v128_t a0 = wasm_f32x4_splat(0.0f), a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < full; i += 4) {
      v128_t wv = wasm_v128_load(w + i);
      FMA(a0, wv, X + i);
      if (T > 1) FMA(a1, wv, X + nin + i);
      if (T > 2) { FMA(a2, wv, X + 2 * nin + i); FMA(a3, wv, X + 3 * nin + i); }
    }
    float b = bias ? bias[j] : 0.0f, s[4] = {fsum(a0), fsum(a1), fsum(a2), fsum(a3)};
    for (int r = 0; r < T; r++) {
      for (int i = full; i < nin; i++) s[r] += w[i] * X[r * nin + i];
      Y[r * nout + j] = s[r] + b;
    }
  }
}

EXPORT("matmul_f32")
void matmul_f32(const float *X, int R, int nin, int nin4, int nout, const float *W, const float *bias, float *Y) {
  int r = 0;
  for (; r + 4 <= R; r += 4) ftile(4, X + r * nin, nin, nin4, nout, W, bias, Y + r * nout);
  for (; r + 2 <= R; r += 2) ftile(2, X + r * nin, nin, nin4, nout, W, bias, Y + r * nout);
  for (; r < R; r++) ftile(1, X + r * nin, nin, nin4, nout, W, bias, Y + r * nout);
}

// ------------------------------------------------------------------ the rest of a step (v35)
// Attention over the cached keys and values, and the two gates that need exp: SwiGLU in every MLP and the
// recurrence's gates. JavaScript did these one number at a time; here 4 at a time, with exp computed by a
// polynomial (the classic Cephes recipe: e^x = 2^n * e^r with |r| <= ln2/2), accurate to about 1e-7.
static inline v128_t splat(float v) { return wasm_f32x4_splat(v); }

static inline v128_t vexp(v128_t x) {
  x = wasm_f32x4_max(wasm_f32x4_min(x, splat(88.0f)), splat(-87.0f));
  v128_t n = wasm_f32x4_nearest(wasm_f32x4_mul(x, splat(1.44269504088896341f)));       // n = round(x / ln 2)
  v128_t r = wasm_f32x4_sub(x, wasm_f32x4_mul(n, splat(0.693359375f)));                  // r = x - n ln 2, in two
  r = wasm_f32x4_sub(r, wasm_f32x4_mul(n, splat(-2.12194440e-4f)));                      // parts for precision
  v128_t p = splat(1.9875691500e-4f);
  p = wasm_f32x4_add(wasm_f32x4_mul(p, r), splat(1.3981999507e-3f));
  p = wasm_f32x4_add(wasm_f32x4_mul(p, r), splat(8.3334519073e-3f));
  p = wasm_f32x4_add(wasm_f32x4_mul(p, r), splat(4.1665795894e-2f));
  p = wasm_f32x4_add(wasm_f32x4_mul(p, r), splat(1.6666665459e-1f));
  p = wasm_f32x4_add(wasm_f32x4_mul(p, r), splat(5.0000001201e-1f));
  v128_t y = wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_mul(p, r), r), r), splat(1.0f));
  v128_t e = wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127)), 23);   // 2^n
  return wasm_f32x4_mul(y, e);
}
static inline v128_t vsig(v128_t x) {                    // 1 / (1 + e^-x)
  return wasm_f32x4_div(splat(1.0f), wasm_f32x4_add(splat(1.0f), vexp(wasm_f32x4_neg(x))));
}
static inline v128_t load_tail(const float *p, int n) {  // the last 1-3 numbers of a row, zeros after
  float t[4] = {0, 0, 0, 0};
  for (int i = 0; i < n; i++) t[i] = p[i];
  return wasm_v128_load(t);
}
static inline void store_tail(float *p, v128_t v, int n) {
  float t[4];
  wasm_v128_store(t, v);
  for (int i = 0; i < n; i++) p[i] = t[i];
}

EXPORT("swiglu")                                         // g = g * sigmoid(g) * u, in place (the MLP's gate)
void swiglu(float *g, const float *u, int n) {
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    v128_t x = wasm_v128_load(g + i);
    wasm_v128_store(g + i, wasm_f32x4_mul(wasm_f32x4_mul(x, vsig(x)), wasm_v128_load(u + i)));
  }
  if (i < n) {
    v128_t x = load_tail(g + i, n - i);
    store_tail(g + i, wasm_f32x4_mul(wasm_f32x4_mul(x, vsig(x)), load_tail(u + i, n - i)), n - i);
  }
}

EXPORT("mixgate")                                        // the recurrence: h = s(a) h + (1 - s(a)) v;  out = h * gp * s(gp)
void mixgate(float *h, const float *a, const float *v, const float *gp, float *out, int n) {
  for (int i = 0; i < n; i += 4) {                       // n = width, a multiple of 4
    v128_t s = vsig(wasm_v128_load(a + i)), hv = wasm_v128_load(h + i), g = wasm_v128_load(gp + i);
    hv = wasm_f32x4_add(wasm_f32x4_mul(s, hv), wasm_f32x4_mul(wasm_f32x4_sub(splat(1.0f), s), wasm_v128_load(v + i)));
    wasm_v128_store(h + i, hv);
    wasm_v128_store(out + i, wasm_f32x4_mul(wasm_f32x4_mul(hv, g), vsig(g)));
  }
}

EXPORT("attend")
// One query against T cached keys and values (rows of kvd numbers: H/G key-value heads of hd numbers each).
// Each of the H query heads uses key-value head h / G (grouped-query attention). w: scratch for T scores.
void attend(const float *q, const float *K, const float *V, int T, int H, int G, int hd, int kvd, float scale, float *out, float *w) {
  for (int h = 0; h < H; h++) {
    const float *qh = q + h * hd;
    int off = (h / G) * hd;
    float m = -3.0e38f;
    for (int t = 0; t < T; t++) {                        // scores: q . k, 4 numbers at a time (hd is a multiple of 4)
      const float *k = K + (long)t * kvd + off;
      v128_t s = splat(0.0f);
      for (int i = 0; i < hd; i += 4) s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(qh + i), wasm_v128_load(k + i)));
      float v = (wasm_f32x4_extract_lane(s, 0) + wasm_f32x4_extract_lane(s, 1) + wasm_f32x4_extract_lane(s, 2) + wasm_f32x4_extract_lane(s, 3)) * scale;
      w[t] = v;
      if (v > m) m = v;
    }
    float z = 0;                                         // softmax: exp(score - max), 4 at a time
    int t = 0;
    for (; t + 4 <= T; t += 4) {
      v128_t e = vexp(wasm_f32x4_sub(wasm_v128_load(w + t), splat(m)));
      wasm_v128_store(w + t, e);
      z += wasm_f32x4_extract_lane(e, 0) + wasm_f32x4_extract_lane(e, 1) + wasm_f32x4_extract_lane(e, 2) + wasm_f32x4_extract_lane(e, 3);
    }
    if (t < T) {
      v128_t e = vexp(wasm_f32x4_sub(load_tail(w + t, T - t), splat(m)));
      store_tail(w + t, e, T - t);
      for (int j = 0; j < T - t; j++) z += w[t + j];
    }
    float *o = out + h * hd;
    for (int i = 0; i < hd; i += 4) wasm_v128_store(o + i, splat(0.0f));
    for (int t2 = 0; t2 < T; t2++) {                     // out = sum over t of (weight / z) v_t
      v128_t a = splat(w[t2] / z);
      const float *vv = V + (long)t2 * kvd + off;
      for (int i = 0; i < hd; i += 4) wasm_v128_store(o + i, wasm_f32x4_add(wasm_v128_load(o + i), wasm_f32x4_mul(a, wasm_v128_load(vv + i))));
    }
  }
}

EXPORT("lora_q8")
// Apply a LoRA add-on to one 8-bit matrix, in place: W = q * s + scale * A @ B (nin x nout, one scale per column),
// then round to 8 bits again with a fresh scale per column. F: scratch for nin * nout floats.
void lora_q8(int8_t *q, float *s, const float *A, const float *B, float *F, int nin, int nout, int r, float scale) {
  int j4 = nout & ~3;
  for (int i = 0; i < nin; i++) {
    float *f = F + (long)i * nout;
    const int8_t *qi = q + (long)i * nout;
    for (int j = 0; j < nout; j++) f[j] = (float)qi[j] * s[j];
    for (int k = 0; k < r; k++) {                        // f += scale * A[i, k] * B[k, :], 4 columns at a time
      float a = scale * A[i * r + k];
      const float *b = B + (long)k * nout;
      v128_t av = splat(a);
      int j = 0;
      for (; j < j4; j += 4) wasm_v128_store(f + j, wasm_f32x4_add(wasm_v128_load(f + j), wasm_f32x4_mul(av, wasm_v128_load(b + j))));
      for (; j < nout; j++) f[j] += a * b[j];
    }
  }
  for (int j = 0; j < nout; j++) {                       // a fresh scale per column: max |w| / 127
    float m = 0;
    for (int i = 0; i < nin; i++) { float v = F[(long)i * nout + j]; if (v < 0) v = -v; if (v > m) m = v; }
    s[j] = m > 0 ? m / 127.0f : 1.0f;
  }
  for (int i = 0; i < nin; i++)
    for (int j = 0; j < nout; j++) {
      float v = __builtin_rintf(F[(long)i * nout + j] / s[j]);     // round half to even, as NumPy does
      q[(long)i * nout + j] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
    }
}
