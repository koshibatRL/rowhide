#include <metal_stdlib>
using namespace metal;

// The kernels of a step that writes one token. Each is a stage: the GPU does not begin the next one
// before the last thread of this one is done, which costs about 1 to 2 us. So a stage does as much
// as it can while the values lie in registers: the residual sum and a part of the next norm, too.
//
// Three habits come from measurements on an M2 Pro, see
// https://github.com/koshibatRL/dram-per-token/blob/main/docs/report.md:
//   - A thread waits about 0.5 us for a load, whether it is one or many, so the loads come first.
//   - A thread takes 32 weights of each row at a time. With 64, the registers overflow.
//   - Integers below 1024 are used as halves without a conversion, see small_halves.
//
// RMS norm: a vector r that is ready for a norm with the weights g is stored as r, then r*g, then
// sums of r*r for every four numbers. Products are linear, so the next stage multiplies the
// results with 1/rms instead.

constant short nsg [[function_constant(AS_NSG)]];
constant bool norm [[function_constant(AS_NORM)]];
constant bool add [[function_constant(AS_ADD)]];
constant bool ready [[function_constant(AS_READY)]];
constant int width [[function_constant(AS_WIDTH)]];
constant bool gated [[function_constant(AS_GATE)]];
constant bool qk_norm [[function_constant(AS_QK)]];
constant int n_chosen [[function_constant(AS_CHOSEN)]];
constant bool neighbors [[function_constant(AS_NEIGHBORS)]];

// The two numbers of a head with D numbers that a position turns together
template <int D>
ushort2 pair_of(short n) { return neighbors ? ushort2(2*n, 2*n + 1) : ushort2(n, n + D/2); }

#define UNROLL _Pragma("clang loop unroll(full)") for

// ---------------------------------------------------------------------------------------- formats
// The layout of the blocks is that of ggml (MIT, https://github.com/ggml-org/llama.cpp).

struct BlockQ4K {
  half d, dmin;
  uchar scales[12];
  uchar q[128];
};

struct BlockQ6K {
  uchar low[128];
  uchar high[64];
  char scales[16];
  half d;
};

// Two integers below 1024 in the halves of a word. A half without exponent bits is a multiple of
// 2^-24, and GPUs from Apple keep such values, so no conversion is needed.
#define SMALL 0x1p24f
static inline half2 small_halves(uint bits) { return as_type<half2>(bits); }

// A piece is 32 weights in each of nr rows, which one thread multiplies: part += weight*(row, y).
struct Q4K {
  template <int nr>
  static void piece(device const char *w, long stride, int i, device const float4 *y, float weight,
                    thread float *part) {
    const int ib = i/8;
    const short iq = i%8, is = iq/2;
    device const float4 *yb = y + 64*ib + 16*is + 4*(iq%2);
    float4 yl[4], yh[4];
    float4 sl = 0, sh = 0;
    UNROLL (short k = 0; k < 4; k++) {
      yl[k] = yb[k], sl += yl[k];
      yh[k] = yb[k + 8], sh += yh[k];
    }
    const float2 sums = float2(sl[0] + sl[1] + sl[2] + sl[3], sh[0] + sh[1] + sh[2] + sh[3]);
    device const uint4 *block = (device const uint4 *)((device const BlockQ4K *)w + ib);
    UNROLL (short row = 0; row < nr; row++) {
      const uint4 head = block[0], q = block[1 + iq];
      float low = 0, high = 0;
      UNROLL (short k = 0; k < 4; k++) {
        const uint r = q[k] >> 8;
        const half2 l0 = small_halves(q[k] & 0x000F000Fu), l1 = small_halves(r & 0x000F000Fu);
        const half2 h0 = small_halves(q[k] & 0x00F000F0u), h1 = small_halves(r & 0x00F000F0u);
        low = fma(yl[k][0], (float)l0[0], low), low = fma(yl[k][1], (float)l1[0], low);
        low = fma(yl[k][2], (float)l0[1], low), low = fma(yl[k][3], (float)l1[1], low);
        high = fma(yh[k][0], (float)h0[0], high), high = fma(yh[k][1], (float)h1[0], high);
        high = fma(yh[k][2], (float)h0[1], high), high = fma(yh[k][3], (float)h1[1], high);
      }
      const half2 d = as_type<half2>(head[0]);
      const uint sc = is < 2 ? head[1] & 0x3f3f3f3fu
                             : (head[3] & 0x0f0f0f0fu) | ((head[1] >> 2) & 0x30303030u);
      const uint mc = is < 2 ? head[2] & 0x3f3f3f3fu
                             : ((head[3] >> 4) & 0x0f0f0f0fu) | ((head[2] >> 2) & 0x30303030u);
      const float2 scale = float2(as_type<uchar4>(sc >> 16*(is%2)).xy)*d[0];
      const float2 least = float2(as_type<uchar4>(mc >> 16*(is%2)).xy)*d[1];
      part[row] += weight*(dot(scale, float2(SMALL*low, SMALL/16*high)) - dot(least, sums));
      block = (device const uint4 *)((device const char *)block + stride);
    }
  }

  static float weight(device const char *w, int i) {
    device const BlockQ4K &b = ((device const BlockQ4K *)w)[i/256];
    const short j = i%256, half_ = (j%64)/32, k = j/64*2 + half_;
    const uchar both = b.q[j/64*32 + j%32];
    const uchar sc = k < 4 ? b.scales[k] & 63 : (b.scales[k + 4] & 15) | (b.scales[k - 4] >> 6 << 4);
    const uchar mc = k < 4 ? b.scales[k + 4] & 63 : (b.scales[k + 4] >> 4) | (b.scales[k] >> 6 << 4);
    return (float)b.d*sc*(half_ ? both >> 4 : both & 15) - (float)b.dmin*mc;
  }
};

struct Q6K {
  // Two weights of part j = 0..3 of a block as small halves: q for j < 2, else 16*q.
  static half2 two(uint l0, uint l1, uint h, short j, bool second) {
    const uint l = second ? (j%2 == 0 ? l0 : l1) >> 8 : (j%2 == 0 ? l0 : l1);
    const uint u = second ? (j%2 == 0 ? h >> 4 : h >> 6) : (j%2 == 0 ? h << 4 : h << 2);
    return small_halves(j < 2 ? (l & 0x000F000Fu) | (u & 0x00300030u)
                              : (l & 0x00F000F0u) | (u & 0x03000300u));
  }

  template <int nr>
  static void piece(device const char *w, long stride, int i, device const float4 *y, float weight,
                    thread float *part) {
    const int ib = i/8;
    const short ih = (i%8)/4, il = (i%8)%4;
    device const float4 *yb = y + 64*ib + 32*ih + 2*il;
    float4 ya[4], yc[4];
    float4 sums = 0;
    UNROLL (short k = 0; k < 4; k++) {
      ya[k] = yb[8*k], yc[k] = yb[8*k + 1];
      const float4 t = ya[k] + yc[k];
      sums[k] = t[0] + t[1] + t[2] + t[3];
    }
    device const BlockQ6K *block = (device const BlockQ6K *)w + ib;
    UNROLL (short row = 0; row < nr; row++) {
      const uint2 l0 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(block->low + 64*ih + 8*il)));
      const uint2 l1 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(block->low + 64*ih + 8*il + 32)));
      const uint2 h = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(block->high + 32*ih + 8*il)));
      const ushort4 sc = ushort4(*(device const packed_ushort4 *)(block->scales + 8*ih)) >> (8*(il/2));
      float4 products = 0;
      UNROLL (short k = 0; k < 2; k++) {
        thread const float4 *yk = k == 0 ? ya : yc;
        UNROLL (short j = 0; j < 4; j++) {
          const half2 a = two(l0[k], l1[k], h[k], j, false), b = two(l0[k], l1[k], h[k], j, true);
          products[j] += dot(yk[j], float4(a[0], b[0], a[1], b[1]));
        }
      }
      const float4 scale = float4(as_type<char2>(sc[0])[0], as_type<char2>(sc[1])[0],
                                  as_type<char2>(sc[2])[0], as_type<char2>(sc[3])[0]);
      part[row] += weight*block->d*dot(scale, SMALL*products*float4(1, 1, 0x1p-4f, 0x1p-4f) - 32*sums);
      block = (device const BlockQ6K *)((device const char *)block + stride);
    }
  }

  static float weight(device const char *w, int i) {
    device const BlockQ6K &b = ((device const BlockQ6K *)w)[i/256];
    const short j = i%256, g = j/128, part = (j%128)/32, k = j%32;
    const uchar low = b.low[64*g + 32*(part%2) + k], high = b.high[32*g + k] >> (2*part) & 3;
    return (float)b.d*b.scales[j/16]*(((part < 2 ? low & 15 : low >> 4) | high << 4) - 32);
  }
};

// F32 comes 32 at a time; only the routers of the experts use it.
struct F32 {
  template <int nr>
  static void piece(device const char *w, long stride, int i, device const float4 *y, float weight,
                    thread float *part) {
    float4 yk[8];
    UNROLL (short k = 0; k < 8; k++) yk[k] = y[8*i + k];
    UNROLL (short row = 0; row < nr; row++) {
      device const float4 *x = (device const float4 *)(w + row*stride) + 8*i;
      float4 xk[8];
      float sum = 0;
      UNROLL (short k = 0; k < 8; k++) xk[k] = x[k];
      UNROLL (short k = 0; k < 8; k++) sum += dot(yk[k], xk[k]);
      part[row] += weight*sum;
    }
  }
};

// ------------------------------------------------------------------------------------- shared parts

// What a simdgroup knows after its lanes have worked on nr rows each.
template <int nr, int lanes>
static void gather(ushort lane, float scale, thread const float *part, thread float *sums) {
  const short mine = lane/(32/lanes);
  for (short l = 0; l < lanes; l++) {
    UNROLL (short row = 0; row < nr; row++) {
      sums[l*nr + row] = scale*simd_sum(l == mine ? part[row] : 0.0f);
    }
  }
}

// x points to r*g of a vector that is ready for a norm.
static float norm_scale(device const float *x, float eps, ushort lane) {
  if (!norm) return 1;
  const int n4 = width/16;
  device const float4 *p = (device const float4 *)(x + width);
  float4 v[16];
  UNROLL (int i = 0; i < (n4 + 31)/32; i++) v[i] = p[min(32*i + lane, n4 - 1)];
  float4 s = 0;
  UNROLL (int i = 0; i < (n4 + 31)/32; i++) s += 32*i + lane < n4 ? v[i] : 0.0f;
  return 1/sqrt(simd_sum(s[0] + s[1] + s[2] + s[3])/width + eps);
}

static void store(int rows, int first, short nr, thread const float *sums, device const float *r,
                  device const float *g, device float *to, ushort lane) {
  if (lane != 0) return;
  float squares = 0;
  for (short i = 0; i < nr; i++) {
    const float v = add ? r[first + i] + sums[i] : sums[i];
    to[first + i] = v;
    if (ready) {
      to[rows + first + i] = v*g[first + i];
      squares += v*v;
    }
  }
  if (!ready) return;
  to[2*rows + first/4] = squares;
  for (short i = 1; i < nr/4; i++) to[2*rows + first/4 + i] = 0;
}

// ------------------------------------------------------------------------------------------ stages

// The row of a token in the table of embeddings, ready for a norm.
template <typename M>
kernel void embed(constant Product &args [[buffer(0)]], device const char *w [[buffer(1)]],
                  device const int *token [[buffer(2)]], device const float *g [[buffer(3)]],
                  device float *to [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  device const char *row = w + (long)token[0]*args.row_bytes;
  float4 v;
  UNROLL (short k = 0; k < 4; k++) v[k] = M::weight(row, 4*i + k);
  ((device float4 *)to)[i] = v;
  ((device float4 *)(to + args.width))[i] = v*((device const float4 *)g)[i];
  to[2*args.width + i] = dot(v, v);
}
template [[host_name("embed_q4k")]] kernel decltype(embed<Q4K>) embed<Q4K>;
template [[host_name("embed_q6k")]] kernel decltype(embed<Q6K>) embed<Q6K>;

// w*x, or r + w*x
template <typename M, int nr, int lanes>
kernel void product(constant Product &args [[buffer(0)]], device const char *w [[buffer(1)]],
                    device const float *x [[buffer(2)]], device const float *r [[buffer(3)]],
                    device const float *g [[buffer(4)]], device float *to [[buffer(5)]],
                    uint group [[threadgroup_position_in_grid]],
                    ushort lane [[thread_index_in_simdgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]]) {
  const int first = (group*nsg + sg)*nr*lanes, row = first + lane/(32/lanes)*nr;
  if (first >= args.rows) return;
  float part[nr] = {0}, sums[nr*lanes] = {0};
  for (int i = lane%(32/lanes); i < width/32; i += 32/lanes) {
    M::template piece<nr>(w + (long)row*args.row_bytes, args.row_bytes, i, (device const float4 *)x, 1,
                          part);
  }
  gather<nr, lanes>(lane, norm_scale(x, args.eps, lane), part, sums);
  store(args.rows, first, nr*lanes, sums, r, g, to, lane);
}
template [[host_name("product_q4k")]] kernel decltype(product<Q4K, 2, 4>) product<Q4K, 2, 4>;
template [[host_name("product_q6k")]] kernel decltype(product<Q6K, 2, 4>) product<Q6K, 2, 4>;
template [[host_name("product_f32")]] kernel decltype(product<F32, 1, 1>) product<F32, 1, 1>;

// Which experts take part, from the scores that the router gave them. For one token or more.
kernel void pick(constant Pick &args [[buffer(0)]], device const float *scores [[buffer(1)]],
                 device const float *bias [[buffer(2)]], device const packed_uint3 *places [[buffer(3)]],
                 device Chosen *chosen [[buffer(4)]], device int *ids [[buffer(5)]],
                 uint token [[threadgroup_position_in_grid]],
                 ushort lane [[thread_index_in_simdgroup]]) {
  scores += token*args.experts, chosen += token*MOST_CHOSEN, ids += token*MOST_CHOSEN;
  enum { N = MOST_EXPERTS/32 };
  float p[N], left[N];
  uint3 place[N];
  const short n = (args.experts + 31)/32;
  UNROLL (short i = 0; i < N; i++) {
    const int e = min(32*i + lane, args.experts - 1);
    p[i] = i < n ? scores[e] : 0.0f;
    left[i] = i < n ? bias[e] : 0.0f;
    place[i] = i < n ? uint3(places[e]) : 0;
  }
  const uint3 always = args.shared ? uint3(places[args.experts]) : 0;
  UNROLL (short i = 0; i < N; i++) {
    const bool there = 32*i + lane < args.experts;
    left[i] = !there ? NEVER : args.softmax ? p[i] : left[i] + 1/(1 + exp(-p[i]));
  }
  if (args.softmax) {  // without the sum over all experts, as the weights are divided by theirs
    float top = left[0];
    UNROLL (short i = 1; i < N; i++) top = max(top, left[i]);
    top = simd_max(top);
    UNROLL (short i = 0; i < N; i++) p[i] = exp(p[i] - top);
  } else {
    UNROLL (short i = 0; i < N; i++) p[i] = 1/(1 + exp(-p[i]));
  }
  uint3 found[MOST_CHOSEN];
  float weight[MOST_CHOSEN];
  int id[MOST_CHOSEN];
  float sum = 0;
  for (short c = 0; c < args.chosen; c++) {
    float best = NEVER;
    short at = 0;
    UNROLL (short i = 0; i < N; i++) {
      at = left[i] > best ? i : at;
      best = max(best, left[i]);
    }
    const float top = simd_max(best);
    const ushort who = simd_min(best == top ? lane : ushort(99));
    const bool mine = lane == who;
    found[c] = simd_max(mine ? place[at] : uint3(0));
    weight[c] = simd_max(mine ? p[at] : 0.0f);
    id[c] = simd_max(mine ? 32*at + lane : 0);
    sum += weight[c];
    UNROLL (short i = 0; i < N; i++) left[i] = mine && i == at ? NEVER : left[i];
  }
  if (lane != 0) return;
  const float scale = args.scale/max(sum, 6.103515625e-5f);  // the same floor as in llama.cpp
  for (short c = 0; c < args.chosen; c++) {
    chosen[c] = {found[c].x, found[c].y, found[c].z, weight[c]*scale};
    ids[c] = id[c];
  }
  if (args.shared) chosen[args.chosen] = {always.x, always.y, always.z, 1.0f};
}

// A kernel cannot reach all weights from one start if there are too many, see Memory in gpu.h.
static device const char *weights_at(device const char *w, device const char *w2, uint second, uint place) {
  return place < second ? w + (long)place*UNIT : w2 + (long)(place - second)*UNIT;
}

// The first half of the experts: SiLU(gate*x) * (up*x)
template <typename M, int nr, int lanes>
kernel void glu(constant Product &args [[buffer(0)]], device const char *w [[buffer(1)]],
                device const float *x [[buffer(2)]], device const Chosen *chosen [[buffer(3)]],
                device float *to [[buffer(4)]], device const char *w2 [[buffer(5)]],
                uint2 group [[threadgroup_position_in_grid]],
                ushort lane [[thread_index_in_simdgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]]) {
  const int first = (group.x*nsg + sg)*nr*lanes, row = first + lane/(32/lanes)*nr;
  if (first >= args.rows) return;
  const uint2 at = *(device const packed_uint2 *)(chosen + group.y);
  device const char *gate = weights_at(w, w2, args.second, at.x) + (long)row*args.row_bytes;
  device const char *up = weights_at(w, w2, args.second, at.y) + (long)row*args.row_bytes;
  float part[2][nr] = {{0}}, sums[2][nr*lanes] = {{0}};
  for (int i = lane%(32/lanes); i < width/32; i += 32/lanes) {
    M::template piece<nr>(gate, args.row_bytes, i, (device const float4 *)x, 1, part[0]);
    M::template piece<nr>(up, args.row_bytes, i, (device const float4 *)x, 1, part[1]);
  }
  const float scale = norm_scale(x, args.eps, lane);
  gather<nr, lanes>(lane, scale, part[0], sums[0]);
  gather<nr, lanes>(lane, scale, part[1], sums[1]);
  if (lane != 0) return;
  UNROLL (short i = 0; i < nr*lanes; i++) {
    to[group.y*args.rows + first + i] = sums[0][i]/(1 + exp(-sums[0][i]))*sums[1][i];
  }
}
template [[host_name("glu_q4k")]] kernel decltype(glu<Q4K, 1, 4>) glu<Q4K, 1, 4>;
template [[host_name("glu_q6k")]] kernel decltype(glu<Q6K, 1, 4>) glu<Q6K, 1, 4>;

// The second half: r + the sum over the experts of weight*(down*h)
template <typename M, int nr, int lanes>
kernel void mix(constant Product &args [[buffer(0)]], device const char *w [[buffer(1)]],
                device const float *h [[buffer(2)]], device const float *r [[buffer(3)]],
                device const float *g [[buffer(4)]], device float *to [[buffer(5)]],
                device const Chosen *chosen [[buffer(6)]], device const char *w2 [[buffer(7)]],
                uint group [[threadgroup_position_in_grid]],
                ushort lane [[thread_index_in_simdgroup]],
                ushort sg [[simdgroup_index_in_threadgroup]]) {
  const int first = (group*nsg + sg)*nr*lanes, row = first + lane/(32/lanes)*nr;
  if (first >= args.rows) return;
  float part[nr] = {0}, sums[nr*lanes] = {0};
  const int n = width/32;
  for (int i = lane%(32/lanes); i < n_chosen*n; i += 32/lanes) {  // the threads share all pieces
    const int e = i/n;
    M::template piece<nr>(weights_at(w, w2, args.second, chosen[e].down) + (long)row*args.row_bytes,
                          args.row_bytes, i%n, (device const float4 *)(h + e*width), chosen[e].weight, part);
  }
  gather<nr, lanes>(lane, 1, part, sums);
  store(args.rows, first, nr*lanes, sums, r, g, to, lane);
}
template [[host_name("mix_q4k")]] kernel decltype(mix<Q4K, 2, 4>) mix<Q4K, 2, 4>;
template [[host_name("mix_q6k")]] kernel decltype(mix<Q6K, 2, 4>) mix<Q6K, 2, 4>;

// The first matrix of a short convolution, w*x = b, c and x, and the convolution itself. It needs
// b*x of the last two tokens, but keeps more of them, so that the model can go back a little.
static inline int kept_at(int position, int width) { return kept_row(position)*width; }

template <typename M, int nr, int lanes>
kernel void convolve(constant Convolve &args [[buffer(0)]], device const char *w [[buffer(1)]],
                     device const float *x [[buffer(2)]], device float *kept [[buffer(3)]],
                     device const packed_float3 *taps [[buffer(4)]], device float *to [[buffer(5)]],
                     uint group [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]]) {
  const int n = args.rows/3;
  const int first = (group*nsg + sg)*nr*lanes, row = first + lane/(32/lanes)*nr;
  if (first >= n) return;
  float part[3][nr] = {{0}}, sums[3][nr*lanes] = {{0}};
  for (int i = lane%(32/lanes); i < width/32; i += 32/lanes) {
    UNROLL (short k = 0; k < 3; k++) {
      M::template piece<nr>(w + (long)(k*n + row)*args.row_bytes, args.row_bytes, i,
                            (device const float4 *)x, 1, part[k]);
    }
  }
  const float scale = norm_scale(x, args.eps, lane);
  UNROLL (short k = 0; k < 3; k++) gather<nr, lanes>(lane, scale, part[k], sums[k]);
  if (lane >= nr*lanes) return;
  const int j = first + lane;
  const float now = sums[0][lane]*sums[2][lane];
  const float2 s = float2(kept[kept_at(args.at - 2, n) + j], kept[kept_at(args.at - 1, n) + j]);
  const float3 t = taps[j];
  to[j] = sums[1][lane]*(s[0]*t[0] + s[1]*t[1] + now*t[2]);
  kept[kept_at(args.at, n) + j] = now;
}
template [[host_name("convolve_q4k")]] kernel decltype(convolve<Q4K, 1, 4>) convolve<Q4K, 1, 4>;
template [[host_name("convolve_q6k")]] kernel decltype(convolve<Q6K, 1, 4>) convolve<Q6K, 1, 4>;

// Attention, from the products with the matrices of the query, key and value to the input of the
// output matrix. A threadgroup does two queries that use the same key, its simdgroups divide the
// rows of the cache, and a thread has the same few numbers of each row. It puts the new key and
// value into the cache on the way, so that no other stage has to wait for them.
template <typename F, typename H, int D>
kernel void attend(constant Attend &args [[buffer(0)]], device const float *q [[buffer(1)]],
                   device const float *k [[buffer(2)]], device const float *v [[buffer(3)]],
                   device half *keys [[buffer(4)]], device half *values [[buffer(5)]],
                   device const float *gq [[buffer(6)]],  // weights of the norm, or the gate
                   device const float *gk [[buffer(7)]], device float *to [[buffer(8)]],
                   device const float2 *turns [[buffer(9)]],  // cosines and sines for each position
                   threadgroup float *shared [[threadgroup(0)]],
                   uint group [[threadgroup_position_in_grid]],
                   ushort lane [[thread_index_in_simdgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]]) {
  enum { NQ = 2, NR = 3 };  // queries, and rows that a simdgroup loads at once
  const int head = NQ*group, first = head/args.shared_by*D;
  threadgroup F *tq = (threadgroup F *)shared;  // the queries, then the new key and value
  threadgroup float *tm = shared + (NQ + 2)*D;
  threadgroup F *ta = (threadgroup F *)(tm + 2*NQ*nsg);
  const int rows = args.at + 1;
  int j0 = sg*NR;

  // the first simdgroups turn one vector each: a query, the key or the value
  const short which = min((int)sg, NQ + 1);
  device const float *x = which < NQ ? q + (head + which)*D : which == NQ ? k + first : v + first;
  device const float *g = which < NQ ? gq : gk;
  float2 y[2], w[2];
  UNROLL (short j = 0; j < D/64; j++) {
    const ushort2 n = pair_of<D>(lane + 32*j);
    y[j] = float2(x[n[0]], x[n[1]]);
    w[j] = qk_norm ? float2(g[n[0]], g[n[1]]) : 1.0f;
  }
  const F gate = gated ? ((device const F *)(gq + (head + min((int)sg, NQ - 1))*D))[lane] : F(0);
  H kk[NR], vv[NR];
  UNROLL (short r = 0; r < NR; r++) {
    const int j = min(j0 + r, args.at);
    kk[r] = ((device const H *)(keys + j*args.row + first))[lane];
    vv[r] = ((device const H *)(values + j*args.row + first))[lane];
  }

  float squares = 0;
  UNROLL (short j = 0; j < D/64; j++) squares += dot(y[j], y[j]);
  const float scale = qk_norm ? 1/sqrt(simd_sum(squares)/D + args.eps) : 1.0f;
  UNROLL (short j = 0; j < D/64; j++) {
    const short n = lane + 32*j;
    if (which <= NQ) {
      y[j] *= scale*w[j]*(which < NQ ? args.scale : 1.0f);
      const float2 t = turns[args.at*(D/2) + n];
      y[j] = float2(y[j][0]*t[0] - y[j][1]*t[1], y[j][0]*t[1] + y[j][1]*t[0]);
    }
    const ushort2 p = pair_of<D>(n);
    if (sg < NQ + 2) shared[which*D + p[0]] = y[j][0], shared[which*D + p[1]] = y[j][1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  F qq[NQ];
  UNROLL (short i = 0; i < NQ; i++) qq[i] = tq[32*i + lane];
  const H new_k = H(tq[32*NQ + lane]), new_v = H(tq[32*(NQ + 1) + lane]);
  if (head%args.shared_by == 0 && sg == 0) {
    ((device H *)(keys + args.at*args.row + first))[lane] = new_k;
    ((device H *)(values + args.at*args.row + first))[lane] = new_v;
  }
  float2 most = NEVER, total = 0;
  F sum[NQ] = {F(0), F(0)};
  while (j0 < rows) {
    float2 s[NR], top = most;
    UNROLL (short r = 0; r < NR; r++) {
      const F key = F(j0 + r >= args.at ? new_k : kk[r]);
      s[r] = simd_sum(float2(dot(qq[0], key), dot(qq[1], key)));
      s[r] = j0 + r <= args.at ? s[r] : float2(NEVER);
      top = max(top, s[r]);
    }
    const float2 keep = exp(most - top);
    total *= keep;
    UNROLL (short i = 0; i < NQ; i++) sum[i] *= keep[i];
    UNROLL (short r = 0; r < NR; r++) {
      // the old numbers of rows that are still to come may be infinite, and 0 times that is none
      const F value = F(j0 + r >= args.at ? new_v : vv[r]);
      const float2 e = exp(s[r] - top);
      total += e;
      UNROLL (short i = 0; i < NQ; i++) sum[i] += e[i]*value;
    }
    most = top;
    j0 += nsg*NR;
    if (j0 < rows) {
      UNROLL (short r = 0; r < NR; r++) {
        const int j = min(j0 + r, args.at);
        kk[r] = ((device const H *)(keys + j*args.row + first))[lane];
        vv[r] = ((device const H *)(values + j*args.row + first))[lane];
      }
    }
  }
  UNROLL (short i = 0; i < NQ; i++) {
    if (lane == 0) tm[2*sg*NQ + i] = most[i], tm[(2*sg + 1)*NQ + i] = total[i];
    ta[(NQ*sg + i)*32 + lane] = sum[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= NQ) return;
  float top = NEVER;
  for (short i = 0; i < nsg; i++) top = max(top, tm[2*i*NQ + sg]);
  float all = 0;
  F t = 0;
  for (short i = 0; i < nsg; i++) {
    const float e = exp(tm[2*i*NQ + sg] - top);
    all += e*tm[(2*i + 1)*NQ + sg];
    t += e*ta[(NQ*i + sg)*32 + lane];
  }
  t /= all;
  if (gated) t *= 1/(1 + exp(-gate));
  ((device F *)(to + (head + sg)*D))[lane] = t;
}
template [[host_name("attend_64")]] kernel decltype(attend<float2, half2, 64>) attend<float2, half2, 64>;
template [[host_name("attend_128")]] kernel decltype(attend<float4, half4, 128>) attend<float4, half4, 128>;

// Does nothing of use, but keeps the GPU from slowing down, see Gpu::keep_awake.
kernel void turn_over(constant int &turns [[buffer(0)]], device uint *to [[buffer(1)]]) {
  uint x = 1;
  for (int i = 0; i < turns; i++) x = x*1664525u + 1013904223u;
  to[0] = x;  // or else the compiler would leave out the loop
}

// The most likely token: first the best of each part, then the best of those.
#define PART 4096
kernel void best_of_part(constant int &words [[buffer(0)]], device const float *scores [[buffer(1)]],
                         device Best *to [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  float best = -INFINITY;
  int at = 0;
  for (int i = group*PART + lane; i < min((int)(group + 1)*PART, words); i += 32) {
    at = scores[i] > best ? i : at;
    best = max(best, scores[i]);
  }
  const float top = simd_max(best);
  const int who = simd_min(best == top ? at : INT_MAX);
  if (lane == 0) to[group] = {top, who};
}

kernel void best_of_all(constant int &parts [[buffer(0)]], device const Best *from [[buffer(1)]],
                        device int *token [[buffer(2)]], ushort lane [[thread_index_in_simdgroup]]) {
  float best = -INFINITY;
  int at = 0;
  for (int i = lane; i < parts; i += 32) {
    at = from[i].score > best ? from[i].token : at;
    best = max(best, from[i].score);
  }
  const float top = simd_max(best);
  const int who = simd_min(best == top ? at : INT_MAX);
  if (lane == 0) token[0] = who;
}

// A token drawn by its probability, exp(score/temperature) divided by the sum over all: the one with
// the largest score/temperature + noise, if the noise has a Gumbel distribution. So there is nothing
// to sort or to add up. For this, best_of_part and best_of_all come before, to find the best score,
// and best_of_all again afterwards.

// Philox 4x32 with 10 rounds (Salmon et al. 2011): random bits for a place, without any state
static inline uint4 random_bits(uint4 c, uint2 key) {
  UNROLL (short i = 0; i < 10; i++) {
    const uint m0 = 0xD2511F53u, m1 = 0xCD9E8D57u;
    c = uint4(mulhi(m1, c[2]) ^ c[1] ^ key[0], m1*c[2], mulhi(m0, c[0]) ^ c[3] ^ key[1], m0*c[0]);
    key += uint2(0x9E3779B9u, 0xBB67AE85u);
  }
  return c;
}

kernel void draw_of_part(constant Draw &args [[buffer(0)]], device const float *scores [[buffer(1)]],
                         device const int *best_token [[buffer(2)]], device Best *to [[buffer(3)]],
                         uint group [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  const float top = scores[best_token[0]];
  const uint2 key = uint2(args.seed[0], args.seed[1]);
  float best = -INFINITY;
  int at = 0;
  for (int i = group*PART + 4*lane; i < min((int)(group + 1)*PART, args.words); i += 128) {
    const uint4 bits = random_bits(uint4(i/4, args.at, 0, 0), key);
    UNROLL (short k = 0; k < 4; k++) {
      if (i + k >= args.words) continue;
      const float below = scores[i + k] - top;
      // -log(1 - u) for a random u from 0 to 1. The small ones decide, so they have to be exact.
      const float u = min(((float)bits[k] + 0.5f)*0x1p-32f, 0x1.fffffep-1f);  // rounds, but not to 1
      const float rare = u < 0.002f ? u*(1 + u*(0.5f + u/3)) : -log(1 - u);
      const float score = below < -args.margin ? NEVER : below/args.temperature - log(rare);
      at = score > best ? i + k : at;
      best = max(best, score);
    }
  }
  const float most = simd_max(best);
  const int who = simd_min(best == most ? at : INT_MAX);
  if (lane == 0) to[group] = {most, who};
}
