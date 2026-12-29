// The stages of a step that reads many tokens at once. DRAM is not the limit here: a layer is read
// once for all of them. So the time goes into the calculation, and most of that is products of
// matrices, for which the GPU has an instruction for blocks of 8x8.

constant short blocks [[function_constant(AS_BLOCKS)]];
constant bool with_glu [[function_constant(AS_GLU)]];
constant bool listed [[function_constant(AS_LISTED)]];
constant int what [[function_constant(AS_WHAT)]];

typedef simdgroup_float8x8 Block;
static inline Block zeros() { return make_filled_simdgroup_matrix<float, 8>(0.0f); }

// What a thread needs to know of 16 weights: number c*32 + 16*part and the next ones of a row.
struct Some4K {
  uint4 head, q;
  void load(device const char *row, int c, short part) {
    device const uint4 *b = (device const uint4 *)((device const BlockQ4K *)row + c/8);
    head = b[0], q = b[1 + 2*(c%8/2) + part];
  }
  void expand(short c, short part, thread float4 *to) const {
    const short k = c%8;
    const uint sc = k < 4 ? head[1] & 0x3f3f3f3fu
                          : (head[3] & 0x0f0f0f0fu) | ((head[1] >> 2) & 0x30303030u);
    const uint mc = k < 4 ? head[2] & 0x3f3f3f3fu
                          : ((head[3] >> 4) & 0x0f0f0f0fu) | ((head[2] >> 2) & 0x30303030u);
    const half2 d = as_type<half2>(head[0]);
    const float scale = SMALL*d[0]*(float)as_type<uchar4>(sc)[k%4];
    const float least = (float)d[1]*(float)as_type<uchar4>(mc)[k%4];
    const uint4 bits = q >> 4*(k%2);
    UNROLL (short i = 0; i < 4; i++) {
      const half2 a = small_halves(bits[i] & 0x000F000Fu), b = small_halves((bits[i] >> 8) & 0x000F000Fu);
      to[i] = scale*float4(a[0], b[0], a[1], b[1]) - least;
    }
  }
};

struct Some6K {
  uint4 low, high;
  float scale;
  void load(device const char *row, int c, short part) {
    device const BlockQ6K *b = (device const BlockQ6K *)row + c/8;
    const short k = c%8, at = 64*(k/4) + 32*(k%2) + 16*part;
    device const packed_ushort4 *l = (device const packed_ushort4 *)(b->low + at);
    device const packed_ushort4 *h = (device const packed_ushort4 *)(b->high + 32*(k/4) + 16*part);
    low = uint4(as_type<uint2>(ushort4(l[0])), as_type<uint2>(ushort4(l[1])));
    high = uint4(as_type<uint2>(ushort4(h[0])), as_type<uint2>(ushort4(h[1])));
    scale = (float)b->d*b->scales[2*k + part];
  }
  void expand(short c, short part, thread float4 *to) const {
    const short k = c%4;
    const uint4 bits = ((low >> 4*(k/2)) & 0x0F0F0F0Fu) | ((high >> 2*k & 0x03030303u) << 4);
    UNROLL (short i = 0; i < 4; i++) {
      const half2 a = small_halves(bits[i] & 0x00FF00FFu), b = small_halves((bits[i] >> 8) & 0x00FF00FFu);
      to[i] = scale*(SMALL*float4(a[0], b[0], a[1], b[1]) - 32);
    }
  }
};

struct Some32 {
  float4 v[4];
  void load(device const char *row, int c, short part) {
    UNROLL (short i = 0; i < 4; i++) v[i] = ((device const float4 *)row)[8*c + 4*part + i];
  }
  void expand(short, short, thread float4 *to) const { UNROLL (short i = 0; i < 4; i++) to[i] = v[i]; }
};

// A threadgroup does a tile: up to 64 tokens and 128 rows, or 32 rows of two matrices. 32 numbers
// of the width at a time, its threads put the weights and the inputs into the shared memory, and its
// simdgroups multiply them. Two simdgroups share the tokens, and up to four the rows.
template <typename M>
kernel void many(constant Many &args [[buffer(0)]], device const char *w [[buffer(1)]],
                 device const float *x [[buffer(2)]], device float *to [[buffer(3)]],
                 device const Tile *tiles [[buffer(4)]], device const int *list [[buffer(5)]],
                 device const char *w2 [[buffer(6)]],
                 threadgroup float *shared [[threadgroup(0)]],
                 uint2 group [[threadgroup_position_in_grid]],
                 ushort me [[thread_index_in_threadgroup]],
                 ushort sg [[simdgroup_index_in_threadgroup]]) {
  const Tile tile = tiles[group.y];
  const short sides = nsg/2;  // simdgroups that share the rows
  const short part = me%2, r = me/2, side = sg/2;
  threadgroup float *sw = shared, *sx = shared + sides*32*32;
  const int height = with_glu ? 16*sides : 32*sides, row0 = height*group.x;
  const uint place = !with_glu ? tile.down : r < height ? tile.gate : tile.up;
  device const char *row = weights_at(w, w2, args.second, place) + (long)(row0 + r%height)*args.row_bytes;

  // a thread brings 8 or 16 numbers of a token, or 16 of two, so that all have the same work
  const short each = sides == 1 ? 2 : 1, some4 = sides == 4 ? 2 : 4, token = me*some4/8, from = me*some4%8;
  device const float4 *in[2];
  UNROLL (short i = 0; i < each; i++) {
    const int entry = tile.first + min(token + 32*i, tile.count - 1);
    in[i] = (device const float4 *)(x + (long)(listed ? list[entry] : entry)*args.width) + from;
  }

  Block sum[4][4], a[4], b[4];
  UNROLL (short i = 0; i < blocks; i++) UNROLL (short j = 0; j < 4; j++) sum[i][j] = zeros();
  M some;
  float4 v[2][4];
  const int n = args.width/32;
  some.load(row, 0, part);
  UNROLL (short i = 0; i < each; i++) UNROLL (short k = 0; k < some4; k++) v[i][k] = in[i][k];
  for (int c = 0; c < n; c++) {
    float4 e[4];
    some.expand(c, part, e);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // blocks of 8 rows (or tokens) and 8 numbers, those of the same numbers 4 blocks apart
    UNROLL (short k = 0; k < 4; k++) {
      UNROLL (short z = 0; z < 4; z++) {
        sw[64*(4*(r/8) + 2*part + k/2) + 8*(4*(k%2) + z) + r%8] = e[k][z];
      }
    }
    UNROLL (short i = 0; i < each; i++) {
      const short t = token + 32*i;
      if (t >= 16*blocks) continue;
      UNROLL (short k = 0; k < some4; k++) {
        *(threadgroup float4 *)(sx + 64*(4*(t/8) + (from + k)/2) + 8*(t%8) + 4*((from + k)%2)) = v[i][k];
      }
    }
    if (c + 1 < n) {  // on their way while we multiply
      some.load(row, c + 1, part);
      UNROLL (short i = 0; i < each; i++) UNROLL (short k = 0; k < some4; k++) v[i][k] = in[i][8*(c + 1) + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float *pw = sw + 64*16*side, *px = sx + 64*4*blocks*(sg%2);
    UNROLL (short k = 0; k < 4; k++) {
      UNROLL (short j = 0; j < 4; j++) simdgroup_load(a[j], pw + 64*(4*j + k), 8);
      UNROLL (short i = 0; i < blocks; i++) simdgroup_load(b[i], px + 64*(4*i + k), 8);
      UNROLL (short i = 0; i < blocks; i++) {
        UNROLL (short j = 0; j < 4; j++) simdgroup_multiply_accumulate(sum[i][j], b[i], a[j], sum[i][j]);
      }
    }
  }
  const short token0 = 8*blocks*(sg%2);
  if (!with_glu) {
    device float *out = to + (long)(tile.first + token0)*args.rows + row0 + 32*side;
    UNROLL (short i = 0; i < blocks; i++) {
      UNROLL (short j = 0; j < 4; j++) simdgroup_store(sum[i][j], out + (long)8*i*args.rows + 8*j, args.rows);
    }
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  UNROLL (short i = 0; i < blocks; i++) {
    UNROLL (short j = 0; j < 4; j++) {
      simdgroup_store(sum[i][j], shared + 32*sides*(token0 + 8*i) + 32*side + 8*j, 32*sides);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const short lanes = sides;  // threads for a token: each has 16 results
  const short mine = me/lanes, q4 = me%lanes;
  if (mine >= 16*blocks) return;
  device float4 *out = (device float4 *)(to + (long)(tile.first + mine)*args.rows + row0) + 4*q4;
  threadgroup const float4 *gate = (threadgroup const float4 *)(shared + 32*sides*mine) + 4*q4;
  UNROLL (short k = 0; k < 4; k++) out[k] = gate[k]/(1 + exp(-gate[k]))*gate[4*sides + k];
}
template [[host_name("many_q4k")]] kernel decltype(many<Some4K>) many<Some4K>;
template [[host_name("many_q6k")]] kernel decltype(many<Some6K>) many<Some6K>;
template [[host_name("many_f32")]] kernel decltype(many<Some32>) many<Some32>;

// The rows of the tokens in the table of embeddings
template <typename M>
kernel void embed_many(constant Many &args [[buffer(0)]], device const char *w [[buffer(1)]],
                       device const int *tokens [[buffer(2)]], device float4 *to [[buffer(3)]],
                       uint2 at [[thread_position_in_grid]]) {
  device const char *row = w + (long)tokens[at.y]*args.row_bytes;
  float4 v;
  UNROLL (short k = 0; k < 4; k++) v[k] = M::weight(row, 4*at.x + k);
  to[(long)at.y*(args.width/4) + at.x] = v;
}
template [[host_name("embed_many_q4k")]] kernel decltype(embed_many<Q4K>) embed_many<Q4K>;
template [[host_name("embed_many_q6k")]] kernel decltype(embed_many<Q6K>) embed_many<Q6K>;

// The input of the next products: every vector divided by its RMS, times the weights of the norm
kernel void norm_many(constant Norms &args [[buffer(0)]], device const float4 *r [[buffer(1)]],
                      device const float4 *g [[buffer(2)]], device float4 *to [[buffer(3)]],
                      uint token [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
  const int n4 = args.width/4;
  device const float4 *x = r + (long)token*n4;
  device float4 *y = to + (long)token*n4;
  float squares = 0;
  for (int i = lane; i < n4; i += 32) squares += dot(x[i], x[i]);
  const float scale = 1/sqrt(simd_sum(squares)/args.width + args.eps);
  for (int i = lane; i < n4; i += 32) y[i] = x[i]*(scale*g[i]);
}

// r += what the attention or a convolution has found
kernel void add_many(constant int &numbers [[buffer(0)]], device float4 *r [[buffer(1)]],
                     device const float4 *x [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (4*(int)i < numbers) r[i] += x[i];
}

// r += the results of some experts, one after the other in the order of the experts. So the sum
// does not depend on how the experts were divided into groups.
kernel void settle(constant int &quarter [[buffer(0)]], device float4 *r [[buffer(1)]],
                   device const float4 *results [[buffer(2)]], device const int *begins [[buffer(3)]],
                   device const Item *items [[buffer(4)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   ushort lane [[thread_index_in_simdgroup]]) {
  const int first = 256*group.x + lane;  // a simdgroup does 1024 numbers
  device float4 *to = r + (long)group.y*quarter + first;
  float4 sum[8];
  const short parts = min(8, (quarter - (first - lane))/32);  // fewer at the end of the row
  UNROLL (short k = 0; k < 8; k++) sum[k] = k < parts ? to[32*k] : 0.0f;
  for (int i = begins[group.y]; i < begins[group.y + 1]; i++) {
    const Item item = items[i];
    device const float4 *x = results + (long)item.entry*quarter + first;
    UNROLL (short k = 0; k < 8; k++) if (k < parts) sum[k] += item.weight*x[32*k];
  }
  UNROLL (short k = 0; k < 8; k++) if (k < parts) to[32*k] = sum[k];
}

// Queries (what = 0) and keys (1) get a norm, if the model has one, and are turned by their
// position. Keys and values (2) go into the cache.
template <int D>
kernel void turn_many(constant AttendMany &args [[buffer(0)]], device float *x [[buffer(1)]],
                      device half *cache [[buffer(2)]], device const float *g [[buffer(3)]],
                      device const float2 *turns [[buffer(4)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
  const int heads = what == 0 ? args.heads : args.heads/args.shared_by;
  const int position = args.at + group.y;
  device float *from = x + ((long)group.y*heads + group.x)*D;
  device half *kept = cache + (long)position*args.row + group.x*D;
  float2 y[D/64];
  float squares = 0;
  UNROLL (short j = 0; j < D/64; j++) {
    const ushort2 n = pair_of<D>(lane + 32*j);
    y[j] = float2(from[n[0]], from[n[1]]);
    squares += dot(y[j], y[j]);
  }
  const float scale = qk_norm && what < 2 ? 1/sqrt(simd_sum(squares)/D + args.eps) : 1.0f;
  UNROLL (short j = 0; j < D/64; j++) {
    const ushort2 n = pair_of<D>(lane + 32*j);
    if (what < 2) {
      const float2 w = qk_norm ? float2(g[n[0]], g[n[1]]) : 1.0f;
      const float2 t = turns[(long)position*(D/2) + lane + 32*j];
      y[j] *= scale*w*(what == 0 ? args.scale : 1.0f);
      y[j] = float2(y[j][0]*t[0] - y[j][1]*t[1], y[j][0]*t[1] + y[j][1]*t[0]);
    }
    if (what == 0) from[n[0]] = y[j][0], from[n[1]] = y[j][1];
    else kept[n[0]] = (half)y[j][0], kept[n[1]] = (half)y[j][1];
  }
}
template [[host_name("turn_many_64")]] kernel decltype(turn_many<64>) turn_many<64>;
template [[host_name("turn_many_128")]] kernel decltype(turn_many<128>) turn_many<128>;

// Attention: a threadgroup does 8 tokens for some heads that use the same keys, 32 rows of the cache
// at a time. Each of its simdgroups has 32 numbers of every vector and keeps those of the queries
// and of the sums in registers. The shared memory only holds the scores of the 32 rows. Results
// for tokens after the last one are wrong, but nobody reads them.
template <int D>
kernel void attend_many(constant AttendMany &args [[buffer(0)]], device const float *q [[buffer(1)]],
                        device const half *keys [[buffer(2)]], device const half *values [[buffer(3)]],
                        device const float *gates [[buffer(4)]], device float *to [[buffer(5)]],
                        threadgroup float *shared [[threadgroup(0)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]]) {
  enum { NS = D/32, NK = 32 };  // simdgroups, and rows at a time
  const int all = args.heads*D, token0 = 8*group.y, head0 = blocks*group.x;
  const int first = head0/args.shared_by*D + 32*sg, last = args.at + min(token0 + 8, args.tokens) - 1;
  const short mine = blocks/NS;  // heads whose scores this simdgroup turns into weights
  threadgroup float *parts = shared, *p = parts;       // [simdgroup][head][token][row]
  threadgroup float *fades = parts + NS*blocks*8*NK;   // [head][8][8]
  threadgroup float *totals = fades + 64*blocks;       // [head][token]

  Block mq[4][4], sum[4][4];
  UNROLL (short h = 0; h < blocks; h++) {
    UNROLL (short d = 0; d < 4; d++) {
      simdgroup_load(mq[h][d], q + (long)token0*all + (head0 + h)*D + 32*sg + 8*d, all);
      sum[h][d] = zeros();
    }
  }
  float most[4][8], total[4][8];
  UNROLL (short h = 0; h < mine; h++) UNROLL (short t = 0; t < 8; t++) most[h][t] = NEVER, total[h][t] = 0;

  for (int row0 = 0; row0 <= last; row0 += NK) {
    const long at = (long)row0*args.row + first;
    Block s[4][4];
    UNROLL (short h = 0; h < blocks; h++) UNROLL (short k = 0; k < 4; k++) s[h][k] = zeros();
    UNROLL (short d = 0; d < 4; d++) {
      UNROLL (short k = 0; k < 4; k++) {
        simdgroup_half8x8 key;
        simdgroup_load(key, keys + at + 8*k*args.row + 8*d, args.row, 0, true);
        UNROLL (short h = 0; h < blocks; h++) simdgroup_multiply_accumulate(s[h][k], mq[h][d], key, s[h][k]);
      }
    }
    UNROLL (short h = 0; h < blocks; h++) {
      UNROLL (short k = 0; k < 4; k++) simdgroup_store(s[h][k], parts + (sg*blocks + h)*8*NK + 8*k, NK);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // a lane has one row of the cache
    float e[4][8], keep[4][8];
    UNROLL (short h = 0; h < mine; h++) {
      UNROLL (short t = 0; t < 8; t++) {
        const int i = ((mine*sg + h)*8 + t)*NK + lane;
        float x = 0;
        UNROLL (short j = 0; j < NS; j++) x += parts[j*blocks*8*NK + i];
        x = row0 + lane <= args.at + token0 + t ? x : NEVER;
        const float top = max(most[h][t], simd_max(x));
        e[h][t] = exp(x - top);
        keep[h][t] = exp(most[h][t] - top);
        total[h][t] = total[h][t]*keep[h][t] + simd_sum(e[h][t]);
        most[h][t] = top;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL (short h = 0; h < mine; h++) {
      UNROLL (short t = 0; t < 8; t++) {
        p[((mine*sg + h)*8 + t)*NK + lane] = e[h][t];
        if (lane < 8) fades[64*(mine*sg + h) + 8*t + lane] = lane == t ? keep[h][t] : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL (short h = 0; h < blocks; h++) {
      Block fade;
      simdgroup_load(fade, fades + 64*h, 8);
      UNROLL (short d = 0; d < 4; d++) simdgroup_multiply(sum[h][d], fade, sum[h][d]);
      UNROLL (short k = 0; k < 4; k++) simdgroup_load(s[h][k], p + h*8*NK + 8*k, NK);
    }
    UNROLL (short k = 0; k < 4; k++) {
      UNROLL (short d = 0; d < 4; d++) {
        simdgroup_half8x8 value;
        simdgroup_load(value, values + at + 8*k*args.row + 8*d, args.row);
        UNROLL (short h = 0; h < blocks; h++) simdgroup_multiply_accumulate(sum[h][d], s[h][k], value, sum[h][d]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lane < 8) {
    UNROLL (short h = 0; h < mine; h++) totals[8*(mine*sg + h) + lane] = total[h][lane];
  }
  UNROLL (short h = 0; h < blocks; h++) {
    UNROLL (short d = 0; d < 4; d++) simdgroup_store(sum[h][d], parts + (sg*blocks + h)*8*32 + 8*d, 32);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  UNROLL (short h = 0; h < blocks; h++) {
    UNROLL (short t = 0; t < 8; t++) {
      const long at = (long)(token0 + t)*all + (head0 + h)*D + 32*sg + lane;
      const float y = parts[((sg*blocks + h)*8 + t)*32 + lane]/totals[8*h + t];
      to[at] = gated ? y/(1 + exp(-gates[at])) : y;
    }
  }
}
template [[host_name("attend_many_64")]] kernel decltype(attend_many<64>) attend_many<64>;
template [[host_name("attend_many_128")]] kernel decltype(attend_many<128>) attend_many<128>;

// The short convolution, from the products b, c and x of every token, and b*x of the two before
struct Inputs {
  device const float *bcx, *kept;
  int width, position;  // of the first token
  float at(int token, int j) const {
    if (token < 0) return kept[kept_at(position + token, width) + j];
    device const float *row = bcx + (long)token*3*width;
    return row[j]*row[2*width + j];
  }
};
kernel void convolve_many(constant int2 &args [[buffer(0)]], device const float *bcx [[buffer(1)]],
                          device const float *kept [[buffer(2)]],
                          device const packed_float3 *taps [[buffer(3)]],
                          device float *to [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  const int width = args[0], j = at.x, t = at.y;
  const Inputs in = {bcx, kept, width, args[1]};
  const float3 w = taps[j];
  to[(long)t*width + j] = bcx[((long)3*t + 1)*width + j]*
                          (in.at(t - 2, j)*w[0] + in.at(t - 1, j)*w[1] + in.at(t, j)*w[2]);
}
// Afterwards, for the next tokens. The numbers are the width, the position of the first of the last
// tokens, and which one it is here.
kernel void keep_inputs(constant int3 &args [[buffer(0)]], device const float *bcx [[buffer(1)]],
                        device float *kept [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  const Inputs in = {bcx, kept, args[0], 0};
  kept[kept_at(args[1] + at.y, args[0]) + at.x] = in.at(args[2] + at.y, at.x);
}
