// All dimensions are runtime arguments. Weights stay in checkpoint [out,in] order.
// Each thread produces 8x8 outputs from two 4-wide groups along each axis.
#define KERNEL extern "C" __global__
#define V4(a) (*reinterpret_cast<float4 *>(&(a)))
#define READ4(a) (*reinterpret_cast<const float4 *>(&(a)))
__device__ float gelu(float x) { return 0.5f * x * (1.f + erff(0.7071067811865475f * x)); }
__device__ float approximate_gelu(float x) {
    return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
__device__ float mish(float x) { return x * tanhf(x > 20.f ? x : log1pf(expf(x))); }
__device__ float activate(float x, int mode) {
    switch (mode) {
    case 1:
        return approximate_gelu(x);
    case 2:
        return gelu(x);
    case 3:
        return x / (1.f + expf(-x));
    case 4:
        return tanhf(x);
    default:
        return x;
    }
}

template <bool aligned>
__device__ __forceinline__ void tile(const float *x, const float *w, const float *b, float *y, int m, int n,
                                     int k, int mode) {
    __shared__ float a[2][8][132], f[2][8][132];
    int tid = threadIdx.x, row = blockIdx.y * 128, col = blockIdx.x * 128;
    int r = tid / 16 * 4, c = tid % 16 * 4;
    float acc[8][8] = {};
    int p = tid / 2, z = tid % 2 * 4;
    float4 xv = {}, wv = {};
    if (row + p < m && (aligned || z < k))
        xv = READ4(x[(row + p) * k + z]);
    if ((aligned || col + p < n) && (aligned || z < k))
        wv = READ4(w[(col + p) * k + z]);
    // Alternate banks of tiles so loads overlap the current multiply.
    for (int q = 0; q < k; q += 8) {
        int stage = (q / 8) & 1;
        a[stage][z][p] = xv.x;
        a[stage][z + 1][p] = xv.y;
        a[stage][z + 2][p] = xv.z;
        a[stage][z + 3][p] = xv.w;
        f[stage][z][p] = wv.x;
        f[stage][z + 1][p] = wv.y;
        f[stage][z + 2][p] = wv.z;
        f[stage][z + 3][p] = wv.w;
        __syncthreads();
        xv = make_float4(0, 0, 0, 0);
        wv = make_float4(0, 0, 0, 0);
        if (row + p < m && q + 8 + z < k)
            xv = READ4(x[(row + p) * k + q + 8 + z]);
        if ((aligned || col + p < n) && q + 8 + z < k)
            wv = READ4(w[(col + p) * k + q + 8 + z]);
#pragma unroll
        for (int t = 0; t < 8; t++) {
            float ar[8], fc[8];
            V4(ar[0]) = READ4(a[stage][t][r]);
            V4(ar[4]) = READ4(a[stage][t][r + 64]);
            V4(fc[0]) = READ4(f[stage][t][c]);
            V4(fc[4]) = READ4(f[stage][t][c + 64]);
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++)
                    acc[i][j] += ar[i] * fc[j];
        }
    }
    if (aligned) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int o = col + c + h * 64;
            float bias[4];
            V4(bias[0]) = READ4(b[o]);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int u = row + r + i % 4 + i / 4 * 64;
                if (u < m) {
                    float res[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        float val = acc[i][h * 4 + j] + bias[j];
                        res[j] = mode == 1 ? approximate_gelu(val) : val;
                    }
                    V4(y[u * n + o]) = READ4(res[0]);
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int o = col + c + j % 4 + j / 4 * 64;
            if (o < n) {
                float bias = b[o];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    int u = row + r + i % 4 + i / 4 * 64;
                    if (u < m) {
                        float v = acc[i][j] + bias;
                        y[u * n + o] = v;
                    }
                }
            }
        }
    }
}
KERNEL __launch_bounds__(256) void linear(const float *x, const float *w, const float *b, float *y, int m,
                                          int n, int k, int mode) {
    tile<true>(x, w, b, y, m, n, k, mode);
}
KERNEL void edge(const float *x, const float *w, const float *b, float *y, int m, int n, int k, int mode) {
    tile<false>(x, w, b, y, m, n, k, mode);
}
KERNEL void activation(float *x, int n, int mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = activate(x[i], mode);
}

// 64 queries x 64 keys, one head per tile. The online softmax retains the
// running maximum and denominator, never writing a T x T matrix to VRAM.
KERNEL __launch_bounds__(128, 3) void attend(const float *qkv, float *out, int frames, int dim) {
    __shared__ float q[64][64], k[64][64], v[64][64];
    auto &p = k; // Reuse key storage only after all QK dot products have finished.
    int tid = threadIdx.x, r = tid / 8, lane = tid % 8;
    int head = blockIdx.y * 64, start = blockIdx.x * 64, batch = blockIdx.z * frames;
    int stride = 3 * dim;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int row = tid / 16 + i * 8, col = tid % 16 * 4;
        float4 t = {};
        if (start + row < frames)
            t = READ4(qkv[(batch + start + row) * stride + head + col]);
        row ^= col / 4;
        q[col][row] = t.x;
        q[col + 1][row] = t.y;
        q[col + 2][row] = t.z;
        q[col + 3][row] = t.w;
    }
    float top[4] = {-1e38f, -1e38f, -1e38f, -1e38f}, sum[4] = {}, y[4][8] = {};
    for (int pos = 0; pos < frames; pos += 64) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            // Interleave four rows per warp so transposed keys use all 32 banks.
            int row = tid / 8 % 8 + i * 8, col = tid % 8 * 4 + tid / 64 * 32;
            int idx = (batch + pos + row) * stride + dim + head + col;
            float4 t = {}, u = {};
            if (pos + row < frames) {
                t = READ4(qkv[idx]);
                u = READ4(qkv[idx + dim]);
            }
            int sw = row ^ col;
            k[col][sw] = t.x;
            k[col + 1][sw] = t.y;
            k[col + 2][sw] = t.z;
            k[col + 3][sw] = t.w;
            V4(v[row][col]) = u;
        }
        __syncthreads();
        float s[4][8] = {};
#pragma unroll
        for (int t = 0; t < 64; t++) {
            float b[8];
            V4(b[0]) = READ4(k[t][lane * 4 ^ ((t / 4) * 4)]);
            V4(b[4]) = READ4(k[t][(lane * 4 + 32) ^ ((t / 4) * 4)]);
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 8; j++)
                    s[i][j] += q[t][(r + 16 * i) ^ (t / 4)] * b[j];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float m = top[i];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int col = lane * 4 + j % 4 + j / 4 * 32;
                s[i][j] = (pos + col < frames) ? s[i][j] * 0.125f : -1e38f;
                m = fmaxf(m, s[i][j]);
            }
#pragma unroll
            for (int d = 4; d; d /= 2)
                m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
            float old = expf(top[i] - m), a = 0;
            top[i] = m;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                s[i][j] = expf(s[i][j] - m);
                a += s[i][j];
                y[i][j] *= old;
            }
#pragma unroll
            for (int d = 4; d; d /= 2)
                a += __shfl_xor_sync(0xffffffff, a, d);
            sum[i] = sum[i] * old + a;
            V4(p[r + i * 16][lane * 4 ^ (r % 4) * 4]) = READ4(s[i][0]);
            V4(p[r + i * 16][(lane * 4 + 32) ^ (r % 4) * 4]) = READ4(s[i][4]);
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 64; t++) {
            float b[8];
            V4(b[0]) = READ4(v[t][lane * 4]);
            V4(b[4]) = READ4(v[t][lane * 4 + 32]);
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 8; j++)
                    y[i][j] += p[r + i * 16][t ^ (r % 4) * 4] * b[j];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
        if (start + r + i * 16 < frames) {
            int idx = (batch + start + r + i * 16) * dim + head + lane * 4;
#pragma unroll
            for (int j = 0; j < 8; j++)
                y[i][j] /= sum[i];
            V4(out[idx]) = READ4(y[i][0]);
            V4(out[idx + 32]) = READ4(y[i][4]);
        }
}
KERNEL void rotate(float *qkv, const float *cs, const float *sn, int frames, int dim) {
    int row = blockIdx.x, coord = (row % frames) * 64;
    for (int i = 2 * threadIdx.x; i < 2 * dim; i += 2 * blockDim.x) {
        int j = row * 3 * dim + i;
        float x = qkv[j], y = qkv[j + 1], c = cs[coord + i % 64], s = sn[coord + i % 64];
        qkv[j] = x * c - y * s;
        qkv[j + 1] = y * c + x * s;
    }
}

// Grouped positional convolution, 16 groups. Stage the shifted inputs directly
// instead of materializing a [batch,frames,channels,31] im2col buffer.
KERNEL void position(const float *x, const float *w, const float *b, float *y, const float *skip, int frames,
                     int dim) {
    __shared__ float a[8][132], f[8][68];
    int tid = threadIdx.x, row = blockIdx.x * 128, base = blockIdx.y * (dim / 16);
    int r = tid / 8 * 4, c = tid % 8 * 4, width = dim / 16;
    int offset = blockIdx.z * frames * dim + base;
    float acc[8][8] = {};
    for (int q = 0; q < 31 * width; q += 8) {
        float4 xv[2], wv = {};
        int t = row + tid / 2 + q / width - 15, z = tid % 2 * 4;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int u = t + h * 64;
            xv[h] = make_float4(0, 0, 0, 0);
            if ((unsigned)u < (unsigned)frames)
                xv[h] = READ4(x[offset + u * dim + q % width + z]);
        }
        if (tid / 2 < width)
            wv = READ4(w[(base + tid / 2) * 31 * width + q + z]);
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int p = tid / 2 + h * 64;
            a[z][p] = xv[h].x;
            a[z + 1][p] = xv[h].y;
            a[z + 2][p] = xv[h].z;
            a[z + 3][p] = xv[h].w;
        }
        f[z][tid / 2] = wv.x;
        f[z + 1][tid / 2] = wv.y;
        f[z + 2][tid / 2] = wv.z;
        f[z + 3][tid / 2] = wv.w;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 8; t++) {
            float ar[8], fc[8];
            V4(ar[0]) = READ4(a[t][r]);
            V4(ar[4]) = READ4(a[t][r + 64]);
            V4(fc[0]) = READ4(f[t][c]);
            V4(fc[4]) = READ4(f[t][c + 32]);
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++)
                    acc[i][j] += ar[i] * fc[j];
        }
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int o = c + j % 4 + j / 4 * 32;
        if (o < width) {
            float bias = b[base + o];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int u = row + r + i % 4 + i / 4 * 64, idx = offset + u * dim + o;
                if (u < frames)
                    y[idx] = mish(acc[i][j] + bias) + (skip ? skip[idx] : 0.f);
            }
        }
    }
}

__device__ float total(float x) {
    __shared__ float partial[8];
    int t = threadIdx.x;
#pragma unroll
    for (int d = 16; d; d /= 2)
        x += __shfl_xor_sync(0xffffffff, x, d);
    __syncthreads();
    if (t % 32 == 0)
        partial[t / 32] = x;
    __syncthreads();
    x = partial[t % 8];
#pragma unroll
    for (int d = 4; d; d /= 2)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
KERNEL void layer_norm(const float *x, float *y, const float *scale, const float *shift, int dim,
                       int adaptive, float epsilon) {
    int idx = blockIdx.x * dim + threadIdx.x;
    float z[4] = {}, sum = 0;
#pragma unroll
    for (int i = 0; i < 4; i++)
        if (i * 256 < dim) {
            z[i] = x[idx + i * 256];
            sum += z[i];
        }
    float mean = total(sum) / dim;
    sum = 0;
#pragma unroll
    for (int i = 0; i < 4; i++)
        if (i * 256 < dim) {
            z[i] -= mean;
            sum += z[i] * z[i];
        }
    float inv = 1.f / sqrtf(total(sum) / dim + epsilon);
#pragma unroll
    for (int i = 0; i < 4; i++)
        if (i * 256 < dim) {
            int c = threadIdx.x + i * 256;
            y[idx + i * 256] = z[i] * inv * (scale[c] + adaptive) + shift[c];
        }
}
KERNEL void residual(float *x, const float *y, const float *scale, int dim, int valid) {
    int row = blockIdx.x;
    for (int i = threadIdx.x; i < dim; i += 256) {
        int j = row * dim + i;
        x[j] = row < valid ? x[j] + y[j] * (scale ? scale[i] : 1.f) : 0.f;
    }
}
KERNEL void depthwise(const float *x, const float *w, const float *b, float *out, int frames) {
    int row = blockIdx.x, c = threadIdx.x + 256 * blockIdx.y;
    float v = b[c];
#pragma unroll
    for (int k = 0; k < 7; k++)
        if ((unsigned)(row + k - 3) < (unsigned)frames)
            v += x[(row + k - 3) * 512 + c] * w[c * 7 + k];
    out[row * 512 + c] = v;
}
KERNEL void response(const float *x, float *g, int dim, int frames) {
    float s = 0;
    for (int t = threadIdx.x; t < frames; t += 256) {
        float v = x[t * dim + blockIdx.x];
        s += v * v;
    }
    float r = sqrtf(total(s));
    if (!threadIdx.x)
        g[blockIdx.x] = r;
}
KERNEL void grn(float *x, const float *g, const float *scale, const float *bias, int dim) {
    float s = 0;
    for (int i = threadIdx.x; i < dim; i += 256)
        s += g[i];
    float den = total(s) / dim + 1e-6f;
    for (int i = threadIdx.x; i < dim; i += 256) {
        int j = blockIdx.x * dim + i;
        x[j] += scale[i] * (x[j] * (g[i] / den)) + bias[i];
    }
}
// Each DiT projection has 6144 channels, except the final 2048-channel norm.
KERNEL void stage_modulation(float4 *const *rows, int step, int steps) {
    int width = blockIdx.y + 1 == gridDim.y ? 512 : 1536;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        float4 *p = rows[blockIdx.y];
        p[steps * width + i] = p[step * width + i];
    }
}
KERNEL void combine(const float *noise, const float *ref, const float *text, float *dst, int frames) {
    int r = blockIdx.x, t = r % frames;
    for (int c = threadIdx.x; c < 712; c += 256)
        dst[r * 712 + c] = c < 100   ? noise[t * 100 + c]
                           : c < 200 ? (r < frames ? ref[t * 100 + c - 100] : 0.f)
                                     : text[r * 512 + c - 200];
}
KERNEL void euler(float *x, const float *y, int n, float cfg, float dt) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        x[i] += (y[i] + (y[i] - y[i + n]) * cfg) * dt;
}
KERNEL void vocos_input(const float *x, float *dst, int frames) {
    int t = blockIdx.x;
    for (int k = threadIdx.x; k < 700; k += 256) {
        int row = t + k % 7 - 3;
        dst[t * 700 + k] = (unsigned)row < (unsigned)frames ? x[row * 100 + k / 7] : 0.f;
    }
}
KERNEL void pool(const float *x, const float *logits, float *y, int n) {
    int c = blockIdx.x * 256 + threadIdx.x;
    float m = -1e38f;
    for (int i = 0; i < n; ++i)
        m = fmaxf(m, logits[i]);
    float den = 0.f, num = 0.f;
    for (int i = 0; i < n; ++i) {
        float p = expf(logits[i] - m);
        den += p;
        num += p * x[i * 512 + c];
    }
    y[c] = num / den;
}
