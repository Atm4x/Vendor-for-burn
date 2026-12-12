// Header-free NVRTC kernels for SM80+. Half operands use pairs of packed bits.
// The two rows in each accumulator are eight apart in a 16 x 8 warp tile.
#if __CUDA_ARCH__ >= 800
using U = unsigned;
__device__ __forceinline__ U pair16(float x, float y) {
    U p;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(p) : "f"(y), "f"(x));
    return p;
}
__device__ __forceinline__ void mma(float *c, uint4 a, U b0, U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ U smem(const void *p) { return (U)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint4 load4(const uint4 *p) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                 : "r"(smem(p)));
    return a;
}
__device__ __forceinline__ void copy16(uint4 *dst, const uint4 *src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::"r"(smem(dst)), "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void wait_tile() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

KERNEL void pack16(const float4 *input, uint2 *output, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < count) {
        float4 v = input[t];
        output[t] = make_uint2(pair16(v.x, v.y), pair16(v.z, v.w));
    }
}

// A and B are both row-major [rows,K]. Swizzle the 8-half vectors so each
// ldmatrix instruction sees 8 rows in different banks.
__device__ __forceinline__ int slot(int row, int vec) { return 4 * row + (vec ^ (row / 2 % 4)); }
__device__ __forceinline__ void stage_gemm(uint4 *tile, const uint4 *a, const uint4 *b, int rows, int stride,
                                           int pos) {
    int row = threadIdx.x / 4, col = threadIdx.x % 4;
#pragma unroll
    for (int i = 0; i < 128; i += 64) {
        int idx = slot(row + i, col);
        int src = (row + i) * stride + pos + col;
        copy16(tile + idx, a + src, row + i < rows);
        copy16(tile + 512 + idx, b + src, true);
    }
    commit();
}

enum Epilogue { Qkv, Hidden, Residual };
template <Epilogue op>
__device__ __forceinline__ void project(const uint4 *x, const uint4 *w, const float *bias, void *out, int m,
                                        int n, int k, const float *aux, const float *sin) {
    __shared__ uint4 tiles[2][1024];
    int row = blockIdx.y * 128, col = blockIdx.x * 128;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int u = warp / 2 * 32, v = warp % 2 * 64;
    int stride = k / 8;
    x += row * stride;
    w += col * stride;
    stage_gemm(tiles[0], x, w, m - row, stride, 0);
    float acc[2][8][4] = {};
    for (int pos = 0; pos < stride; pos += 4) {
        int s = pos / 4 % 2;
        wait_tile();
        if (pos + 4 < stride)
            stage_gemm(tiles[s ^ 1], x, w, m - row, stride, pos + 4);
#pragma unroll
        for (int h = 0; h < 4; h += 2) {
            uint4 a[2], b[4];
#pragma unroll
            for (int i = 0; i < 2; i++)
                a[i] = load4(tiles[s] + slot(u + 16 * i + lane % 16, h + lane / 16));
#pragma unroll
            for (int j = 0; j < 4; j++)
                b[j] = load4(tiles[s] + 512 + slot(v + 16 * j + lane % 8 + lane / 16 * 8, h + lane / 8 % 2));
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    mma(acc[i][2 * j], a[i], b[j].x, b[j].y);
                    mma(acc[i][2 * j + 1], a[i], b[j].z, b[j].w);
                }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int c = col + v + j * 8 + lane % 4 * 2;
        float2 add = *reinterpret_cast<const float2 *>(bias + c);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = row + u + i * 8 + lane / 4;
            if (r < m) {
                float *z = acc[i / 2][j] + i % 2 * 2;
                float2 val = make_float2(z[0] + add.x, z[1] + add.y);
                if (op == Qkv) {
                    int frames = m / 2, t = r % frames;
                    if (c < 2 * k) {
                        int coord = t * 64 + c % 64;
                        float cos0 = aux[coord], sin0 = sin[coord];
                        val = make_float2(val.x * cos0 - val.y * sin0, val.y * cos0 + val.x * sin0);
                    }
                    int offset = (r / frames * n + c / 64 * 64) * frames + t * 64 + c % 64;
                    static_cast<U *>(out)[offset / 2] = pair16(val.x, val.y);
                } else if (op == Hidden) {
                    static_cast<U *>(out)[(r * n + c) / 2] =
                        pair16(approximate_gelu(val.x), approximate_gelu(val.y));
                } else {
                    float2 &dst = reinterpret_cast<float2 *>(out)[(r * n + c) / 2];
                    dst = make_float2(dst.x + val.x * aux[c], dst.y + val.y * aux[c + 1]);
                }
            }
        }
    }
}

KERNEL __launch_bounds__(256, 2) void qkv16(const uint4 *x, const uint4 *w, const float *bias, U *dst,
                                            int rows, const float *cs, const float *sn) {
    project<Qkv>(x, w, bias, dst, rows, 3072, 1024, cs, sn);
}
KERNEL __launch_bounds__(256, 2) void hidden16(const uint4 *x, const uint4 *w, const float *bias, U *dst,
                                               int rows) {
    project<Hidden>(x, w, bias, dst, rows, 2048, 1024, nullptr, nullptr);
}
KERNEL __launch_bounds__(256, 2) void residual16(const uint4 *x, const uint4 *w, const float *bias,
                                                 float *dst, int rows, int k, const float *gate) {
    project<Residual>(x, w, bias, dst, rows, 1024, k, gate, nullptr);
}

KERNEL void norm16(const float *x, unsigned short *y, const float *scale, const float *shift) {
    int t = threadIdx.x, idx = blockIdx.x * 1024 + t;
    float z[4], sum = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        z[i] = x[idx + i * 256];
        sum += z[i];
    }
    float mean = total(sum) / 1024.f;
    sum = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        z[i] -= mean;
        sum += z[i] * z[i];
    }
    float inv = 1.f / sqrtf(total(sum) / 1024.f + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int c = t + i * 256;
        float value = z[i] * inv * (scale[c] + 1.f) + shift[c];
        unsigned short h;
        asm("cvt.rn.f16.f32 %0,%1;" : "=h"(h) : "f"(value));
        y[idx + i * 256] = h;
    }
}

__device__ __forceinline__ uint4 load4t(const uint4 *p) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                 : "r"(smem(p)));
    return a;
}
__device__ __forceinline__ int kv_slot(int r, int c) { return r * 8 + (c ^ (r % 8)); }
__device__ __forceinline__ void stage_kv(uint4 *tile, const uint4 *k, const uint4 *v, int n) {
#pragma unroll
    for (int t = threadIdx.x; t < 512; t += 256) {
        int idx = kv_slot(t / 8, t % 8);
        copy16(tile + idx, k + t, t / 8 < n);
        copy16(tile + 512 + idx, v + t, t / 8 < n);
    }
    commit();
}

// One warp owns 16 queries. Load K and V in 64-key tiles, maintaining the
// online softmax in FP32. Each four-lane group reduces its denominator only
// once, after processing all keys. Invalid keys never enter the softmax.
KERNEL __launch_bounds__(256, 2) void flash64(const uint4 *packed, U *out, int frames, int dim) {
    __shared__ uint4 tiles[2][1024];
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int first = blockIdx.x * 128, query = first + warp * 16;
    int head = blockIdx.y, batch = blockIdx.z;
    int span = frames * dim / 8;
    const uint4 *q = packed + batch * 3 * span + head * frames * 8;
    const uint4 *k = q + span, *v = k + span;
    int r = lane / 4, c = lane % 4;
    stage_kv(tiles[0], k, v, frames);
    uint4 a[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int idx = (query + r) * 32 + 8 * i + c;
        const U *p = reinterpret_cast<const U *>(q);
        a[i].x = query + r < frames ? p[idx] : 0;
        a[i].y = query + r + 8 < frames ? p[idx + 256] : 0;
        a[i].z = query + r < frames ? p[idx + 4] : 0;
        a[i].w = query + r + 8 < frames ? p[idx + 260] : 0;
    }
    float top[2] = {-1.e30f, -1.e30f}, sum[2] = {};
    float result[8][4] = {};
    for (int pos = 0; pos < frames; pos += 64) {
        int s = pos / 64 % 2;
        wait_tile();
        if (pos + 64 < frames)
            stage_kv(tiles[s ^ 1], k + (pos + 64) * 8, v + (pos + 64) * 8, frames - pos - 64);
        float score[8][4] = {};
#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint4 b = load4(tiles[s] + kv_slot(j * 16 + lane % 8 + lane / 16 * 8, i * 2 + lane / 8 % 2));
                mma(score[2 * j], a[i], b.x, b.y);
                mma(score[2 * j + 1], a[i], b.z, b.w);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            float mx = top[i];
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int t = 0; t < 2; t++) {
                    float &x = score[j][i * 2 + t];
                    if (pos + j * 8 + c * 2 + t >= frames)
                        x = -1.e30f;
                    mx = fmaxf(mx, x);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            const float scale = 1.4426950408889634f / 8.f;
            float alpha = exp2f((top[i] - mx) * scale);
            top[i] = mx;
            float part = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
#pragma unroll
                for (int t = 0; t < 2; t++) {
                    float &x = score[j][i * 2 + t];
                    x = exp2f((x - mx) * scale);
                    part += x;
                    result[j][i * 2 + t] *= alpha;
                }
            }
            sum[i] = sum[i] * alpha + part;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float *p = score[2 * i], *f = score[2 * i + 1];
            uint4 prob =
                make_uint4(pair16(p[0], p[1]), pair16(p[2], p[3]), pair16(f[0], f[1]), pair16(f[2], f[3]));
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint4 b = load4t(tiles[s] + 512 + kv_slot(i * 16 + lane % 16, j * 2 + lane / 16));
                mma(result[2 * j], prob, b.x, b.y);
                mma(result[2 * j + 1], prob, b.z, b.w);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        float d = sum[i];
        d += __shfl_xor_sync(0xffffffff, d, 1);
        d += __shfl_xor_sync(0xffffffff, d, 2);
        int row = query + r + i * 8;
        if (row < frames) {
            float inv = 1.f / d;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int idx = (batch * frames + row) * dim + head * 64 + j * 8 + c * 2;
                out[idx / 2] = pair16(result[j][i * 2] * inv, result[j][i * 2 + 1] * inv);
            }
        }
    }
}
#endif
