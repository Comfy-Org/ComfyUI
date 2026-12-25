#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL FP_CONTRACT OFF

// Each 176-byte Q5_K block holds two halves, 12 scale bytes, 32 high-bit
// bytes and 128 low-nibble bytes. Round each half operation as in PyTorch.
inline float unpack(__global const uchar *base, int element) {
    __global const uchar *p = base + (element >> 8) * 176;
    int g = (element >> 5) & 7, i = element & 31, j = g & 3;
    int sl = p[4+j], ml = p[8+j], sm = p[12+j];
    int sc = g < 4 ? (sl & 63) : ((sm & 15) | ((sl >> 6) << 4));
    int mn = g < 4 ? (ml & 63) : ((sm >> 4) | ((ml >> 6) << 4));
    int nib = p[48 + (g >> 1)*32 + i];
    int q = ((nib >> ((g & 1)*4)) & 15) | (((p[16+i] >> g) & 1) << 4);
    half scale = ((__global const half*)p)[0] * (half)sc;
    half minimum = ((__global const half*)p)[1] * (half)mn;
    half product = scale * (half)q;
    return (float)(half)(product - minimum);
}

__kernel void decode_q5(__global const uchar *packed, __global float *dense) {
    int i = get_global_id(0);
    dense[i] = unpack(packed, i);
}

// 128 work-items share the decoded tile across 32 samples. No dense global weight.
__kernel void linear_q5(__global const float *x, __global const uchar *p,
                        __global const float *bias, __global float *out,
                        int m, int n, int k, int has_bias) {
    int lx = get_local_id(0), ly = get_local_id(1), lane = ly*16 + lx;
    int m0 = get_group_id(1)*32, n0 = get_group_id(0)*32;
    __local float a[32][16], w[16][33];
    float acc[4][2] = {{0}};
    for (int t=0; t<k; t+=16) {
        for (int s=lane; s<32*16; s+=128) {
            int row = s/16, col = s%16;
            a[row][col] = m0+row < m ? x[(m0+row)*k+t+col] : 0.0f;
            w[col][row] = n0+row < n ? unpack(p, (n0+row)*k+t+col) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int z=0; z<16; ++z)
            for (int i=0; i<4; ++i)
                for (int j=0; j<2; ++j)
                    acc[i][j] = fma(a[ly+i*8][z], w[z][lx+j*16], acc[i][j]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i=0; i<4; ++i)
        for (int j=0; j<2; ++j) {
            int row=m0+ly+i*8, col=n0+lx+j*16;
            if (row<m && col<n) out[row*n+col] = acc[i][j] + (has_bias ? bias[col] : 0.0f);
        }
}
