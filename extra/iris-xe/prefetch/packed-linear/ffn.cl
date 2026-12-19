// Reuse the verified Q5_K unpack and its FP16 rounding behavior.
#include "q5.cl"

__kernel void decode_ffn(__global const uchar *packed, __global float *dense, int bits) {
    int i = get_global_id(0);
    if (bits == 5) {
        dense[i] = unpack(packed, i);
    } else if (bits == 6) {
        int j = i & 255, half_block = j >> 7, quarter = (j >> 5) & 3;
        __global const uchar *p = packed + (i >> 8)*210;
        int low = (p[half_block*64 + (j & 63)] >> ((quarter >> 1)*4)) & 15;
        int high = (p[128 + half_block*32 + (j & 31)] >> (quarter*2)) & 3;
        int val = (low | (high << 4)) - 32;
        half d = *((__global const half*)(p+208));
        half scale = d * (half)as_char(p[192 + (j >> 4)]);
        dense[i] = (float)(half)(scale * (half)val);
    } else {
        __global const uchar *p = packed + (i >> 5)*34;
        half d = *((__global const half*)p);
        dense[i] = (float)(half)(d * (half)as_char(p[2+(i & 31)]));
    }
}
