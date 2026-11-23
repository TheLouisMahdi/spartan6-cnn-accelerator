/* Same OMZ graph, ARMv7-A FP32 NEON; no host inference library is used. */
#include <arm_neon.h>
#include <stdint.h>
#include "weights.h"

static float a[9000] __attribute__((aligned(16)));
static float b[9000] __attribute__((aligned(16)));

__attribute__((noinline)) void prepare(const uint8_t *pixels) {
    for (int i=0;i<3072;i+=16) {
        uint8x16_t bytes=vld1q_u8(pixels+i);
        uint16x8_t lo=vmovl_u8(vget_low_u8(bytes)), hi=vmovl_u8(vget_high_u8(bytes));
        vst1q_f32(b+i,vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))),vdupq_n_f32(127.f)),1.f/255.f));
        vst1q_f32(b+i+4,vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))),vdupq_n_f32(127.f)),1.f/255.f));
        vst1q_f32(b+i+8,vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))),vdupq_n_f32(127.f)),1.f/255.f));
        vst1q_f32(b+i+12,vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))),vdupq_n_f32(127.f)),1.f/255.f));
    }
}

static void conv(const float *src,float *dst,int size,int inputs,int outputs,int kernel,int out,
                 const float *weight,const float *bias) {
    for (int oc=0;oc<outputs;oc++) for(int y=0;y<out;y++) {
        int x=0;
        /* Four independent accumulators hide NEON multiply-accumulate dependencies. */
        for(;x+15<out;x+=16) {
            float32x4_t s0=vdupq_n_f32(bias[oc]),s1=s0,s2=s0,s3=s0;
            int wi=oc*inputs*kernel*kernel;
            for(int ic=0;ic<inputs;ic++) for(int ky=0;ky<kernel;ky++) for(int kx=0;kx<kernel;kx++) {
                const float *v=src+ic*size*size+(y+ky)*size+x+kx;
                float32x4_t w=vdupq_n_f32(weight[wi++]);
                s0=vmlaq_f32(s0,vld1q_f32(v),w);
                s1=vmlaq_f32(s1,vld1q_f32(v+4),w);
                s2=vmlaq_f32(s2,vld1q_f32(v+8),w);
                s3=vmlaq_f32(s3,vld1q_f32(v+12),w);
            }
            float *p=dst+oc*out*out+y*out+x;
            vst1q_f32(p,s0);vst1q_f32(p+4,s1);vst1q_f32(p+8,s2);vst1q_f32(p+12,s3);
        }
        for(;x+3<out;x+=4) {
            float32x4_t sum=vdupq_n_f32(bias[oc]);
            int wi=oc*inputs*kernel*kernel;
            for(int ic=0;ic<inputs;ic++) for(int ky=0;ky<kernel;ky++) for(int kx=0;kx<kernel;kx++)
                sum=vmlaq_n_f32(sum,vld1q_f32(src+ic*size*size+(y+ky)*size+x+kx),weight[wi++]);
            vst1q_f32(dst+oc*out*out+y*out+x,sum);
        }
        for(;x<out;x++) {
            float sum=bias[oc];int wi=oc*inputs*kernel*kernel;
            for(int ic=0;ic<inputs;ic++) for(int ky=0;ky<kernel;ky++) for(int kx=0;kx<kernel;kx++)
                sum+=src[ic*size*size+(y+ky)*size+x+kx]*weight[wi++];
            dst[oc*out*out+y*out+x]=sum;
        }
    }
}

static void pool_relu(const float *src,float *dst,int channels,int size) {
    int out=size/2;
    for(int c=0;c<channels;c++)for(int y=0;y<out;y++)for(int x=0;x<out;x++) {
        const float *p=src+c*size*size+2*y*size+2*x;
        float value=0.f;
        if(p[0]>value)value=p[0];if(p[1]>value)value=p[1];
        if(p[size]>value)value=p[size];if(p[size+1]>value)value=p[size+1];
        dst[c*out*out+y*out+x]=value;
    }
}

__attribute__((noinline)) void cnn(float *output) {
    conv(b,a,32,3,10,3,30,w0,b0);pool_relu(a,b,10,30);
    /* The 13th conv2 row/column is discarded by floor pooling; skip that unused work. */
    conv(b,a,15,10,20,3,12,w1,b1);pool_relu(a,b,20,12);
    conv(b,a,6,20,50,3,4,w2,b2);
    conv(a,b,4,50,2,1,4,w3,b3);
    for(int c=0;c<2;c++) {
        float value=b[c*16];
        for(int i=1;i<16;i++)if(b[c*16+i]>value)value=b[c*16+i];
        output[1-c]=value; /* Native CLOSED,OPEN -> public OPEN,CLOSED. */
    }
}

void infer(const uint8_t *pixels,float *output) { prepare(pixels);cnn(output); }
