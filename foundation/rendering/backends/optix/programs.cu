// All primary and secondary traces originate in raygen. There is no recursive
// trace from a hit program. Five words encode a closest-hit triangle.
#include <cuda_runtime.h>
#include "abi.h"

extern "C" {
__constant__ Params psr;
}

constexpr unsigned MISS = ~0u;
extern "C" __global__ void __miss__empty() {
    optixSetPayload_0(MISS);
}
extern "C" __global__ void __closesthit__mesh() {
    const float2 uv = optixGetTriangleBarycentrics();
    optixSetPayload_0(optixGetInstanceId());
    optixSetPayload_1(optixGetPrimitiveIndex());
    optixSetPayload_2(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_3(__float_as_uint(uv.x));
    optixSetPayload_4(__float_as_uint(uv.y));
}
struct Hit {
    unsigned part, triangle;
    float t,u,v;
    RT P interpolate(const P* a, Face f) const {
        return a[f.i]*(1-u-v)+a[f.j]*u+a[f.k]*v;
    }
    RT P geometric(const Mesh& m) const {
        Face f=m.ids[triangle];
        return m.rotate((m.pos[f.j]-m.pos[f.i]).cross(m.pos[f.k]-m.pos[f.i])).unit();
    }
};

RT bool hit(Hit& h,P origin,P dir,float lo,float hi,unsigned mask=MOVING) {
    // The calibrated fisheye supplies zero vectors outside its aperture.
    if(!psr.world || !(dir.dot(dir)>0.f) || !(hi>lo)) return false;
    unsigned part=MISS,tri=0,d=0,u=0,v=0;
    optixTrace(psr.world,origin.vec(),dir.vec(),lo,hi,0.f,OptixVisibilityMask(mask),
               OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,part,tri,d,u,v);
    if(part==MISS) return false;
    h={part,tri,__uint_as_float(d),__uint_as_float(u),__uint_as_float(v)};
    return true;
}

RT bool visible(P origin,P dir,float hi,unsigned mask=MOVING) {
    if(!psr.world || !(dir.dot(dir)>0.f) || !(hi>.00004f)) return true;
    unsigned id=0;
    optixTrace(psr.world,origin.vec(),dir.vec(),.00004f,hi,0.f,OptixVisibilityMask(mask),
               OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT |
               OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,id);
    return id==MISS;
}

static __device__ __constant__ P white={1,1,1},zaxis={0,0,1},key={.408248f,-.408248f,.816497f},
                                rim={-.7071f,.5f,.5f}, fillLight={.90453f,.30151f,.30151f};
RT float clip(float a){return fminf(1.f,fmaxf(a,0.f));}
RT float sq(float x){return x*x;}
RT float rnd(unsigned& a){a^=a<<13;a^=a>>17;a^=a<<5;return float(a>>8)/16777216.f;}
RT float lobe(float x,float sharp){return 1.f/sq(1.f+sharp*(1.f-clip(x)));}
RT float linear(float u){return u*(u*(u*.305306011f+.682171111f)+.012522878f);}
RT P sky(P dir) {
    const P* map=psr.env;
    if(!map) return P{.87f,.93f,1.f}*(.46f+.3f*dir.z);
    float u=atan2f(dir.y,dir.x)*.15915494f+.502f,v=acosf(fminf(1.f,fmaxf(-1.f,dir.z)))*.31830989f;
    constexpr int w=2048,h=1024;
    float x=(u-floorf(u))*w,y=clip(v)*(h-1);
    int xi=min(w-1,(int)x),yi=(int)y,i=(xi+1)%w,j=min(h-1,yi+1);
    float a=x-xi,b=y-yi;
    return (map[yi*w+xi]*(1-a)+map[yi*w+i]*a)*(1-b)+(map[j*w+xi]*(1-a)+map[j*w+i]*a)*b;
}

#include "preview.cuh"
#ifdef PSR_SCENE_MATERIALS
#include <psr_materials.cuh>
#endif

extern "C" __global__ void __raygen__main() {
    uint3 at = optixGetLaunchIndex();
    int i = at.y * psr.width + at.x;
    switch (psr.pass) {
    case RANGE: {
        Hit h;
        const bool found=hit(h,psr.eye,psr.dirs[i],.055f,3.f);
        psr.ids[i]=found?int(h.part):-1;
        psr.dist[i]=found?h.t:10.f;
        break;
    }
    case SHADE:
#ifdef PSR_SCENE_MATERIALS
        scene_shade(i);
#endif
        break;
    case PREVIEW:
        preview(i,at.x,at.y);
        break;
    case HORIZONTAL:
    case VERTICAL:
        filter_preview(i,at.x,at.y,psr.pass==VERTICAL);
        break;
    }
}
