#pragma once
// Shared value types for the OptiX host and device programs. Pointers in
// Params and Mesh always address device memory. All transforms are row-major.
#include <optix.h>
#include <stdint.h>

#ifdef __CUDACC__
#define RT __device__ __forceinline__
#else
#define RT inline
#endif

struct P {
    float x,y,z;
#ifdef __CUDACC__
    RT P operator*(float f)const{return {x*f,y*f,z*f};}
    RT P operator*(P b)const{return {x*b.x,y*b.y,z*b.z};}
    RT P operator+(P b)const{return {x+b.x,y+b.y,z+b.z};}
    RT P operator-(P b)const{return {x-b.x,y-b.y,z-b.z};}
    RT float dot(P b)const{return x*b.x+y*b.y+z*b.z;}
    RT P cross(P b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    RT P unit()const{return *this*(1/sqrtf(fmaxf(dot(*this),1.e-19f)));}
    RT float3 vec()const{return make_float3(x,y,z);}
#endif
};
struct Face { int i,j,k; };
struct Map {
    const uint8_t *texels;
    int w,h;
#ifdef __CUDACC__
    RT P get(int x,int y)const {
        const auto* c=texels+3*(y*w+x);
        return P{float(c[0]),float(c[1]),float(c[2])}*(1.f/255.f);
    }
    RT P read(float u,float v)const {
        float x=(u-floorf(u))*w-.5f,y=(v-floorf(v))*h-.5f;
        int ax=(int)floorf(x),ay=(int)floorf(y);
        float a=x-ax,b=y-ay;
        if(ax<0) ax+=w;
        if(ay<0) ay+=h;
        int bx=ax+1==w?0:ax+1,by=ay+1==h?0:ay+1;
        return (get(ax,ay)*(1-a)+get(bx,ay)*a)*(1-b)+(get(ax,by)*(1-a)+get(bx,by)*a)*b;
    }
#endif
};
struct Mesh {
    P *pos,*norm,*uv;
    Face *ids,*nidx,*uidx;
    P albedo;
    float metal,rough;
    int tag;
    Map rgb,orm,normalMap;
    P axes[3];
#ifdef __CUDACC__
    RT P rotate(P a)const{
        return {axes[0].dot(a),axes[1].dot(a),axes[2].dot(a)};
    }
#endif
};
struct Pixel { P rgb; float alpha; };
struct Surface { float dist,reflectance; };
struct Frame { P centre,x,y,z; };
enum Pass : unsigned { RANGE, SHADE, PREVIEW, HORIZONTAL, VERTICAL };
enum Visibility : unsigned { MOVING=1, FIXED=2, ALL=MOVING|FIXED };
struct Params {
    OptixTraversableHandle world;
    const Mesh* parts;
    const P* env;
    Pass pass;
    unsigned width,height;
    P eye;
    const P *dirs,*sub;
    int *ids;
    float *dist;
    // Scene-defined shading pass. Base scenes need only the preview pass.
    const uint8_t *active;
    const int *materials;
    Frame frame;
    const Surface *surface;
    const P *plate;
    Pixel *image;
    P *delta;
    float *shadow;
    bool scanned;
    P half;
    // Default camera and guide buffers.
    P cam[4];
    int spp,rays;
    float focal;
    bool wrist;
    P *guide,*ratio,*tmp;
    uint8_t *out;
};
static_assert(sizeof(P)==12 && sizeof(Face)==12 && sizeof(Pixel)==16);
