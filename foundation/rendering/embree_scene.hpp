#pragma once
// Rigid visuals follow geom_xmat/geom_xpos. Deformable skin vertices are
// supplied by MuJoCo in world space and refitted whenever their bones move.
// CPU ray tracer. Coordinates in metres, RGB linear.
#include <embree3/rtcore.h>
#include <cmath>
#include <vector>
#include <thread>
#include <atomic>
#include <cstdlib>
#include <string>
static int renderThreads(int fallback = 8) {
 const char* raw = std::getenv("PSR_RENDER_THREADS");
 if (!raw) return fallback;
 char* end = nullptr;
 long count = std::strtol(raw, &end, 10);
 return (end != raw && !*end && count > 0 && count <= 256) ? int(count) : fallback;
}
#include <cstring>
#include <algorithm>
#include <cstdint>
using namespace std;
RTC_NAMESPACE_USE
struct P {
 float x,y,z;
 P operator*(float f)const{return {x*f,y*f,z*f};}
 P operator*(P b)const{return {x*b.x,y*b.y,z*b.z};}
 P operator+(P b)const{return {x+b.x,y+b.y,z+b.z};}
 P operator-(P b)const{return {x-b.x,y-b.y,z-b.z};}
 float dot(P b)const{return x*b.x+y*b.y+z*b.z;}
 P cross(P b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 P unit()const{return *this*(1/sqrtf(max(dot(*this),1.e-19f)));}
};
struct Face{int i,j,k;};
struct Map {
 const uint8_t *texels;
 int w,h;
 P value(int x,int y) const {
   const uint8_t *c=texels+(y*w+x)*3;
   return P{float(c[0]),float(c[1]),float(c[2])}*(1.f/255.f);
 }
 P read(float u,float v) const {
   float x=(u-floorf(u))*w-.5f,y=(v-floorf(v))*h-.5f;
   int ax=(int)floorf(x),ay=(int)floorf(y);
   float a=x-ax,b=y-ay;
   if(ax<0)ax+=w;if(ay<0)ay+=h;
   int bx=ax+1==w?0:ax+1,by=ay+1==h?0:ay+1;
   return (value(ax,ay)*(1-a)+value(bx,ay)*a)*(1-b)+(value(ax,by)*(1-a)+value(bx,by)*a)*b;
 }
};
static float linear(float u){
   return u*(u*(u*.305306011f+.682171111f)+.012522878f);
}
struct Mesh{
  P *pos,*norm,*uv; Face *ids,*nidx,*uidx; P albedo;float metal,rough;int tag;
  Map rgb,orm,normalMap;
  float pose[12];
  RTCGeometry instance; P axes[3];
  RTCScene skinScene;
  RTCGeometry skinMesh;
  P rotate(P a)const{return {axes[0].dot(a),axes[1].dot(a),axes[2].dot(a)};}
};
// A static sample is reusable only if *every* ray that affects it remains
// unobstructed by moving geometry. Per sensor sample record a primary ray,
// up to two clear shadow segments per light sample, and one reflection.
struct Segment {
 P p; float near; P d; float far;
};
struct Sample {
 P color,guide;
 int count,capacity;
 Segment *paths;
 void save(const RTCRay& r){
   // If more bounces are added later, fall back to the full scene.
   if(count<0||count>=capacity){count=-1;return;}
   paths[count++]={{r.org_x,r.org_y,r.org_z},r.tnear,{r.dir_x,r.dir_y,r.dir_z},r.tfar};
 }
 bool clear(RTCScene moving, RTCIntersectContext& ctx) const {
   if(count<0)return false;
   for(int i=0;i<count;i++){
     const Segment& a=paths[i];
     RTCRay r={a.p.x,a.p.y,a.p.z,a.near,a.d.x,a.d.y,a.d.z,0,a.far,~0u,0,0};
     rtcOccluded1(moving,&ctx,&r);
     if(r.tfar<0)return false;
   }
   return true;
 }
};
struct StaticView {
 vector<Sample> samples;
 vector<Segment> paths;
 P camera[4]; float focal;
 int w,h,samplesPerPixel,shadowRays;
 const P *lens;
 bool prepare(P* cam,float f,int width,int height,const P* grid,int spp,int rays){
   if(!samples.empty()&&w==width&&h==height&&focal==f&&lens==grid&&
      samplesPerPixel==spp&&shadowRays==rays&&!memcmp(camera,cam,sizeof(camera)))
     return false;
   w=width;h=height;focal=f;lens=grid;samplesPerPixel=spp;shadowRays=rays;
   memcpy(camera,cam,sizeof(camera));
   int capacity=spp*(2+2*rays);
   samples.resize(w*h);
   paths.resize(size_t(w)*h*capacity);
   for(size_t i=0;i<samples.size();i++){
     samples[i].count=0;
     samples[i].capacity=capacity;
     samples[i].paths=paths.data()+i*capacity;
   }
   return true;
 }
};
struct Scene{
 RTCDevice device;
 RTCScene world, fixed, moving;
 StaticView views[3];
 bool built=false;
 vector<Mesh> parts;
 P *env;
 Scene(P* h):env(h){
   device=rtcNewDevice(("threads="+to_string(renderThreads(7))).c_str());
   world=rtcNewScene(device);
   moving=rtcNewScene(device);
   rtcSetSceneFlags(moving,RTC_SCENE_FLAG_DYNAMIC);
   rtcSetSceneBuildQuality(moving,RTC_BUILD_QUALITY_LOW);
   // All fixed factory objects share a single static BVH. Splitting them
   // by material at the top level would cause many overlapping bounds.
   fixed=rtcNewScene(device);
   rtcSetSceneBuildQuality(fixed,RTC_BUILD_QUALITY_HIGH);
   rtcSetSceneFlags(world,RTC_SCENE_FLAG_DYNAMIC);
   rtcSetSceneBuildQuality(world,RTC_BUILD_QUALITY_LOW);
 }
 ~Scene(){rtcReleaseScene(moving);rtcReleaseScene(fixed);rtcReleaseScene(world);rtcReleaseDevice(device);}
};
static constexpr P white={1,1,1},zaxis={0,0,1},key={.408248f,-.408248f,.816497f},
                   rim={-.7071f,.5f,.5f}, fillLight={.90453f,.30151f,.30151f};
static float clip(float a){return min(1.f,max(a,0.f));}
static float sq(float x){return x*x;}
static float rnd(unsigned& a){a^=a<<13;a^=a>>17;a^=a<<5;return float(a>>8)/16777216.f;}
static float lobe(float x,float sharp){return 1.f/sq(1.f+sharp*(1.f-clip(x)));}
static P sample(P *map,int w,int h,float u,float v){
 float x=(u-floorf(u))*w,y=clip(v)*(h-1);int xi=min(w-1,(int)x), yi=(int)y;
 int i=(xi+1)%w, j=min(h-1,yi+1); float a=x-xi,b=y-yi;
 return (map[yi*w+xi]*(1-a)+map[yi*w+i]*a)*(1-b)+(map[j*w+xi]*(1-a)+map[j*w+i]*a)*b;
}
static P sky(Scene* s,P dir){
 if(!s->env)return P{.87f,.93f,1.f}*(.46f+.3f*dir.z);
 float u=atan2f(dir.y,dir.x)*.15915494f+.502f,v=acosf(clamp(dir.z,-1.f,1.f))*.31830989f;
 return sample(s->env,2048,1024,u,v);
}
static RTCRay ray(P p,P dir,float limit){return {p.x,p.y,p.z,.00004f,dir.x,dir.y,dir.z,0,limit,~0u,0,0};}
