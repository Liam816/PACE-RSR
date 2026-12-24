// Rigid visuals follow geom_xmat/geom_xpos. Deformable skin vertices are
// supplied by MuJoCo in world space and refitted whenever their bones move.
// CPU ray tracer. Coordinates in metres, RGB linear.
#include <embree3/rtcore.h>
#include <cmath>
#include <vector>
#include <thread>
#include <atomic>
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
   device=rtcNewDevice("threads=7");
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
static bool clear(Scene *s,RTCIntersectContext& ctx,Sample* trace,P p,P dir,float limit){
 RTCRay r=ray(p,dir,limit);
 rtcOccluded1(trace?s->fixed:s->world,&ctx,&r);
 if(trace&&r.tfar>0)trace->save(r);
 return r.tfar>0;
}
// Studio floor with etched joints and a gentle light falloff beyond the robot.
static P floorColor(Scene* s,RTCIntersectContext& ctx,Sample* trace,P eye,P dir,unsigned& seed,int rays,P& guide){
 const P haze={.515f,.557f,.61f};
 guide=haze;
 if(dir.z>=-.001f)return haze;
 P p=eye-dir*(eye.z/dir.z);
 float radius=sq(p.x-.5f)+sq(p.y);
 if(radius>240.f)return haze;
 float gx=abs(p.x+.2f-roundf(p.x+.2f)), gy=abs(p.y+.5f-roundf(p.y+.5f));
 float joint=min(gx,gy);
 float seam=1.f-.106f*clip(1.f-joint*445.f);
 float floor=.78f+.22f/(1.f+.16f*radius);
 float fade=clip(1.24f-(radius*.037f));
 guide=(P{.559f,.602f,.643f}*(floor*seam))*fade+haze*(1-fade);
 if(radius<7.5f){
   int count=rays;
   float ao=0.f,lit=0.f,seed1=rnd(seed),seed2=rnd(seed);
   for(int i=0;i<count;i++){
    float r=(i+seed1)/count,phi=6.2831853f*(seed2+.618034f*i),x=cosf(phi)*sqrtf(r),y=sinf(phi)*sqrtf(r);
    P a={x,y,sqrtf(1-r)};
    if(clear(s,ctx,trace,p,a,.835f))ao++;
    if(clear(s,ctx,trace,p,key+P{x*.29f,y*.29f,0},3.25f))lit++;
   }
   floor*=.185f+.48f*ao/count+.335f*lit/count;
 }
 return (P{.559f,.602f,.643f}*(floor*seam))*fade+haze*(1-fade);
}
static P shade(Scene*s,RTCIntersectContext& ctx,P start,P dir,unsigned& seed,int rays,int depth,P& guide,float sensor=0,Sample* trace=nullptr
#ifdef PSR_WRIST
                     ,const P* macroCam=nullptr
#endif
                     ){
 RTCRayHit h{};h.ray=ray(start,dir,50);h.hit.geomID=RTC_INVALID_GEOMETRY_ID;
 if(sensor>0)h.ray.tnear=sensor;
 rtcIntersect1(trace?s->fixed:s->world,&ctx,&h);
 if(trace)trace->save(h.ray);
 if(h.hit.geomID==RTC_INVALID_GEOMETRY_ID){
   if(depth)return dir.z<-.35f?P{.50f,.54f,.59f}:sky(s,dir);
   P floor=floorColor(s,ctx,trace,start,dir,seed,rays,guide);
   // Blend the existing workshop HDR into distant scenery only. No proxy
   // geometry changes near-field visibility or the collision model.
   if(sensor>.01f && s->env && dir.z>-.32f){
     float a=clip((dir.z+.32f)*6.f);a=a*a*(3-2*a);
     P room=sky(s,dir)*.151f+P{.224f,.246f,.278f};
     guide=room*a+guide*(1-a);
     return room*a+floor*(1-a);
   }
   return floor;
 }
 const auto& m=s->parts[trace||h.hit.instID[0]==0 ? h.hit.geomID : h.hit.instID[0]-1];int id=h.hit.primID;
 P p=start+dir*h.ray.tfar;
 auto interp=[&](const P* a, Face face){return a[face.i]*(1-h.hit.u-h.hit.v)+a[face.j]*h.hit.u+a[face.k]*h.hit.v;};
 P n=m.rotate(interp(m.norm,m.nidx[id])).unit(),ng=m.rotate(P{h.hit.Ng_x,h.hit.Ng_y,h.hit.Ng_z}).unit();
 if(ng.dot(dir)>0)ng=ng*-1;
 if(n.dot(ng)<0)n=n*-1;
 P base=m.albedo;
 float rough=m.rough, metal=m.metal;
 if(m.rgb.texels && m.uidx){
   Face uvFace=m.uidx[id];
   P st=interp(m.uv,uvFace);
   P c=m.rgb.read(st.x,st.y);
   base=base*P{linear(c.x),linear(c.y),linear(c.z)};
   if(m.orm.texels){
     P orm=m.orm.read(st.x,st.y);
     metal=orm.z; rough=orm.y;
   }
   if(m.normalMap.texels && !depth){
     Face f=m.ids[id];
     P a=m.uv[uvFace.j]-m.uv[uvFace.i],b=m.uv[uvFace.k]-m.uv[uvFace.i];
     float det=a.x*b.y-b.x*a.y;
     if(abs(det)>1e-14f){
       P edge=m.pos[f.j]-m.pos[f.i],other=m.pos[f.k]-m.pos[f.i];
       float sign=det>0 ? 1.f : -1.f;
       P t=m.rotate(edge*b.y-other*a.y)*sign;
       t=(t-n*t.dot(n)).unit();
       P y=n.cross(t)*sign;
       P delta=m.normalMap.read(st.x,st.y)*2.f-white;
       n=(n*delta.z+(t*delta.x+y*delta.y)*.65f).unit();
     }
   }
 }
 if(m.tag==2){
   float grain=.5f*sinf(5370*p.x+1.3f*sinf(243*p.y))+.22f*sinf(1617*p.x+12*sinf(8*p.y))+.23f*sinf(8511*p.x+15*p.y);
   n=(n+P{grain*.022f,0,0}).unit();base=base*(1+.027f*grain);
 }
 if(m.tag==3)return guide=base*1.3f+P{.08f,.18f,.12f};
 if(depth)return base*(.37f+.45f*clip(key.dot(n))+.21f*clip(rim.dot(n)));
 P bias=p+ng*.000075f;
 P t=(abs(n.z)>.93f?P{1,0,0}:zaxis).cross(n).unit(),b=n.cross(t);
 float ao=0,lit=0;
 float phase=rnd(seed),shift=rnd(seed);
 for(int i=0;i<rays;i++){
   float u=(i+shift)/rays,phi=6.2831853f*(phase+.618034f*i),x=cosf(phi)*sqrtf(u),y=sinf(phi)*sqrtf(u);
   P d=t*x+b*y+n*sqrtf(1-u);
   if(d.dot(ng)>.0f&&clear(s,ctx,trace,bias,d,.075f+.35f*sq(rnd(seed))))ao++;
   d=key+P{x*.36f,y*.31f,.06f*y};
   if(n.dot(d)>0&&clear(s,ctx,trace,bias,d,3.5f))lit+=n.dot(d);
 }
 ao/=rays;lit/=rays;
 P ambient=(P{.265f,.294f,.34f}*(1.f+.28f*n.z)+P{.255f,.25f,.24f}*clip(fillLight.dot(n))+P{.40f,.42f,.457f}*clip(rim.dot(n)));
 P bounce=ambient*(.145f+.855f*ao);
 P sunlight={.57f,.547f,.527f};
 P direct=sunlight*lit;
 P diffuse=base*(bounce+direct)*(1.f-.74f*metal);
 P ref=dir-n*(2*n.dot(dir));
 float cosEye=clip(-dir.dot(n)),F=powf(1-cosEye,5.f);
 float rough2=rough*rough;
 float sharp=8.f/max(.049f,rough2);
 float specKey=1.7f*lobe(ref.dot(key),.50f*sharp);
 float specEnv=1.5f*lobe(ref.dot(fillLight),.64f*sharp)+1.8f*lobe(ref.dot(rim),.61f*sharp);
 P bands=white*(specKey*lit+specEnv*ao);
 P reflection=P{.23f,.285f,.35f}*(.9f+.55f*ref.z);
 if(metal>.08f||F>.12f||m.tag==1){
   P light=sky(s,ref);
   reflection=reflection*.48f+light*.58f;
   if((m.tag==2 && n.z>.88f) || (m.tag==4 && n.z>.0f)){
     float angle=rnd(seed)*6.2831853f,phi=sqrtf(rnd(seed));
     P d=(ref+t*(cosf(angle)*phi*rough2*.58f)+b*(sinf(angle)*phi*rough2*.58f)).unit();
     float weight=m.tag==2?.43f:.62f;
     reflection=reflection*(1-weight)+shade(s,ctx,bias,d,seed,1,1,guide,0,trace)*weight;
   }
 }
#ifdef PSR_WRIST
 // A small, camera-mounted softbox illuminates the folds in the inspection
 // camera only. Its contribution falls off with distance from the lens.
 if(macroCam){
   P keyDir=(dir*(-1.f)-macroCam[1]*.75f-macroCam[2]*.88f).unit();
   P strip=(dir*(-1.f)+macroCam[1]*1.25f-macroCam[2]*.25f).unit();
   float ndv=clip(-dir.dot(n));
   float falloff=1.f/(1+sq(h.ray.tfar/.165f));
   P panel=base*(.5f*clip(keyDir.dot(n))+.20f*clip(strip.dot(n))+.24f*ndv);
   P gloss=white*(.116f*lobe(ref.dot(keyDir),12.f)+.060f*lobe(ref.dot(strip),16.f));
   P soft=(panel*(1.f-.72f*metal)+gloss)*falloff;
   diffuse=diffuse*.72f+soft;
   guide=base*(.18f+.27f*ndv)+soft+white*.036f;
   P spec=(reflection+bands)*((.035f+.09f*F)*(.33f+.67f*ao));
   return diffuse+spec;
 }
#endif
 P f0=white*(.037f*(1-metal))+base*metal;
 P fres=f0+(white-f0)*(F*.68f);
 // Unoccluded radiance guides the filter, preserving high-frequency UV
 // details while only smoothing the sampled light transport ratios.
 float ndotl=clip(n.dot(key));
 guide=base*(ambient+sunlight*ndotl)*(1.f-.74f*metal)
       +(reflection+white*(specKey*ndotl+specEnv))*fres*(1.f-.79f*rough2);
 return diffuse+(reflection+bands)*fres*((1-.79f*rough2)*(.20f+.80f*ao));
}
static uint8_t display(float x){
 x=max(0.f,x*1.055f);
 if(x>.705f)x=1.f-.295f/(1+(x-.705f)/.295f);
 return uint8_t(255*clip(1.055f*powf(x,1.f/2.4f)-.055f)+.5f);
}
extern "C" Scene* startScene(P* h){return new Scene(h);}
extern "C" void endScene(Scene*s){delete s;}
extern "C" void add(Scene* s,P* v,P* normal,P* uv,int nv,Face* idx,Face* nidx,Face* uidx,int nf,float* mat,
  const uint8_t *rgb,const uint8_t *orm,const uint8_t *normalMap,int tw,int th,int mode){
 bool stationary=mode>0, skin=mode<0;
 RTCScene sub=stationary?s->fixed:rtcNewScene(s->device);
 RTCGeometry mesh=rtcNewGeometry(s->device,RTC_GEOMETRY_TYPE_TRIANGLE);
 if(skin){
   rtcSetSceneFlags(sub,RTC_SCENE_FLAG_DYNAMIC);
   rtcSetSceneBuildQuality(sub,RTC_BUILD_QUALITY_LOW);
   rtcSetGeometryBuildQuality(mesh,RTC_BUILD_QUALITY_REFIT);
 }
 rtcSetSharedGeometryBuffer(mesh,RTC_BUFFER_TYPE_VERTEX,0,RTC_FORMAT_FLOAT3,v,0,sizeof(P),nv);
 rtcSetSharedGeometryBuffer(mesh,RTC_BUFFER_TYPE_INDEX,0,RTC_FORMAT_UINT3,idx,0,sizeof(Face),nf);
 unsigned int k=s->parts.size();
 rtcCommitGeometry(mesh);rtcAttachGeometryByID(sub,mesh,k);rtcReleaseGeometry(mesh);
 RTCGeometry inst=nullptr;
 if(!stationary){
 rtcCommitScene(sub);
 inst=rtcNewGeometry(s->device,RTC_GEOMETRY_TYPE_INSTANCE);
 rtcSetGeometryInstancedScene(inst,sub);
 rtcReleaseScene(sub);
 rtcAttachGeometryByID(s->world,inst,k+1);
 rtcAttachGeometryByID(s->moving,inst,k+1);
 rtcReleaseGeometry(inst);
 }
 s->parts.resize(k+1);
 s->parts[k]={v,normal,uv,idx,nidx,uidx,{mat[0],mat[1],mat[2]},mat[3],mat[4],int(mat[5]),
                {rgb,tw,th},{orm,tw,th},{normalMap,tw,th},{},inst,{},
                skin?sub:nullptr,skin?mesh:nullptr};
}
// The scene instance owns the child scene, which in turn owns the mesh.
extern "C" void refitSkin(Scene* s,int id){
 auto &a=s->parts.at(id);
 rtcUpdateGeometryBuffer(a.skinMesh,RTC_BUFFER_TYPE_VERTEX,0);
 rtcCommitGeometry(a.skinMesh);
 rtcCommitScene(a.skinScene);
 // Force a fresh instance commit even for a stationary mounting plate.
 memset(a.pose,0,sizeof(a.pose));
}
// Optional per-pixel subrays in optical coordinates support calibrated lenses.
extern "C" void paintRays(Scene *s,int w,int h,P* cam,float focal,int spp,int rays,float *poses,uint8_t* out,const P* lens,int view){
 bool update=false;
 if(!s->built){
   rtcCommitScene(s->fixed);
   RTCGeometry fixed=rtcNewGeometry(s->device,RTC_GEOMETRY_TYPE_INSTANCE);
   rtcSetGeometryInstancedScene(fixed,s->fixed);
   rtcCommitGeometry(fixed);rtcAttachGeometryByID(s->world,fixed,0);
   rtcReleaseGeometry(fixed);
   s->built=true;update=true;
 }
 for(size_t k=0;k<s->parts.size();k++){
   auto &a=s->parts[k];float* M=poses+12*k;
   if(!a.instance){
     a.axes[0]={1,0,0};a.axes[1]={0,1,0};a.axes[2]={0,0,1};continue;
   }
   if(!memcmp(a.pose,M,sizeof(a.pose)))continue;
   memcpy(a.pose,M,sizeof(a.pose));update=true;
   for(int j=0;j<3;j++)a.axes[j]={M[j*4],M[j*4+1],M[j*4+2]};
   rtcSetGeometryTransform(a.instance,0,RTC_FORMAT_FLOAT3X4_ROW_MAJOR,M);
   rtcCommitGeometry(a.instance);
 }
 if(update){
   rtcCommitScene(s->world);
   rtcCommitScene(s->moving);
 }
 StaticView* cache=spp<=2&&rays<=2&&view>=0&&view<3 ? &s->views[view] : nullptr;
 bool init=cache&&cache->prepare(cam,focal,w,h,lens,spp,rays);
 vector<P> guide(w*h),ratio(w*h),tmp(w*h);
 atomic_int yNext{0};vector<thread> pool;
 for(int thr=0;thr<8;thr++)pool.emplace_back([&](){
   RTCIntersectContext ctx;rtcInitIntersectContext(&ctx);
   for(int j;(j=yNext++)<h;){
    for(int i=0;i<w;i++){
     int id=j*w+i;
     P color,ref;
     auto pixel=[&](Sample* trace){
       unsigned seed=127773u*id+249715u;
       color={};ref={};rnd(seed);
       for(int k=0;k<spp;k++){
         P d;
         if(lens){
           P a=lens[id*spp+k];
           if(a.dot(a)<.5f)continue;
           d=cam[1]*a.x+cam[2]*a.y+cam[3]*a.z;
         }else{
           float x=(i+(k+.5f)/spp-w*.5f)/focal;
           float y=(j+fmodf((k+.5f)*(spp==4?3.f:5.f)/spp,1.f)-h*.5f)/focal;
           d=(cam[3]+cam[1]*x+cam[2]*y).unit();
         }
         P unlit={};
         color=color+shade(s,ctx,cam[0],d,seed,rays,0,unlit,lens?focal:0.f,trace
#ifdef PSR_WRIST
                          ,view==-2?cam:nullptr
#endif
                          );
         ref=ref+unlit;
       }
     };
     if(cache){
       auto& sample=cache->samples[id];
       if(init){
         pixel(&sample);
         sample.color=color;
         sample.guide=ref;
       }
       if(sample.clear(s->moving,ctx)){
         color=sample.color;
         ref=sample.guide;
       }else pixel(nullptr);
     }else pixel(nullptr);
     float scale=(lens?1.f:1-.158f*(sq((i-.5f*w)/w)+sq((j-.5f*h)/h)))/spp;
     ref=ref*scale;
     color=color*scale;
     guide[id]=ref;
     ratio[id]={(color.x+.001f)/(ref.x+.001f),(color.y+.001f)/(ref.y+.001f),
                (color.z+.001f)/(ref.z+.001f)};
    }
   }
 });
 for(auto& t:pool)t.join();
 // Spatial filter only. The validated static paths have no temporal history.
 // Two orthogonal passes preserve the determinism of random-access playback.
 int radius=spp*rays<3 ? 5 : 3;
 for(int pass=0;pass<2;pass++){
   yNext=0;
   pool.clear();
   for(int thr=0;thr<8;thr++)pool.emplace_back([&](){
     for(int j;(j=yNext++)<h;){
       for(int i=0;i<w;i++){
         int id=j*w+i;
         P ref=guide[id];
         P sum=ratio[id];
         float count=1;
         for(int sign:{-1,1}){
            int limit=pass ? (sign<0?j:h-j-1) : (sign<0?i:w-i-1);
            for(int k=1;k<=min(limit,radius);k++){
              int p=id+sign*k*(pass?w:1);
              P diff=guide[p]-ref;
#ifdef PSR_WRIST
              float a=1.f/(1.f+k*k*(radius==5?.05f:.14f)+diff.dot(diff)*(view==-2?480.f:24.f));
#else
              float a=1.f/(1.f+k*k*(radius==5?.05f:.14f)+diff.dot(diff)*24.f);
#endif
              sum=sum+ratio[p]*a;
              count+=a;
            }
         }
         if(!pass) tmp[id]=sum*(1.f/count);
         else {
           P color=(ref+white*.001f)*sum*(1.f/count)-white*.001f;
           out[3*id]=display(color.x);out[3*id+1]=display(color.y);out[3*id+2]=display(color.z);
         }
       }
     }
   });
   for(auto& t:pool)t.join();
   ratio.swap(tmp);
 }
}
