#include "materials.hpp"

namespace photo {
extern "C" void rangePass(Scene* s,const float* poses,const P* eye,const P* rays,float* dist,int* ids){
 sync(s,poses);
 rows([&](auto &ctx,int i){
    RTCRayHit h{};
    bool visible=hit(s,ctx,h,*eye,rays[i],.055f,3.f);
    ids[i]=visible?int(h.hit.instID[0])-1:-1;
    dist[i]=visible?h.ray.tfar:10.f;
 });
}
extern "C" void photoPass(Scene *s,const P* eye,const P* dirs,const P* sub,
 const uint8_t* active,const int* materials,const Box* box,const Deck* table,
 const P* plate,Pixel* image,P* delta,float* shadow) {
 rows([&](auto &ctx,int i){
    unsigned seed=0x7e0abc93u^((i+1)*0x9e3779b9u);
    Pixel hitColor{};
    if(active[i]){
       for(int k=0;k<4;k++){
          RTCRayHit h{};
          auto dir=sub[4*i+k];
          if(!hit(s,ctx,h,*eye,dir,.055f,3.f))continue;
          int mat=materials[h.hit.instID[0]-1];
          P color=paint(s,ctx,h,*eye,dir,*box,mat,seed,k);
          hitColor.rgb=hitColor.rgb+color*.25f;
          hitColor.alpha+=.25f;
       }
    }
    image[i]=hitColor;
    delta[i]={}; shadow[i]=1;
    if(table[i].dist>3.f||hitColor.alpha==1)return;
    P p=*eye+dirs[i]*table[i].dist;
    P q=box->local(p);
    float gap=max(-q.z-.09603f,0.f);
    float edge=max(0.f,max(abs(q.x)-.22633f,abs(q.y)-.16807f));
    float d=sqrtf(edge*edge+gap*gap);
    shadow[i]=1-.61f*expf(-d*345)-.21f*expf(-d*36);
    delta[i]=steel(s,ctx,materials,p,dirs[i],plate[i],seed)*table[i].reflectance;
 });
}
} // namespace photo
