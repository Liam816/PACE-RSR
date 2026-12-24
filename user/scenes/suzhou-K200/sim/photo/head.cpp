// The fixed head-camera extension uses the exact same mesh, material and skin
// buffers as v1. Only the moving-object BVH is needed in this calibrated view.
#include "../../../../../foundation/rendering/camera.cpp"
namespace photo {
static void sync(Scene *s, const float *poses) {
 for(size_t k=0;k<s->parts.size();k++){
    auto &a=s->parts[k]; const float *M=poses+12*k;
    if(!a.instance || !memcmp(a.pose,M,sizeof(a.pose))) continue;
    memcpy(a.pose,M,sizeof(a.pose));
    for(int j=0;j<3;j++)a.axes[j]={M[j*4],M[j*4+1],M[j*4+2]};
    rtcSetGeometryTransform(a.instance,0,RTC_FORMAT_FLOAT3X4_ROW_MAJOR,M);
    rtcCommitGeometry(a.instance);
 }
 rtcCommitScene(s->moving);
}
static bool hit(Scene *s,RTCIntersectContext &ctx,RTCRayHit &h,P start,P dir,float near, float far){
 h.ray=ray(start,dir,far);
 h.ray.tnear=near;
 h.hit.geomID=RTC_INVALID_GEOMETRY_ID;
 rtcIntersect1(s->moving,&ctx,&h);
 return h.hit.geomID!=RTC_INVALID_GEOMETRY_ID;
}
template<typename Fn> void rows(Fn fn) {
 atomic_int next{0};
 auto work=[&](){
    RTCIntersectContext ctx;rtcInitIntersectContext(&ctx);
    for(int y;(y=next++)<480;)
       for(int x=0;x<640;x++)fn(ctx,640*y+x);
 };
 vector<thread> threads;
 for(int k=1;k<8;k++)threads.emplace_back(work);
 work();
 for(auto& t:threads)t.join();
}
extern "C" void rangePass(Scene* s,const float* poses,const P* eye,const P* rays,float* dist,int* ids){
 sync(s,poses);
 rows([&](auto &ctx,int i){
    RTCRayHit h{};
    bool visible=hit(s,ctx,h,*eye,rays[i],.055f,3.f);
    ids[i]=visible?int(h.hit.instID[0])-1:-1;
    dist[i]=visible?h.ray.tfar:10.f;
 });
}
} // namespace photo

namespace photo {
// Coefficients are fitted in camera code values for this specific view, not
// absolute radiometry. Keep reflected highlights above white until compositing.
enum Finish { DEFAULT, ENAMEL, BLUE, RUBBER, ALLOY, CHROME, PEARL, SILICONE, PAPER };
struct Box {
 P centre, x,y,z;
 P local(P p)const{
    auto v=p-centre;
    return {v.dot(x),v.dot(y),v.dot(z)};
 }
};
static float gauss(float d){return expf(-d*d);}
static float smooth(float v){v=clip(v);return v*v*(3-2*v);}
static float visible(Scene *s,RTCIntersectContext &c,P p,P d,float dist){
 RTCRay r=ray(p,d,dist);
 rtcOccluded1(s->moving,&c,&r);
 return r.tfar>0?1.f:0.f;
}
static const P lamp=P{.762f,.080f,.646f}.unit();
// Linear fluorescent fittings and windows seen in small polished surfaces.
static float softbox(P r){
 float tubes=gauss((r.y-.084f)*22)+.74f*gauss((r.y+.54f)*17)+.8f*gauss((r.y-.60f)*21);
 return tubes*smooth(4*(r.z-.22f))+.86f*gauss((r.x+.44f)*36)*smooth(8*(r.z-.46f))
       +.54f*gauss((r.z-.09f)*14)*smooth(3*(r.y-.25f));
}
static float spot(P p){return gauss((p.y-.566f)*3.42f);}
static P carton(const Mesh& m,P uv,P n,P p,P dir,const Box& box,float ao,float lit,float rear) {
 P loc=box.local(p);
 P dye=m.rgb.texels?m.rgb.read(uv.x,uv.y)*255.f:P{177,139,99};
 float x=loc.x,y=loc.y,z=loc.z;
 float top=clip(n.dot(box.z));
 float centre=spot(p), warm=gauss((box.centre.y-.51f)*3.f);
 // Folded lip, the slight split of the two flaps and compressed paper edges.
 float w=min(.22634f-abs(x),.16807f-abs(y));
 float fold=1-(1-top)*(.48f*gauss((z-.087f)*660)+.33f*gauss((z+.089f)*630));
 fold*=1-.27f*gauss((w-.0036f)*720)*top;
 fold+=.14f*gauss((w-.0011f)*900)*top;
 // Creased corrugation at the ends and a broken dark seam below the flap.
 float end=abs(n.dot(box.x));
 float wrinkle=sin(57*x+33*y)+.56f*sin(264*x+75*y);
 float flap=gauss((z-.089f+.00136f*wrinkle)*460);
 float cuff=gauss((abs(y)-.117f+.0025f*wrinkle)*420)*end;
 fold+=(1-top)*(.088f*cuff-.43f*flap+.21f*gauss((z-.084f)*530));
 fold*=1-.063f*gauss((abs(y)-.124f)*260)*end;
 fold*=1-.17f*gauss((abs(x)-.213f)*620)*top;
 float rib=1+.009f*sinf(916*x+38*y)+.010f*sinf(637*y);
 float up=smooth((top-.43f)*2.4f);
 float side=.695f+.067f*n.y+.057f*n.x+.046f*centre+.045f*clip(.5f-6*z);
 side+=.028f*end-.046f*(1-end)*warm;
 // Diffuse bounce is strongest on the near face when it sweeps across
 // the reflected key. Away from that strip the side falls into shadow.
 side+=.113f*abs(n.y)*clip(-n.x)+.085f*clip(n.y);
 side+=.076f*gauss((p.x-1.10f)*11)*centre*(1-end);
 float light=side*(1-up)+up*(.806f+.037f*warm+.037f*centre-.057f*gauss((p.y+.37f)*5));
 float floorBounce=centre*gauss((z+.095f)*14.4f)*clip(-n.x)*(.24f+.76f*end);
 floorBounce*=.95f+.14f*sin(51*p.y);
 float clearcoat=smooth((.030f-abs(y))*700)*clip(up+abs(n.dot(box.x)));
 float occlusion=(.74f+.26f*ao)*(.83f+.17f*lit)*(1-.36f*(1-rear)*(.84f+.16f*up));
 P tint={1.014f,.960f,1.027f};
 P base=dye*tint*(light*fold*rib);
 if(dye.z>dye.x*.8f)base=dye*(light*fold);
 base=base+P{.72f,.91f,1.06f}*(up*warm*16.f+floorBounce*67.f);
 base=base*(1-clearcoat*.065f);
 base=base+P{16,8,0}*(clearcoat*(1-.81f*abs(box.x.x)));
 float pulp=sin(37*x+11*y)*sin(18*y)+.47f*sin(73*y-11*x);
 base=base*(1+.017f*pulp+.019f*warm*up);
 // Break the glossy strip at wrinkles in the scanned tape. The macro normal
 // modulates the streak; the finer scanned weave is only sampled inside it.
 // Vary normal of clear packing tape in the carton frame. The specular streak
 // travels across the print when the package turns under the ceiling fixture.
 float refl=0;
 if(clearcoat>0 || up>.6f){
    P warp={.5f,.5f,.5f};
    if(m.normalMap.texels)warp=m.normalMap.read(uv.x,uv.y);
    float sx=.049f*sinf(x*204+y*115)+.038f*sinf(756*x+15*y)+.014f*sinf(1774*x-773*y);
    float sy=.055f*sinf(507*y+42*x)+.037f*sinf(1023*y+9*sinf(44*x));
    P hn=(n+box.x*(sx+(warp.x-.5f)*.45f)+box.y*(sy+(warp.y-.5f)*.55f)).unit();
    P r=dir-hn*(2*dir.dot(hn));
    float blade=gauss((r.y-lamp.y)*8.5f)*gauss((r.x-lamp.x)*5.7f)*smooth(4*r.z);
    float bloom=lobe(r.dot(lamp),17);
    float align=.52f+.48f*abs(box.x.x);
    float dents=clip(1.f-.64f*abs(warp.y-.5f)-.12f*wrinkle);
    refl=lit*(clearcoat*align*(119*blade*dents+9*bloom+11*softbox(r))+6*bloom*up);
    refl+=end*clearcoat*floorBounce*46.f;
 }
 return base*occlusion+white*refl;
}

static P paint(Scene* s,RTCIntersectContext &ctx,const RTCRayHit& h,P eye,P dir,
               const Box& box,int finish,unsigned &seed,int sample){
 auto &m=s->parts[h.hit.instID[0]-1];int id=h.hit.primID;
 P p=eye+dir*h.ray.tfar;
 auto interp=[&](const P* a, Face f){return a[f.i]*(1-h.hit.u-h.hit.v)+a[f.j]*h.hit.u+a[f.k]*h.hit.v;};
 P n=m.rotate(interp(m.norm,m.nidx[id])).unit();
 P ng=m.rotate(P{h.hit.Ng_x,h.hit.Ng_y,h.hit.Ng_z}).unit();
 if(ng.dot(dir)>0)ng=ng*-1;
 if(n.dot(ng)<0)n=n*-1;
 P start=p+ng*.00017f;
 P t=(abs(n.z)>.91f?P{1,0,0}:zaxis).cross(n).unit(),b=n.cross(t);
 float ao=0,lit=0,rear=0;
 // Keep the sample pattern fixed in sensor space to suppress sparkle.
 const int count=finish==PAPER?3:5;
 float shift=rnd(seed);
 for(int j=0;j<count;j++){
    float u=(j+rnd(seed))/count,phi=6.2831853f*(shift+.618034f*j+sample*.25f);
    float x=cosf(phi)*sqrtf(u),y=sinf(phi)*sqrtf(u);
    P v=n*sqrtf(1-u)+t*x+b*y;
    ao+=visible(s,ctx,start,v,.042f+.14f*rnd(seed));
    if(n.dot(lamp)>-.22f)
       lit+=visible(s,ctx,start,lamp+P{x*.21f,y*.22f,-x*.23f},1.3f);
    if(finish==PAPER && p.y<.05f && n.z>0.45f)
       rear+=visible(s,ctx,start,P{-.36f+x*.093f,.35f+y*.094f,1.f},.86f);
    else rear+=1;
 }
 ao/=count; lit/=count; rear/=count;
 if(finish==PAPER){
   P uv=m.uidx?interp(m.uv,m.uidx[id]):P{};
   return carton(m,uv,n,p,dir,box,ao,lit,1-(1-rear)*smooth((.05f-p.y)*8.f));
 }
 P r=dir-n*(2*dir.dot(n));
 float fres=sq(sq(1-clip(-dir.dot(n))));
 float glint=softbox(r);
 float sun=clip(n.dot(lamp))*lit;
 float env=clip(n.z*.5f+.5f);
 float occlusion=.66f+.34f*ao;
 float spec=(glint*61+158*lobe(r.dot(lamp),137)*lit+13*fres);
 float wash=spot(p)*clip(-n.z);
 if(finish==SILICONE){
   // Tinted transmission through the thin bellows and grazing-angle rims.
   float thru=clip(-n.dot(lamp));
   float fill=smooth(1-p.y);
   float green=(.324f+.49f*env+.24f*sun+.06f*thru+.17f*fres+.133f*fill)*(.63f+.37f*ao);
   float hlight=glint*27+145*lobe(r.dot(lamp),78)*lit+fres*38+10*fill+3;
   return P{0,175,106}*green+P{.83f,1,1}*hlight;
 }
 if(finish==BLUE)return P{4,46,102}*((.39f+.75f*env+.43f*sun)*occlusion)+white*(spec*.56f);
 if(finish==RUBBER)return P{29,30,34}*((.52f+.64f*env+.27f*sun)*occlusion)+white*(spec*.4f);
 if(finish==CHROME || finish==ALLOY || finish==PEARL){
   float metal=finish==CHROME?1.f:(finish==PEARL?.25f:.57f);
   P v=sky(s,r);
   float band=clip(.38f*v.y+.18f*v.x+.12f*v.z);
   float level=182+47*n.z+17*sun+wash*34;
   float reflected=65+52*r.z+118*band+glint*154+26*fres;
   P tint={.98f,1.f,1.015f};
   float brushed=(finish==ALLOY?16.f:0.f);
   return tint*((metal*reflected+(1-metal)*level+brushed)*occlusion+spec*.79f);
 }
 if(finish==ENAMEL){
    float level=(101+152*env+31*sun+18*wash)*(.73f+.27f*ao);
    level*=1-.23f*smooth((p.z-1.16f)*5.f);
    return P{1.f,.994f,1.016f}*level+white*(spec*.53f);
 }
 return P{sqrtf(m.albedo.x),sqrtf(m.albedo.y),sqrtf(m.albedo.z)}*((145+100*env+25*sun)*occlusion)+white*(spec*.48f);
}
} // namespace photo

namespace photo {
struct Deck { float dist,reflectance; };
struct Pixel { P rgb;float alpha; };
// Differential reflection. Trace the part of the rough reflection lobe that
// was intercepted by the moving meshes and subtract the empty table response.
static P steel(Scene* s,RTCIntersectContext &ctx,const int* materials,
               P p,P dir,P plate,unsigned &seed) {
 P dp=p+P{0,0,.00022f};
 P sum{};
 float blocked=0;
 float phase=rnd(seed);
 constexpr int count=5;
 for(int j=0;j<count;j++){
    float phi=6.2831853f*(phase+.618034f*j),rr=sqrtf((j+rnd(seed))/count);
    float u=rr*cosf(phi),v=rr*sinf(phi);
    P r=P{dir.x+.135f*u,dir.y+.17f*v,-dir.z-.17f*u}.unit();
    RTCRayHit h{};
    if(hit(s,ctx,h,dp,r,.00001f,1.12f)){
       int mat=materials[h.hit.instID[0]-1];
       float d=h.ray.tfar;
       float w=.82f/(1+3.65f*d);
       auto &m=s->parts[h.hit.instID[0]-1];
       P nf=m.rotate(P{h.hit.Ng_x,h.hit.Ng_y,h.hit.Ng_z}).unit();
       if(nf.dot(r)>0)nf=nf*-1;
       float sheen=softbox(r-nf*(2*nf.dot(r)));
       P colour;
       switch(mat){
         case PAPER:{
            float bounce=spot(p)*gauss((p.x-1.02f)*5.1f)*100.f;
            colour=P{99,73,57}+P{1,.94f,.91f}*bounce;
            break;
         }
         case SILICONE:colour=P{12,116,89}*(.88f+.2f*nf.z); break;
         case ENAMEL:colour={223,218,221};break;
         case RUBBER:colour={26,26,30};break;
         case BLUE:colour={12,32,66};break;
         default:colour=P{152,152,154}*(.85f+.36f*nf.z+.71f*sheen);
       }
       sum=sum+(colour-plate)*w;
    }
    if(j<2)blocked+=1-visible(s,ctx,dp,lamp+P{u*.43f,v*.42f,-u*.24f},.65f);
 }
 return sum*(1.f/count)-plate*(.063f*blocked);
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
