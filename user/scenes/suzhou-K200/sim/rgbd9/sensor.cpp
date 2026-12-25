// The original camera, paint and reflection kernels are shared. Only the
// one-carton procedural material and its fixed-size shadow need replacement.
#include "../photo/materials.hpp"

namespace photo {
static P scanSurface(Scene *s, RTCIntersectContext &ctx, const RTCRayHit &h,
                     P eye, P dir, const Box &box, P half, unsigned &seed) {
    const auto &m=s->parts[h.hit.instID[0]-1];
    int id=h.hit.primID;
    auto interp=[&](const P *a,Face f) {
        return a[f.i]*(1-h.hit.u-h.hit.v)+a[f.j]*h.hit.u+a[f.k]*h.hit.v;
    };
    P p=eye+dir*h.ray.tfar;
    P ng=m.rotate({h.hit.Ng_x,h.hit.Ng_y,h.hit.Ng_z}).unit();
    if(ng.dot(dir)>0)ng=ng*-1;
    P n=m.rotate(interp(m.norm,m.nidx[id])).unit();
    if(n.dot(ng)<0)n=n*-1;
    Face f=m.ids[id], g=m.uidx[id];
    P uv=interp(m.uv,g);
    P dye=m.rgb.read(uv.x,uv.y)*255.f;
    P orm=m.orm.read(uv.x,uv.y);
    P bump=m.normalMap.read(uv.x,uv.y)*2.f-white;
    // Recover the tangent frame from the GLB UV island (including handedness).
    P a=m.pos[f.j]-m.pos[f.i], b=m.pos[f.k]-m.pos[f.i];
    P la=m.uv[g.j]-m.uv[g.i], lb=m.uv[g.k]-m.uv[g.i];
    float orient=la.x*lb.y-la.y*lb.x<0?-1.f:1.f;
    P t=m.rotate(a*lb.y-b*la.y)*orient;
    t=(t-n*t.dot(n)).unit();
    P v=n.cross(t);
    if(v.dot(m.rotate(b*la.x-a*lb.x))*orient<0)v=v*-1;
    P hn=(n+t*bump.x+v*bump.y).unit();
    P start=p+ng*.00020f;
    float u=rnd(seed), phi=6.2831853f*rnd(seed);
    float dx=cosf(phi)*sqrtf(u),dy=sinf(phi)*sqrtf(u);
    float ao=visible(s,ctx,start,n*sqrtf(1-u)+t*dx+v*dy,.10f);
    float key=visible(s,ctx,start,lamp+P{dx*.20f,dy*.19f,-dx*.21f},1.3f);
    float fill=visible(s,ctx,start,P{-.48f+dx*.23f,.22f+dy*.21f,1.f},.94f);
    float up=smooth((hn.dot(box.z)-.33f)*2.f);
    float end=abs(hn.dot(box.x));
    float centre=spot(p);
    // The RGB-D atlases retain side shading from capture (typical brown
    // ~120 red, vs ~183 for the old albedo). Avoid applying that falloff twice.
    float side=.89f+.05f*hn.y+.061f*hn.x+.043f*centre+.028f*end
             +.105f*abs(hn.y)*clip(-hn.x)+.08f*clip(hn.y);
    float light=side*(1-up)+up*(.828f+.045f*centre-.046f*gauss((p.y+.37f)*5));
    float ground=max(0.f,box.local(p).z+half.z);
    float bounce=centre*gauss(ground*15)*clip(-n.x)*(.35f+.65f*end);
    float ambient=(.82f+.18f*ao)*(.86f+.14f*key)*(.85f+.15f*fill)*(.82f+.18f*orm.x);
    P base=dye*P{1.003f,.981f,1.009f}*light+P{.8f,.95f,1.f}*(up*centre*12+52*bounce);
    // The delivered gloss map follows the actual tape, printed labels and
    // creases. No synthetic seams or generic label are added to the scan.
    float gloss=smooth((.66f-orm.y)*3.3f);
    P r=dir-hn*(2*dir.dot(hn));
    float streak=gauss((r.y-lamp.y)*8.5f)*gauss((r.x-lamp.x)*5.7f)*smooth(4*r.z);
    float spec=key*((5+9*gloss)*lobe(r.dot(lamp),17)+gloss*(94*streak+16*softbox(r)));
    return base*ambient+white*spec;
}

extern "C" void scanPass(Scene *s,const P *eye,const P *dirs,const P *sub,
    const uint8_t *active,const int *materials,const Box *box,const Deck *table,
    const P *plate, Pixel *image, P *delta,float *shadow,const P *half) {
    rows([&](auto &ctx,int i) {
        unsigned seed=0x7e0abc93u^((i+1)*0x9e3779b9u);
        Pixel result{};
        if(active[i]) for(int k=0;k<4;k++) {
            RTCRayHit h{};
            P dir=sub[4*i+k];
            if(!hit(s,ctx,h,*eye,dir,.055f,3.f))continue;
            int mat=materials[h.hit.instID[0]-1];
            P c=mat==PAPER?scanSurface(s,ctx,h,*eye,dir,*box,*half,seed)
                          :paint(s,ctx,h,*eye,dir,*box,mat,seed,k);
            result.rgb=result.rgb+c*.25f;
            result.alpha+=.25f;
        }
        image[i]=result;
        delta[i]={}; shadow[i]=1;
        if(table[i].dist>3.f||result.alpha==1)return;
        P p=*eye+dirs[i]*table[i].dist;
        P q=box->local(p);
        float gap=max(-q.z-half->z,0.f);
        float edge=max(0.f,max(abs(q.x)-half->x,abs(q.y)-half->y));
        float d=sqrtf(edge*edge+gap*gap);
        shadow[i]=1-.61f*expf(-d*345)-.21f*expf(-d*36);
        delta[i]=steel(s,ctx,materials,p,dirs[i],plate[i],seed)*table[i].reflectance;
    });
}
} // namespace photo
