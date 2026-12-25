// Generic MJCF preview. Trace every sample against current geometry, including
// fixed instances. All random numbers are indexed by pixel, never frame order.
// Studio floor with etched joints and a gentle light falloff beyond the robot.
RT P floorColor(P eye,P dir,unsigned& seed,int rays,P& guide){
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
    if(visible(p,a,.835f,ALL))ao++;
    if(visible(p,key+P{x*.29f,y*.29f,0},3.25f,ALL))lit++;
   }
   floor*=.185f+.48f*ao/count+.335f*lit/count;
 }
 return (P{.559f,.602f,.643f}*(floor*seam))*fade+haze*(1-fade);
}
template<bool depth>
RT P previewShade(P start,P dir,unsigned& seed,int rays,P& guide,float sensor) {
 Hit h;
 if(!hit(h,start,dir,sensor>0?sensor:.00004f,50.f,ALL)){
   if(depth)return dir.z<-.35f?P{.50f,.54f,.59f}:sky(dir);
   P floor=floorColor(start,dir,seed,rays,guide);
   // Blend the existing workshop HDR into distant scenery only. No proxy
   // geometry changes near-field visibility or the collision model.
   if(sensor>.01f && psr.env && dir.z>-.32f){
     float a=clip((dir.z+.32f)*6.f);a=a*a*(3-2*a);
     P room=sky(dir)*.151f+P{.224f,.246f,.278f};
     guide=room*a+guide*(1-a);
     return room*a+floor*(1-a);
   }
   return floor;
 }
 const auto& m=psr.parts[h.part];
 int id=h.triangle;
 P p=start+dir*h.t;
 P n=m.rotate(h.interpolate(m.norm,m.nidx[id])).unit(),ng=h.geometric(m);
 if(ng.dot(dir)>0)ng=ng*-1;
 if(n.dot(ng)<0)n=n*-1;
 P base=m.albedo;
 float rough=m.rough, metal=m.metal;
 if(m.rgb.texels && m.uidx){
   Face uvFace=m.uidx[id];
   P st=h.interpolate(m.uv,uvFace);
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
   if(d.dot(ng)>.0f&&visible(bias,d,.075f+.35f*sq(rnd(seed)),ALL))ao++;
   d=key+P{x*.36f,y*.31f,.06f*y};
   if(n.dot(d)>0&&visible(bias,d,3.5f,ALL))lit+=n.dot(d);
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
   P light=sky(ref);
   reflection=reflection*.48f+light*.58f;
   if((m.tag==2 && n.z>.88f) || (m.tag==4 && n.z>.0f)){
     float angle=rnd(seed)*6.2831853f,phi=sqrtf(rnd(seed));
     P d=(ref+t*(cosf(angle)*phi*rough2*.58f)+b*(sinf(angle)*phi*rough2*.58f)).unit();
     float weight=m.tag==2?.43f:.62f;
     if constexpr(!depth) reflection=reflection*(1-weight)+previewShade<true>(bias,d,seed,1,guide,0.f)*weight;
   }
 }

 // A small, camera-mounted softbox illuminates the folds in the inspection
 // camera only. Its contribution falls off with distance from the lens.
 if(psr.wrist){
   const P* macroCam=psr.cam;
   P keyDir=(dir*(-1.f)-macroCam[1]*.75f-macroCam[2]*.88f).unit();
   P strip=(dir*(-1.f)+macroCam[1]*1.25f-macroCam[2]*.25f).unit();
   float ndv=clip(-dir.dot(n));
   float falloff=1.f/(1+sq(h.t/.165f));
   P panel=base*(.5f*clip(keyDir.dot(n))+.20f*clip(strip.dot(n))+.24f*ndv);
   P gloss=white*(.116f*lobe(ref.dot(keyDir),12.f)+.060f*lobe(ref.dot(strip),16.f));
   P soft=(panel*(1.f-.72f*metal)+gloss)*falloff;
   diffuse=diffuse*.72f+soft;
   guide=base*(.18f+.27f*ndv)+soft+white*.036f;
   P spec=(reflection+bands)*((.035f+.09f*F)*(.33f+.67f*ao));
   return diffuse+spec;
 }

 P f0=white*(.037f*(1-metal))+base*metal;
 P fres=f0+(white-f0)*(F*.68f);
 // Unoccluded radiance guides the filter, preserving high-frequency UV
 // details while only smoothing the sampled light transport ratios.
 float ndotl=clip(n.dot(key));
 guide=base*(ambient+sunlight*ndotl)*(1.f-.74f*metal)
       +(reflection+white*(specKey*ndotl+specEnv))*fres*(1.f-.79f*rough2);
 return diffuse+(reflection+bands)*fres*((1-.79f*rough2)*(.20f+.80f*ao));
}
RT uint8_t display(float x){
 x=max(0.f,x*1.055f);
 if(x>.705f)x=1.f-.295f/(1+(x-.705f)/.295f);
 return uint8_t(255*clip(1.055f*powf(x,1.f/2.4f)-.055f)+.5f);
}

RT void preview(int id,int i,int j) {
    int spp=psr.spp,w=psr.width,h=psr.height;
    const P* cam=psr.cam;
    unsigned seed=127773u*id+249715u;
    P color{},ref{};
    rnd(seed);
    for(int k=0;k<spp;k++) {
        P d;
        if(psr.dirs) {
            P a=psr.dirs[id*spp+k];
            if(a.dot(a)<.5f)continue;
            d=cam[1]*a.x+cam[2]*a.y+cam[3]*a.z;
        } else {
            float x=(i+(k+.5f)/spp-w*.5f)/psr.focal;
            float y=(j+fmodf((k+.5f)*(spp==4?3.f:5.f)/spp,1.f)-h*.5f)/psr.focal;
            d=(cam[3]+cam[1]*x+cam[2]*y).unit();
        }
        P unlit{};
        color=color+previewShade<false>(cam[0],d,seed,psr.rays,unlit,psr.dirs?psr.focal:0.f);
        ref=ref+unlit;
    }
    float scale=(psr.dirs?1.f:1-.158f*(sq((i-.5f*w)/w)+sq((j-.5f*h)/h)))/spp;
    ref=ref*scale;
    color=color*scale;
    psr.guide[id]=ref;
    psr.ratio[id]={(color.x+.001f)/(ref.x+.001f),(color.y+.001f)/(ref.y+.001f),
                   (color.z+.001f)/(ref.z+.001f)};
}

RT void filter_preview(int id,int x,int y,bool vertical) {
    const P* source=vertical?psr.tmp:psr.ratio;
    const int w=psr.width,h=psr.height;
    const int radius=psr.spp*psr.rays<3?5:3;
    P ref=psr.guide[id],sum=source[id];
    float count=1.f;
    for(int sign=-1;sign<=1;sign+=2) {
        int limit=vertical?(sign<0?y:h-y-1):(sign<0?x:w-x-1);
        for(int k=1;k<=min(limit,radius);k++) {
            int at=id+sign*k*(vertical?w:1);
            P diff=psr.guide[at]-ref;
            float a=1.f/(1.f+k*k*(radius==5?.05f:.14f)+diff.dot(diff)*(psr.wrist?480.f:24.f));
            sum=sum+source[at]*a;
            count+=a;
        }
    }
    if(!vertical) psr.tmp[id]=sum*(1.f/count);
    else {
        P color=(ref+white*.001f)*sum*(1.f/count)-white*.001f;
        psr.out[3*id]=display(color.x);
        psr.out[3*id+1]=display(color.y);
        psr.out[3*id+2]=display(color.z);
    }
}
