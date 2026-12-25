// K200-only shader for the OptiX raygen pass. Colours, including highlights,
// remain in unclipped camera code values until the Python compositor.
namespace k200 {
// Coefficients are fitted in camera code values for this specific view, not
// absolute radiometry. Keep reflected highlights above white until compositing.
enum Finish { DEFAULT, ENAMEL, BLUE, RUBBER, ALLOY, CHROME, PEARL, SILICONE, PAPER };
RT P local(const Frame& frame,P p){
    P v=p-frame.centre;
    return {v.dot(frame.x),v.dot(frame.y),v.dot(frame.z)};
}
RT float gauss(float d){return expf(-d*d);}
RT float smooth(float v){v=clip(v);return v*v*(3-2*v);}
static __device__ __constant__ P lamp={0.7603442523f,0.0798261682f,0.6445963084f};
// Linear fluorescent fittings and windows seen in small polished surfaces.
RT float softbox(P r){
 float tubes=gauss((r.y-.084f)*22)+.74f*gauss((r.y+.54f)*17)+.8f*gauss((r.y-.60f)*21);
 return tubes*smooth(4*(r.z-.22f))+.86f*gauss((r.x+.44f)*36)*smooth(8*(r.z-.46f))
       +.54f*gauss((r.z-.09f)*14)*smooth(3*(r.y-.25f));
}
RT float spot(P p){return gauss((p.y-.566f)*3.42f);}
RT P carton(const Mesh& m,P uv,P n,P p,P dir,const Frame& box,float ao,float lit,float rear) {
 P loc=local(box,p);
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

RT P paint(const Hit& h,P eye,P dir,
               const Frame& box,int finish,unsigned &seed,int sample){
 auto &m=psr.parts[h.part];int id=h.triangle;
 P p=eye+dir*h.t;
 P n=m.rotate(h.interpolate(m.norm,m.nidx[id])).unit();
 P ng=h.geometric(m);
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
    ao+=visible(start,v,.042f+.14f*rnd(seed));
    if(n.dot(lamp)>-.22f)
       lit+=visible(start,lamp+P{x*.21f,y*.22f,-x*.23f},1.3f);
    if(finish==PAPER && p.y<.05f && n.z>0.45f)
       rear+=visible(start,P{-.36f+x*.093f,.35f+y*.094f,1.f},.86f);
    else rear+=1;
 }
 ao/=count; lit/=count; rear/=count;
 if(finish==PAPER){
   P uv=m.uidx?h.interpolate(m.uv,m.uidx[id]):P{};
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
   P v=sky(r);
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

// Differential reflection. Trace the part of the rough reflection lobe that
// was intercepted by the moving meshes and subtract the empty table response.
RT P steel(const int* materials,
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
    Hit h{};
    if(hit(h,dp,r,.00001f,1.12f)){
       int mat=materials[h.part];
       float d=h.t;
       float w=.82f/(1+3.65f*d);
       auto &m=psr.parts[h.part];
       P nf=h.geometric(m);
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
    if(j<2)blocked+=1-visible(dp,lamp+P{u*.43f,v*.42f,-u*.24f},.65f);
 }
 return sum*(1.f/count)-plate*(.063f*blocked);
}
RT P scanSurface(const Hit &h,
                     P eye, P dir, const Frame &box, P half, unsigned &seed) {
    const auto &m=psr.parts[h.part];
    int id=h.triangle;
    P p=eye+dir*h.t;
    P ng=h.geometric(m);
    if(ng.dot(dir)>0)ng=ng*-1;
    P n=m.rotate(h.interpolate(m.norm,m.nidx[id])).unit();
    if(n.dot(ng)<0)n=n*-1;
    Face f=m.ids[id], g=m.uidx[id];
    P uv=h.interpolate(m.uv,g);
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
    float ao=visible(start,n*sqrtf(1-u)+t*dx+v*dy,.10f);
    float key=visible(start,lamp+P{dx*.20f,dy*.19f,-dx*.21f},1.3f);
    float fill=visible(start,P{-.48f+dx*.23f,.22f+dy*.21f,1.f},.94f);
    float up=smooth((hn.dot(box.z)-.33f)*2.f);
    float end=abs(hn.dot(box.x));
    float centre=spot(p);
    // The RGB-D atlases retain side shading from capture (typical brown
    // ~120 red, vs ~183 for the old albedo). Avoid applying that falloff twice.
    float side=.89f+.05f*hn.y+.061f*hn.x+.043f*centre+.028f*end
             +.105f*abs(hn.y)*clip(-hn.x)+.08f*clip(hn.y);
    float light=side*(1-up)+up*(.828f+.045f*centre-.046f*gauss((p.y+.37f)*5));
    float ground=max(0.f,local(box,p).z+half.z);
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

} // namespace k200

RT void scene_shade(int i) {
    const auto& frame=psr.frame;
    unsigned seed=0x7e0abc93u^((i+1)*0x9e3779b9u);
    Pixel pixel{};
    if(psr.active[i]) {
        for(int k=0;k<4;k++){
            Hit h;
            P dir=psr.sub[4*i+k];
            if(!hit(h,psr.eye,dir,.055f,3.f)) continue;
            int mat=psr.materials[h.part];
            P c=psr.scanned&&mat==k200::PAPER ?
                k200::scanSurface(h,psr.eye,dir,frame,psr.half,seed):
                k200::paint(h,psr.eye,dir,frame,mat,seed,k);
            pixel.rgb=pixel.rgb+c*.25f;
            pixel.alpha+=.25f;
        }
    }
    psr.image[i]=pixel;
    psr.delta[i]={};
    psr.shadow[i]=1;
    Surface table=psr.surface[i];
    if(table.dist>3.f || pixel.alpha==1) return;
    P dir=psr.dirs[i],p=psr.eye+dir*table.dist;
    P q=k200::local(frame,p);
    P extent=psr.scanned?psr.half:P{.22633f,.16807f,.09603f};
    float gap=max(-q.z-extent.z,0.f);
    float edge=max(0.f,max(abs(q.x)-extent.x,abs(q.y)-extent.y));
    float d=sqrtf(edge*edge+gap*gap);
    psr.shadow[i]=1-.61f*expf(-d*345)-.21f*expf(-d*36);
    psr.delta[i]=k200::steel(psr.materials,p,dir,psr.plate[i],seed)*table.reflectance;
}
