"""Report display-referred 8-bit greyscale statistics at native resolution."""
from probe import *
from capture23.verify import project
from build import TABLE
from capture23.registration import sensor

RECT=(160,270,350,350)
DARK=(160,270,230,350)
BRIGHT=(263,270,310,350)
CORNERS=np.load('work/capture23/track.npz')['corners_px']

def polygon(i):
    transform=cv2.getPerspectiveTransform(np.float32([[0,0],[0,1],[1,1],[1,0]]),CORNERS[i].astype('f'))
    pts=cv2.perspectiveTransform(np.float32([[[.05,.42],[.05,.58],[.95,.58],[.95,.42]]]),transform)
    return pts.reshape(4,2).round().astype('i')
def lines(i):
    pts=polygon(i)
    mask=cv2.fillConvexPoly(np.zeros((480,640),np.uint8),pts,1).astype(bool)
    a=dict(polygon=pts.tolist())
    real=grey(load(i,'real')).astype(float)
    for key in ['real','sim','base','more','wrist','fit','both']:
        if not (DATA/f'{i}-{key}.png').exists():continue
        g=grey(load(i,key)).astype(float)
        window=crop(g,RECT)
        taped=g[mask]
        delta=abs(g-real)
        a[key]={'mean':window.mean(),'dark':crop(g,DARK).mean(),'light':crop(g,BRIGHT).mean(),
                'profile':np.round(window.mean(0),2).tolist(),
                'p05_p95':np.percentile(window,[5,95]).tolist(),'hot235':100*(window>=235).mean(),
                'mae':crop(delta,RECT).mean(),'subframe_mae':crop(delta,(35,235,625,412)).mean(),
                'tape220':float(100*(taped>=220).mean()),'tape_p98':float(np.percentile(taped,98))}
    return a
def timeseries():
    both=[]
    for key,path in [('real',SOURCE),('sim',OUT.parent/'head.mp4')]:
        cap=cv2.VideoCapture(str(path))
        data=[]
        for i in range(N):
            ok,frame=cap.read()
            assert ok and frame.shape==(480,640,3)
            g=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            tapeMask=cv2.fillConvexPoly(np.zeros_like(g),polygon(i),1)
            data.append([crop(g,DARK).mean(),crop(g,BRIGHT).mean(),g[60:103,585:626].mean(),
                       g[42:80,414:433].mean(),100*(g[tapeMask>0]>=220).mean()])
        assert not cap.read()[0]
        cap.release()
        both.append(np.array(data))
    a,b=both
    names=['dark','light','wall','red','tape220']
    np.savetxt(OUT/'time-series.csv',np.c_[np.arange(1,N+1),np.arange(N)/30,a,b],delimiter=',',
               header='frame,seconds,'+','.join([f'{v}_{k}' for v in ['real','sim'] for k in names]),comments='',fmt='%.3f')
    for c in [a,b]:
        print('first 511 quantile ranges',np.percentile(c[:511],[0,5,50,95,100],axis=0).round(2))
        print('510-645',np.percentile(c[510:646],[5,50,95],axis=0).round(2))
        print('tape',np.percentile(c[695:798,4],[5,50,95]).round(2),np.percentile(c[1075:1090,4],[5,50,95]).round(2))
        print('stationary', np.percentile(c[385:646,2],[5,50,95]),np.percentile(c[900:1115,2],[5,50,95]))
    return dict(dark_light_order=[int((c[:511,1]>c[:511,0]).sum()) for c in [a,b]],
                profile_deltas_p5_p50_p95=[np.percentile(c[:511,1]-c[:511,0],[5,50,95]).tolist() for c in [a,b]],
                wall_p50_385_645_900_1114=[[np.median(c[385:646,2]),np.median(c[900:1115,2])] for c in [a,b]],
                tape_series=[[round(float(n),2) for n in c[690:1120,4]] for c in [a,b]])
def specular():
    t=np.array(json.loads(Path('assets/cell/manifest.json').read_text())['T_K200_from_environment_glb'])
    a,b=-5.15,-.16
    co,si=np.cos(.035),np.sin(.035)
    xyz=(t@np.array([a*co-b*si,3.135,a*si+b*co,1]))[:3]
    xyz[2]=2*TABLE-xyz[2]
    ans={'lamp_mirror_px':project(xyz).tolist()}
    for key in ['real','sim','base','more','fit']:
        g=grey(load(510,key)).astype(float)
        win=crop(g,RECT)
        blur=cv2.GaussianBlur(win,(0,0),3.)
        rows,cols=np.where(blur>=blur.max()-10)
        ans[key]=[float(cols.mean()+RECT[0]),float(rows.mean()+RECT[1])]
    return ans
if __name__=='__main__':
    output={i:lines(i) for i in KEYS}
    out={'stills':output,'temporal':timeseries(),'reflection_centers':specular()}
    (OUT/'stats.js').write_text('const M='+json.dumps(output,separators=(',',':'))+';')
    print({k:v for k,v in out['temporal'].items() if k!='tape_series'},out['reflection_centers'])
    (OUT/'metrics.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
    for i in [0,420,510,605,745,1082,1398,1550,1728,2032]:
        print(i,'focus area (all objects) MAE', {k:round(v['subframe_mae'],2) for k,v in output[i].items() if k!='polygon'})
