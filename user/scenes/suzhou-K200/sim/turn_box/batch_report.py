"""Summarise the fixed-pose reach bound and any 1 kHz outward travel failures."""
import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from fonts import font
from .adaptive import Reach
from .arms import grip
from .batch import OUT, save


def reach_limit(model, start, plan=None):
    """Necessary condition only, at the first Cartesian waypoint of arms.pull."""
    offset=-.106 if plan is None else .001*plan['offset_mm']
    dip=17. if plan is None else plan['dip_deg']
    point,R=grip(start['x'],start['y'],start['phi'],.052+.015,offset=offset,dip=dip)
    return Reach(model).measure(point,R)


def plot(folder,index,t,out,threshold,peak,first):
    ink,gray,red='#151e29','#556376','#ba3928'
    img=Image.new('RGB',(1440,700),'white')
    draw=ImageDraw.Draw(img)
    def text(x,y,s,size,color=ink,w=500,anchor='lm'):
        draw.text((x,y),s,font=font(size,w),fill=color,anchor=anchor)
    text(64,58,f'{index:02d}    箱心向外回移',40,w=640)
    text(1378,58,'沿机器人前方 +X   /   1 kHz 仿真记录',24,gray,anchor='rm')
    text(65,119,'相对全程历史最小 X 的位移  (μm)',23,gray)
    maximum=np.ceil(out[peak]/10)*10+10
    scale=max(.001,t[1]-t[0])
    span=max(1,round(.08/scale))
    lo=max(0,peak-span)
    hi=min(len(t)-1,peak+span)
    X=lambda i:125+(i-lo)/(hi-lo)*1220
    Y=lambda v:565-381*v/maximum
    draw.rectangle((125,Y(maximum),1345,Y(threshold)),fill='#fff5ef')
    for value in np.arange(0,maximum+1,maximum/7):
        y=Y(value)
        draw.line((125,y,1345,y),fill='#dfe5eb',width=2)
        text(104,y,f'{value:g}',21,gray,anchor='rm')
    for i in np.linspace(lo,hi,9,dtype=int):
        x=X(i)
        draw.line((x,565,x,575),fill=gray,width=2)
        text(x,600,f'{t[i]:.3f}',21,gray,anchor='mm')
    y=Y(threshold)
    for x in range(125,1345,24):
        draw.line((x,y,x+14,y),fill=red,width=2)
    text(1330,y-23,f'上限 {threshold:g} μm',23,red,anchor='rm')
    if lo<=first<=hi:
        x=X(first)
        draw.line((x,Y(maximum),x,565),fill='#76869c',width=2)
        text(x+12,214,f'首次触箱  {t[first]:.3f} s',22,gray)
    draw.line([(X(i),Y(out[i])) for i in range(lo,hi+1)],fill='#166a91',width=5,joint='curve')
    for i in range(lo,hi+1):
        if out[i]>threshold:
            x,y=X(i),Y(out[i])
            draw.ellipse((x-4,y-4,x+4,y+4),fill=red)
    x,y=X(peak),Y(out[peak])
    draw.line((x,y-7,x,162,x+23,162),fill=red,width=2)
    text(x+34,161,f'{t[peak]:.3f} s    {out[peak]:.2f} μm',28,red,610)
    text(125,655,'红点为超限的物理步，每个点间隔 1 ms',21,gray)
    text(1345,655,'仿真时间  (s)',21,gray,anchor='rm')
    img.save(folder/'outward.png')


def outward(folder,index,row):
    with np.load(folder/'trajectory.npz') as data:
        x=data['qpos'][:,-7]
        t=data['time']
        pad=data['pads'][:,1,0]
        hit=data['touch'][:,1]
        seals=data['sealed'][:,1].sum(axis=1)
        compression=data['compression'][:,1].max(axis=1)*1000
        vac=data['vac_force'][:,1].sum(axis=1)
    out=(x-np.minimum.accumulate(x))*1.e6
    threshold=row['limits']['rebound_tolerance_m']*1.e6
    peak=int(np.argmax(out))
    first=int(np.argmax(hit))
    over=np.flatnonzero(out>threshold)
    if not len(over):
        return None
    plot(folder,index,t,out,threshold,peak,first)
    with (folder/'outward.csv').open('w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow('tick time_s x_m outward_um limit_um pad_x_m right_touch seals peak_compression_mm vac_force_N'.split())
        for i in range(max(0,peak-120),min(len(t),peak+121)):
            w.writerow([i,t[i],x[i],out[i],threshold,pad[i],int(hit[i]),seals[i],compression[i],vac[i]])
    return dict(peak_s=t[peak],peak_um=out[peak],over_steps=len(over),first_over_s=t[over[0]],
                last_over_s=t[over[-1]],first_touch_s=t[first],sealed_at_peak=seals[peak],
                compression_mm=compression[peak],pad_forward_mm=(pad[peak]-pad[first])*1000)


def report(folder):
    b=json.loads((folder/'batch.json').read_text())
    trials=b['trials']
    done=sum(r['complete'] for r in trials)
    n=b['successes']
    count=len(trials)
    x0,y0,a0=b['base_xyz_yaw']
    sx,sy,sa=b['half_range_mm_mm_deg']
    passed=[r for r in trials if r['success']]
    text=['# K200 头部主视角 · 九次连续转箱试验','',
        f"**成功 {n}/{count}（{n/count:.1%}）**。{done} 次完成全段，{count-done} 次未完成。所有尝试计入分母，未补抽或改变验收阈值。",
        '', '[同步视频](K200-nine.mp4) · [转动中](K200-nine.jpg) · [结束画面](final.jpg) · [逐条指标](metrics.csv) · [动力学复核](replay.json)','',
        f"种子 {b['seeds'][0]} 至 {b['seeds'][-1]}。箱心 X、Y 基准为 {x0:.4f}、{y0:.4f} m，独立均匀扰动 ±{sx:g}、±{sy:g} mm。箱体偏航在 {a0:g}° 或 {a0+180:g}° 上增加 ±{sa:g}°，按标签朝向随机选择。两种朝向使用相同的抓取几何。",
        '', '右手单独翻腕、侧吸拖转，头部连续三帧确认标签后制动，关阀逐排剥离，最后关气侧拨。要求标签在关阀和结束时水平朝向镜头，偏差小于 1°、可见比例至少 70%。终态箱边偏角小于 0.5°，箱心水平误差小于 2 px。还需通过接触、回移、间距和支撑等动作检查。','',
        '| 序号 | 种子 | ΔX / ΔY (mm) | 初始偏航 | 预抓余量 (mm) | 标签 | 末态标签偏角 | 箱心水平偏差 (px) | 最大外移 (μm) | 结果 |',
        '|---|---:|---:|---:|---:|---|---:|---:|---:|---|']
    detail=[]
    metrics=[]
    evidence=[]
    for i,r in enumerate(trials,1):
        slot=folder/f'{i:02d}'
        s=r['start']
        model=mj.MjModel.from_xml_path(str(slot/'scene.xml'))
        saved_plan=slot/'plan_adaptive.json'
        plan=json.loads(saved_plan.read_text()) if saved_plan.exists() else None
        reach=reach_limit(model,s,plan)
        if plan is not None:
            np.testing.assert_allclose(reach['margin_mm'],plan['pregrasp_margin_mm'],atol=1e-8,rtol=0)
        margin=reach['margin_mm']
        dx,dy=(s['x']-x0)*1000,(s['y']-y0)*1000
        yaw=r['initial_yaw_deg']
        complete=r['complete']
        c=r['final']
        err=c['center_px'][0]-319.5
        angle=c.get('label_error_deg')
        outward_um=r['max_outward_mm']*1000
        if complete:
            vals=f'{angle:+.3f}° | {err:+.3f} | {outward_um:.2f}'
        else:
            vals='— | — | —'
        text.append(f"| [{i:02d}]({i:02d}/head.mp4) | {r['seed']} | {dx:+.1f} / {dy:+.1f} | {yaw:+.2f}° | {margin:+.2f} | {r['label'] or '—'} | {vals} | {r['reason']} |")
        entry=dict(slot=i,seed=r['seed'],pregrasp=reach,plan=plan)
        if not r['success']:
            detail.extend([f"### {i:02d}　{r['reason']}",''])
            if r['reason']=='逆解规划失败' and not b.get('adaptive') and margin<0 and r['samples']==1:
                detail.append(f"在首个预抓取点，目标肩腕距离 {reach['distance_mm']:.3f} mm，超出几何上界至少 {-margin:.2f} mm。规划在启动前结束，仅保存初始状态和[失败栈]({i:02d}/failure.txt)。")
            elif r['reason']=='向外回移超限':
                u=entry['outward']=outward(slot,i,r)
                detail.extend([f"首次触箱 {u['first_touch_s']:.3f} s。{u['first_over_s']:.3f} 至 {u['last_over_s']:.3f} s 之间共 {u['over_steps']} 个物理步超过 50 μm，峰值 {u['peak_um']:.2f} μm 出现在 {u['peak_s']:.3f} s。此时右手已密封 {u['sealed_at_peak']} 杯，最大压缩 {u['compression_mm']:.2f} mm。从首次触箱到峰值，吸盘板沿 +X 前移 {u['pad_forward_mm']:.3f} mm。关阀时刻为 {r['events']['off_i']*r['dt']:.3f} s。",
                      '',f"[峰值前后逐毫秒数据]({i:02d}/outward.csv) · [完整轨迹]({i:02d}/trajectory.npz)",'',
                      f'![外移曲线]({i:02d}/outward.png)'])
            else:
                detail.extend(['- '+e['detail'] for e in r['errors']])
            detail.append('')
        evidence.append(entry)
        metrics.append(dict(id=i,seed=r['seed'],x_m=s['x'],y_m=s['y'],delta_x_mm=dx,delta_y_mm=dy,
             yaw_deg=yaw,delta_yaw_deg=s['phi']-a0,flip=s['flip'],j5_deg=s['wrist_deg'],
             reach_margin_mm=margin,completed=complete,success=r['success'],reason=r['reason'],
             seconds=r['duration_s'],label=r['label'],peak_seals=r['peak_seals'],
             max_outward_um=outward_um if r['duration_s'] else None,final_label_deg=angle,
             final_center_dx_px=err if complete else None,final_yaw_error_deg=r['final_yaw_deg'] if complete else None,
             final_label_visibility=c.get('visible_fraction')))
    text.extend(['','预抓余量取右肩到腕心的几何上界减去首个目标距离。按各关节轴心计算肩肘、肘腕两段长度之和，补偿轴线微小偏差，得到约 931.15 mm。负值表明固定姿态不可达，正值仍需逐点求逆解并通过碰撞检查。',''])
    if passed:
        mx=max(abs(r['final']['center_px'][0]-319.5) for r in passed)
        my=max(abs(r['final']['label_error_deg']) for r in passed)
        text.extend([f'通过的 {n} 条中，最终水平误差最大 {mx:.3f} px，标签面偏角最大 {my:.3f}°。相机保持真实俯角，图像纵向中心没有作为约束。',''])
    if detail:
        text.extend(['## 失败复查','',*detail])
    text.extend(['## 解释和后续验证','',
        '控制器按 25 Hz 检查已知标签几何、可见性和仿真 RGB，侧拨使用模拟器中的箱体位姿。头部成片由同一状态在 30 fps 下渲染，固定背景取自实拍空区域，动作与箱体由物理解算。','',
        '本批在求解前比较各吸附点的可密封杯数和肩腕距离，再检查右手路径。首次压缩时，按法向的前向分量与预计密封数量调整内移速度和位移。各条数据仅用于模拟工位下的同条件评估。' if b.get('adaptive') else
        '建议优先在侧面有效吸附区内自适应选点，检查肩腕余量后再验证完整路径。对于初次压缩造成的前移，可在首次接触前提前向内引腕，把法向压入在 +X 上的分量计入补偿。保留原始阈值，用同一批初态做对照，再用独立种子评估泛化。九次结果仅描述本批。',''])
    save(folder/'diagnostics.json',evidence)
    with (folder/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)
    (folder/'report.md').write_text('\n'.join(text))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',nargs='?',type=Path,default=OUT)
    report(p.parse_args().folder)
