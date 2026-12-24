"""Compare saved batches in seed order, including attempts rejected before motion."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from constraints.core import require
from constraints.turn_box import TurnBox

RESET = ('qpos', 'qvel', 'ctrl', 'valves', 'sealed', 'compression', 'lateral')
PLAN = ('offset_mm', 'height_mm', 'dip_deg', 'lead_mm', 'reach_margin_mm', 'expected_seals')


def read(path):
    return json.loads(path.read_text())


def batch(folder):
    b = read(folder/'batch.json')
    rows = b['trials']
    seeds = [r['seed'] for r in rows]
    require(len(rows)==b['attempts']==9 and seeds==b['seeds']==list(range(seeds[0],seeds[0]+9)),
            f'Expected nine consecutive attempts in {folder}')
    require(sum(r['success'] for r in rows)==b['successes'] and b['rate']==b['successes']/9,
            f'Inconsistent results in {folder}')
    require(b['limits']==json.loads(json.dumps(asdict(TurnBox()))), f'Rule mismatch in {folder}')
    return b


def inspect(folder, r):
    require(r==read(folder/'summary.json'), f'Archive and batch disagree in {folder}')
    require(r['success']==(r['complete'] and not r['errors']), f'Invalid decision in {folder}')
    digest = sha256()
    with np.load(folder/'trajectory.npz',allow_pickle=False) as a:
        require(int(a['seed'])==r['seed'] and bool(a['stage_complete'])==r['complete'],
                f'Wrong trajectory in {folder}')
        q = a['qpos']
        require(len(q)==r['samples'] and len(q)>0, f'Wrong sample count in {folder}')
        for key in RESET:
            v = q[0] if key=='qpos' else a[key][0]
            digest.update(f'{key} {v.dtype.str} {v.shape}'.encode())
            digest.update(v.tobytes())
        x = q[:,-7]
        outward = x-np.minimum.accumulate(x)
        require(float(1000*outward.max())==r['max_outward_mm'], f'Wrong outward travel in {folder}')
        touches = np.flatnonzero(a['touch'][:,1])
        pull = r['events'].get('pull_i')
    touch = int(touches[0]) if len(touches) else None
    initial = None
    if touch is not None and pull is not None and touch<=pull:
        initial = float(1e6*outward[touch:pull+1].max())
    final = r['final'] if r['complete'] else {}
    summary = dict(reason=r['reason'],success=r['success'],complete=r['complete'],
                   first_contact_s=touch*r['dt'] if touch is not None else None,
                   contact_outward_um=initial,peak_outward_um=float(1e6*outward.max()) if len(x)>1 else None,
                   peak_seals=r['peak_seals'],label=r['label'],label_deg=final.get('label_error_deg'),
                   yaw_deg=r['final_yaw_deg'] if final else None,
                   center_dx_px=final['center_px'][0]-319.5 if final else None)
    return digest.hexdigest(),summary


def fmt(v,places=2):
    return '—' if v is None else f'{v:.{places}f}'



def contact_plot(before,after,slot,limit):
    """One common time and displacement scale for the prior worst compression."""
    from PIL import Image, ImageDraw
    from fonts import font
    old,updated='#ac4421','#00766f'
    ink,gray='#122737','#506579'
    traces=[]
    for folder in (before,after):
        with np.load(folder/f'{slot:02d}'/'trajectory.npz',allow_pickle=False) as a:
            x=a['qpos'][:,-7]
            i=int(np.flatnonzero(a['touch'][:,1])[0])
            k=int(a['pull_i'])
            traces.append((a['time'][i:k+1],(x-np.minimum.accumulate(x))[i:k+1]*1e6))
    img=Image.new('RGB',(1500,780),'white')
    draw=ImageDraw.Draw(img)
    def text(x,y,s,size=23,color=ink,w=500,anchor='lm'):
        draw.text((x,y),s,font=font(size,w),fill=color,anchor=anchor)
    text(64,63,f'{slot:02d}    首次吸附时的箱体回移',40,w=650)
    text(65,126,'相对箱心 X 历史最低值的回移量  (μm)',24,gray)
    for (t,u),color,column,caption in zip(traces,(old,updated),(900,1180),('固定抓取','自适应抓取')):
        text(column,54,caption+'峰值',22,color)
        text(column,111,f'{max(u):.2f} μm',39,color,650)
    maximum=(1+int(max(limit,max(max(u) for _,u in traces))/10))*10
    low=min(t[0] for t,u in traces)
    high=max(t[-1] for t,u in traces)
    X=lambda t:130+1280*(t-low)/(high-low)
    Y=lambda u:615-410*u/maximum
    draw.rectangle((130,Y(maximum),1410,Y(limit)),fill='#fff5ef')
    for j in range(7):
        v=j*maximum/6
        draw.line((130,Y(v),1410,Y(v)),fill='#dae3eb',width=2)
        text(107,Y(v),f'{v:g}',21,gray,anchor='rm')
    for t in np.linspace(low,high,7):
        draw.line((X(t),615,X(t),625),fill=gray,width=2)
        text(X(t),653,f'{t:.3f}',22,gray,anchor='mm')
    y=Y(limit)
    for x in range(130,1410,24):
        draw.line((x,y,x+14,y),fill='#bd6440',width=2)
    text(1398,y-27,f'上限 {limit:g} μm',23,old,anchor='rm')
    for (t,u),color in zip(traces,(old,updated)):
        draw.line(list(zip(X(t),Y(u))),fill=color,width=5,joint='curve')
        k=int(u.argmax())
        x,y=X(t[k]),Y(u[k])
        draw.ellipse((x-7,y-7,x+7,y+7),fill=color)
        direction=1 if x<970 else -1
        target=x+direction*54
        second=y-52 if y>400 else y-27
        draw.line((x,y,target,second,target+direction*25,second),fill=color,width=2)
        text(target+direction*36,second,f'{t[k]:.3f} s',24,color,600,'lm' if direction==1 else 'rm')
    text(130,725,'从首次触箱至拖转开始，每个物理步记录一次，采样率 1 kHz',22,gray)
    text(1410,725,'仿真时间  (s)',22,gray,anchor='rm')
    img.save(after/'contact-comparison.png')


def compare(before, after):
    require(before.resolve()!=after.resolve(),'Expected different directories')
    a,b = batch(before),batch(after)
    require(a['seeds']==b['seeds'],'Seed order changed')
    rows,proof = [],[]
    for i,(old,new) in enumerate(zip(a['trials'],b['trials'],strict=True),1):
        name = f'{i:02d}'
        u,v = before/name,after/name
        for field in ('start','initial_yaw_deg','dt','limits'):
            require(old[field]==new[field], f'{name} changed {field}')
        require(new['limits']==b['limits'], f'{name} changed limits')
        xml = (u/'scene.xml').read_bytes()
        require(xml==(v/'scene.xml').read_bytes(), f'{name} changed scene.xml')
        d0,m0 = inspect(u,old)
        d1,m1 = inspect(v,new)
        require(d0==d1, f'{name} changed reset state or command')
        proof.append(dict(slot=i,seed=new['seed'],scene_sha256=sha256(xml).hexdigest(),reset_sha256=d0))
        plan = read(v/'plan_adaptive.json') if (v/'plan_adaptive.json').is_file() else {}
        row = dict(slot=i,seed=new['seed'],x_m=new['start']['x'],y_m=new['start']['y'],
                   initial_yaw_deg=new['initial_yaw_deg'],j5_deg=new['start']['wrist_deg'])
        row.update({k:plan.get(k) for k in PLAN})
        row.update({'old_'+k:value for k,value in m0.items()})
        row.update({'new_'+k:value for k,value in m1.items()})
        rows.append(row)
    gained = [r['slot'] for r in rows if r['new_success'] and not r['old_success']]
    lost = [r['slot'] for r in rows if r['old_success'] and not r['new_success']]
    delta = 100*(b['rate']-a['rate'])
    report = dict(matched=9,reset_fields=RESET,limits=b['limits'],old_pass=a['successes'],
                  new_pass=b['successes'],delta_pp=delta,recovered=gained,regressed=lost,pairs=proof)
    (after/'paired-check.json').write_text(json.dumps(report,indent=2)+'\n')
    with (after/'compare.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# K200 转箱 · 同一组初始位姿复测','',
        f"成功率从 **{a['successes']}/9（{a['rate']:.1%}）** 到 **{b['successes']}/9（{b['rate']:.1%}）**，变化 {delta:+.1f} 个百分点。"
        f"共有 {len(gained)} 条由失败转为通过，{len(lost)} 条由通过转为失败。未启动的试验也计入分母。",'',
        '[九宫格视频](K200-nine.mp4) · [逐条数据](compare.csv) · [配对校验](paired-check.json)','',
        '九对种子、起始位姿、仿真步长和验收阈值均对应一致。各对场景 XML、首步位置与速度、关节命令、阀门、密封和吸盘形变均逐字节一致。','',
        '| 序号 | 种子 | 上次 | 本次 | 首次触箱阶段回移 μm（前 → 后） | 全程回移 μm（前 → 后） | 本次标签偏角 ° | 本次水平误差 px |',
        '|---|---:|---|---|---:|---:|---:|---:|']
    for r in rows:
        slot = f"{r['slot']:02d}"
        lines.append(f"| [{slot}]({slot}/head.mp4) | {r['seed']} | {r['old_reason']} | {r['new_reason']} | "
                     f"{fmt(r['old_contact_outward_um'],3)} → {fmt(r['new_contact_outward_um'],3)} | "
                     f"{fmt(r['old_peak_outward_um'])} → {fmt(r['new_peak_outward_um'])} | "
                     f"{fmt(r['new_label_deg'],3)} | {fmt(r['new_center_dx_px'],3)} |")
    limit = b['limits']['rebound_tolerance_m']*1e6
    lines.extend(['',f'回移按箱心 X 相对历史最小 X 的最大增量计算，全程上限 {limit:g} μm。首次触箱阶段从右手第一次触箱开始，到正式拖转开始为止。标签偏角与水平误差取本次结束时的有符号值。缺少对应阶段时用「—」表示。',''])
    common=[r for r in rows if r['old_contact_outward_um'] is not None
            and r['new_contact_outward_um'] is not None]
    if common:
        worst=max(common,key=lambda r:r['old_contact_outward_um'])
        if worst['old_contact_outward_um']>limit:
            slot=worst['slot']
            contact_plot(before,after,slot,limit)
            lines.extend([f'## 第 {slot:02d} 条首次接触对比','',
                          '![箱体向外回移](contact-comparison.png)',''])
    if any(r['offset_mm'] is not None for r in rows):
        lines.extend(['## 自适应规划','',
            '| 序号 | 侧面偏移 mm | 相对箱心高度 mm | 腕部倾角 ° | 额外内移量 mm | 可达余量 mm | 峰值密封杯数 |',
            '|---|---:|---:|---:|---:|---:|---:|'])
        for r in rows:
            values = ' | '.join(fmt(r[k]) for k in PLAN[:-1])
            lines.append(f"| {r['slot']:02d} | {values} | {r['new_peak_seals']} |")
        lines.append('')
    if b.get('adaptive'):
        lines.extend(['内移量表示首次接触时在原有 15 mm 基础上增加的腕部目标位移。可达余量取预抓位和触箱位的肩腕余量较小值。保留至少 4 mm 是规划偏好，动作验收沿用原规则。',''])
    lines.extend(['本次复用了已知的九组初态，结果仅用于同条件比较。独立初态和实机上的成功率仍需另测。',''])
    (after/'compare.md').write_text('\n'.join(lines))
    print(lines[2])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before',type=Path)
    parser.add_argument('after',type=Path)
    args = parser.parse_args()
    compare(args.before,args.after)
