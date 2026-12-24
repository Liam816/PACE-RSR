"""Inspect projected cup shapes and release in the 20261223 head recording."""
from pathlib import Path
import argparse
import csv

import cv2
import numpy as np
from PIL import Image, ImageDraw
from fonts import font

from .source import BASE as DATA, WORK as HERE
# Manual centres on the last three cups of the bottom row (from the box inwards).
# The contact-side aperture is hidden before frame 1405. Use the lip silhouette
# there. Marks are approximate screen locations, not physical contact centres.
MARKS = {
    1399: [(290, 314), (269, 321), (250, 327)],
    1402: [(290, 313), (269, 319), (250, 326)],
    1404: [(288, 311), (268, 317), (249, 323)],
    1405: [(285, 307), (267, 314), (248, 320)],
    1406: [(284, 303), (266, 310), (246, 317)],
    1407: [(282, 299), (264, 306), (244, 313)],
    1408: [(279, 293), (262, 301), (243, 308)],
    1409: [(277, 288), (259, 296), (240, 302)],
    1410: [(273, 281), (255, 289), (236, 296)],
}
SIDE = {1070: (377, 256), 1230: (159, 333), 1260: (263, 338), 1370: (234, 284)}
ROWS = [
    ('右臂转箱', [(490, '背板遮住大部分杯体'), (540, '可见一排波纹'), (563, '最后一帧有效开气'), (564, '状态变为关，有效位为 0')]),
    ('右臂关气后仍贴箱', [(565, '切换后首帧有效关气'), (590, '波纹逐渐露出'), (620, '可见多层波纹'), (645, '近端落下，腕部转动')]),
    ('关气侧推', [(1070, '右臂，边缘受遮挡'), (1230, '左臂，靠近箱角'), (1260, '箱角遮住末端'), (1370, '左臂下排贴近箱边')]),
    ('左臂下排末杯撤离', [(1399, '杯口呈窄侧影'), (1405, '杯口重新可见'), (1408, '可见间隙'), (1410, '杯口与箱缘分开')]),
]
PANEL = {i for _, row in ROWS for i, _ in row}


def apparent_gap(hsv, y):
    """Separation between green and tan masks along five nearby horizontal rays."""
    green = cv2.inRange(hsv, (46, 57, 35), (88, 255, 255))
    tan = cv2.inRange(hsv, (0, 30, 35), (27, 255, 255))
    gaps = []
    for j in range(y-2, y+3):
        a = np.flatnonzero(green[j, :298])[-1]
        b = np.flatnonzero(tan[j, 285:313])[0]+285
        gaps.append(max(0, b-a-1))
    return int(np.median(gaps))


def observations(dataset):
    track = np.load(HERE/'track.npz')
    record = np.load(HERE/'record.npz')
    states = record['observation.suction']
    valid = record['observation.suction_valid']
    assert np.array_equal(np.flatnonzero(np.diff(states[:, 1]))+1, [365, 564])
    assert np.array_equal(np.flatnonzero(valid[:, 1] == 0), [564])
    video = cv2.VideoCapture(str(dataset/'videos/observation.images.head/chunk-000/file-000.mp4'))
    crops, rows = {}, {}
    for i in range(max(MARKS)+1):
        if not video.grab():
            raise EOFError(i)
        if not (540 <= i <= 645 or i in PANEL or i in MARKS):
            continue
        f = video.retrieve()[1]
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        side = int(i <= 1070)
        row = dict(frame=i, arm='LR'[side], valve=int(states[i, side]), valid=int(valid[i, side]))
        if i <= 645:
            x = int(track['corners_px'][i, :2, 0].mean())
            if i >= 540:
                # Central outer cup, near the projected midpoint of the short edge.
                mask = cv2.inRange(hsv[305:365, x+11:x+24], (66, 77, 35), (91, 255, 255))
                row['green_px'] = np.count_nonzero(mask, axis=0).max()
            left, top, width, height = x-81, (239 if i == 490 else 279), 180, 100
        elif i in SIDE:
            x, y = SIDE[i]
            left, top, width, height = x-81, y-45, 162, 90
        else:
            x, y = MARKS[i][0]
            a, b, c = MARKS[i]
            row.update(xA=a[0], yA=a[1], xB=b[0], yB=b[1], xC=c[0], yC=c[1],
                       AB_px=round(np.linalg.norm(np.subtract(a, b)), 1),
                       BC_px=round(np.linalg.norm(np.subtract(b, c)), 1),
                       gap_px=apparent_gap(hsv, y))
            left, top, width, height = x-61, y-29, 90, 50
        if i in PANEL:
            crops[i] = (f[top:top+height, left:left+width, ::-1], left, top)
        rows[i] = row
    video.release()
    with (HERE/'bend.csv').open('w', encoding='utf8', newline='') as out:
        writer = csv.DictWriter(out, 'frame arm valve valid green_px xA yA xB yB xC yC AB_px BC_px gap_px'.split())
        writer.writeheader()
        writer.writerows(rows.values())
    return crops, rows


def report(crops, rows):
    paper, ink, muted = '#f7f7f4', '#14313e', '#48636d'
    teal, blue, gold = '#006b66', '#3160aa', '#ffcb4c'
    img = Image.new('RGB', (1536, 1580), paper)
    draw = ImageDraw.Draw(img)
    fonts = {s: font(s) for s in [17, 18, 19, 20, 21, 22, 24, 26, 36]}

    def label(x, y, text, size=20, color=ink, anchor='la'):
        draw.text((x, y), text, font=fonts[size], fill=color, anchor=anchor)

    label(34, 22, '吸盘贴箱、侧推和撤离时的局部变化', 36)
    label(1502, 38, '12 月 23 日实拍   /   头部相机   ·   640 × 480   ·   30 fps', 20, muted, 'ra')
    for j, (title, row) in enumerate(ROWS):
        top = 92+j*286
        label(34, top, f'{j+1:02d}    {title}', 24, teal)
        tip = ['吸盘与安装板遮挡较重，无法逐杯辨认接触点。',
               '右阀切换落在 #563 和 #565 两个有效状态之间。',
               '侧推中靠箱的唇口部分被挡，只作接触姿态对照。',
               '黄点 A 为靠箱末杯，白点 B、C 为同排相邻杯。'][j]
        label(1502, top+4, tip, 19, muted, 'ra')
        for k, (i, text) in enumerate(row):
            x, y = 33+k*370, top+38
            rgb, left, upper = crops[i]
            crop = Image.fromarray(rgb).resize((360, 200), Image.Resampling.BICUBIC)
            img.paste(crop, (x, y))
            if i in MARKS:
                for n, (u, v) in enumerate(MARKS[i]):
                    cx, cy = x+4*(u-left)+2, y+4*(v-upper)+2
                    color = gold if n == 0 else '#ffffff'
                    draw.ellipse((cx-4, cy-4, cx+4, cy+4), fill=color, outline=ink, width=1)
                    draw.text((cx, cy-9), 'ABC'[n], font=fonts[17], fill=color, anchor='md',
                              stroke_width=2, stroke_fill=ink)
            label(x, y+204, f'#{i}', 20, teal)
            label(x+360, y+204, text, 19, ink, 'ra')

    label(34, 1248, '右臂中间一只吸盘的可见高度', 24)
    label(796, 1248, '左臂末杯与箱缘之间的画面空隙', 24)

    def chart(left, times, field, color, ticks, maximum, labels):
        x = lambda t: left+58+635*(t-times[0])/(times[-1]-times[0])
        y = lambda q: 1426-122*q/maximum
        for q in ticks:
            draw.line((x(times[0]), y(q), x(times[-1]), y(q)), fill='#d1dddd', width=1)
            label(left+47, y(q), str(q), 17, muted, 'rm')
        label(left+10, 1280, 'px', 17, muted)
        pts = [(x(t), y(rows[t][field])) for t in times]
        draw.line(pts, fill=color, width=3, joint='curve')
        for t in labels:
            a, b = x(t), y(rows[t][field])
            draw.ellipse((a-4, b-4, a+4, b+4), fill=color)
            label(a, 1431, '#'+str(t), 17, muted, 'ma')
            label(a, b-9, str(rows[t][field]), 17, color, 'md')
    chart(34, list(range(540, 646)), 'green_px', teal, [0, 10, 20], 27, [540, 565, 590, 620, 645])
    chart(798, list(MARKS), 'gap_px', blue, [0, 5, 10], 12, [1399, 1402, 1405, 1408, 1410])
    label(34, 1479, '从 #1399 到 #1408，A–B 的投影间距从约 22 px 变为 19 px，B–C 均约 20 px。接触端的中心定位可能偏差约 2 px。', 20, ink)
    label(34, 1524, '图中数值均按原始画面计算。腕部转动、杯口遮挡和透视都会改变读数，不能由这些像素差直接推算侧弯或回弹行程。', 19, muted)
    img.save(HERE/'bend.jpg', quality=94, subsampling=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATA)
    args = parser.parse_args()
    crops, rows = observations(args.dataset)
    report(crops, rows)
