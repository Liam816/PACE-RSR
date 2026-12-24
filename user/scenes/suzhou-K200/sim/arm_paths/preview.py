"""Matched, equal-scale 3D projections for quick comparison without a browser."""
from itertools import product

import numpy as np
from PIL import Image, ImageDraw

from fonts import font

BG, PANEL, GRID = '#0B1018', '#101A27', '#2A394A'
WHITE, SUB = '#F1F6FF', '#AFC0D2'
S = 2


def preview(episodes, file):
    height = 1000 + 104 * ((len(episodes) + 2) // 3)
    image = Image.new('RGB', (1920*S, height*S), BG)
    draw = ImageDraw.Draw(image)

    def text(x, y, label, size, color=WHITE, anchor='lm', weight=500):
        draw.text((x*S, y*S), label, fill=color, anchor=anchor, font=font(size*S, weight))

    def line(pts, color, width=1):
        draw.line(list(map(tuple, np.asarray(pts) * S)), color, width=int(width*S), joint='curve')

    def dot(x, y, r, color):
        draw.ellipse(((x-r)*S, (y-r)*S, (x+r)*S, (y+r)*S), color)

    text(44, 59, '苏州 K200', 38, '#5FE0C2', weight=600)
    text(278, 59, '双臂末端轨迹', 42, weight=600)
    text(1876, 59, f'{len(episodes):02} 条轨迹     /     1 kHz     /     世界坐标 · mm', 24, SUB, 'rm')

    az, el = np.deg2rad([-60, 26])
    co, si = np.cos(az), np.sin(az)
    projection = np.array([[co, -np.sin(el)*si], [si, np.sin(el)*co], [0, np.cos(el)]])
    projection[:, 1] *= -1
    # Extract just the two TCP paths in mm.
    tracks = [np.asarray(row['frames'])[:, 1:].reshape(len(row['frames']), 2, -1, 3)[:, :, 0]/10
              for row in episodes]
    all_tracks = np.concatenate(tracks)
    bounds = np.stack([np.floor((all_tracks.min(axis=0)-12)/100),
                       np.ceil((all_tracks.max(axis=0)+12)/100)]) * 100
    boxes = []
    for hand in range(2):
        corners = np.array(list(product(*bounds[:, hand].T))) @ projection
        boxes.append((corners.min(axis=0), corners.max(axis=0)))
    scale = min(np.min([755, 590] / (hi-lo)) for lo, hi in boxes)
    miniatures = [[] for _ in episodes]
    for hand in range(2):
        x = 40 + hand*930
        draw.rounded_rectangle((x*S, 118*S, (x+910)*S, 892*S), 20*S, fill=PANEL)
        text(x+33, 166, ('左臂  /  L', '右臂  /  R')[hand], 31, weight=600)
        lengths = [r['length_m'][hand][0] for r in episodes]
        length = f'{min(lengths):.2f} – {max(lengths):.2f}' if len(lengths)>1 else f'{lengths[0]:.2f}'
        text(x+876, 166, 'TCP 路程    '+length+' m', 22, SUB, 'rm')
        offset = [x+475, 500] - np.mean(boxes[hand], axis=0)*scale

        def project(v):
            return np.asarray(v) @ projection * scale + offset

        def edge(p, q, color=GRID):
            line(project([p, q]), color)

        (a, b, c), (u, v, w) = bounds[:, hand]
        for z in np.arange(c, w+1, 100):
            edge((a, v, z), (u, v, z))
            edge((u, v, z), (u, b, z))
        for y in np.arange(b, v+1, 100):
            edge((a, y, c), (u, y, c))
            edge((u, y, c), (u, y, w))
        for xx in np.arange(a, u+1, 100):
            edge((xx, b, c), (xx, v, c))
            edge((xx, v, c), (xx, v, w))
        axes = [('Z', (a, v, c), (a, v, w), (-16, 0), 'rm'),
                ('Y', (a, b, c), (a, v, c), (-25, 24), 'mt'),
                ('X', (a, b, c), (u, b, c), (18, 16), 'lt')]
        for name, start, end, bump, anchor in axes:
            edge(start, end, '#607990')
            for p in (start, end):
                value = p['XYZ'.index(name)]
                x0, y0 = project(p) + bump
                text(x0, y0, str(int(value)), 18, SUB, anchor)
            x0, y0 = project(np.mean((start, end), axis=0)) + np.multiply(bump, 1.3)
            text(x0, y0, name, 21, anchor=anchor, weight=600)
        for i, (row, track) in enumerate(zip(episodes, tracks)):
            pts = project(track[:, hand])
            line(pts, row['color'], 2.6)
            miniatures[i].append((pts-[x+475, 500])*0.105)
        home = project(tracks[0][0, hand])
        dot(*home, 8, WHITE)
        dot(*home, 4, BG)

    text(44, 945, '轨迹编号与左右臂路程', 26, weight=600)
    dot(1558, 945, 7, WHITE)
    dot(1558, 945, 3.5, BG)
    text(1577, 945, '起点      缩略图依次为左臂、右臂', 19, SUB)
    for i, row in enumerate(episodes):
        x, y = 44 + 620*(i % 3), 980 + 104*(i//3)
        line([(x, y), (x+590, y)], GRID)
        color = row['color']
        dot(x+24, y+49, 22, color)
        text(x+24, y+49, f"{row['slot']:02}", 20, BG, 'mm', 600)
        title = row['name'] + ('' if row['success'] else ' · 未通过')
        text(x+65, y+30, title, 23 if len(title)<=14 else 19, weight=600)
        l, r = row['length_m']
        text(x+65, y+67, f"{(row['samples']-1)/1000:.2f} s     左 {l[0]:.2f} m     右 {r[0]:.2f} m", 19, SUB)
        for j, path in enumerate(miniatures[i]):
            line(path + [x+455+j*88, y+50], color, 1.5)
    image.resize((1920, height), Image.Resampling.LANCZOS).save(file)
