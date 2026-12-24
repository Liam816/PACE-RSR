"""Carton-level distribution, plus a measured plan drawing for every start."""

from collections import Counter

from PIL import Image, ImageDraw

from fonts import font
from rgbd9.position_plot import draw_layout

from .report import CARTONS


def plots(root, records):
    rows = [(m, m["trace"]) for m in records]
    by_model = root / "models"
    for i in range(1, 11):
        items = [item for item in rows if item[0]["index"] == i]
        if not items:
            continue
        model = by_model / f"{i:02d}"
        model.mkdir(exist_ok=True, parents=True)
        draw_layout(items, model / "positions.png", title=f"箱型 {i:02d}    /    起点与面单")
    scatter(records, root / "positions.png")


def scatter(records, dest):
    ink = "#162d42"
    gray = "#486074"
    colors = {"+X": "#b4520c", "-X": "#007669", "+Y": "#315fca", "-Y": "#a23480"}
    s = 2
    im = Image.new("RGB", (1800 * s, 1860 * s), "#eff4f7")
    p = ImageDraw.Draw(im)

    def text(x, y, t, size=22, c=ink, b=500, anchor="lm"):
        p.text((x * s, y * s), t, font=font(size * s, b), fill=c, anchor=anchor)

    def line(x, y, u, v, c="#dce5ec", w=1):
        p.line((x * s, y * s, u * s, v * s), fill=c, width=w * s)

    def dot(x, y, c, r=7):
        p.ellipse(
            ((x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s), fill=c, outline="white", width=s
        )

    text(42, 52, f"苏州 K200    /    {len(records)} 条转箱轨迹", 39, ink, 680)
    text(
        42,
        111,
        "横轴为近侧面中点距接缝的距离，左侧是钢桌，右侧是滚筒。纵轴为箱体偏角，逆时针为正。",
        23,
        gray,
    )
    text(1056, 51, "面单所在侧面", 22, gray)
    for j, (face, c) in enumerate(colors.items()):
        dot(1252 + j * 132, 51, c, 10)
        text(1275 + j * 132, 51, face, 25, ink, 640)
    for i, (key, title) in enumerate(CARTONS, 1):
        group = [m for m in records if m["id"] == key]
        x, y = 34 + (i - 1) % 2 * 875, 157 + (i - 1) // 2 * 333
        p.rounded_rectangle(
            (x * s, y * s, (x + 854) * s, (y + 313) * s), radius=17 * s, fill="white"
        )
        text(x + 25, y + 37, f"{i:02}    {title}", 25, ink, 620)
        count = Counter(m["label_face"] for m in group)
        text(
            x + 826, y + 38, f"{len(group)} 条    /    {len(count)} 个面单方向", 21, gray, 520, "rm"
        )
        ux, uy = x + 457, y + 171
        p.rectangle(((ux - 366) * s, (uy - 9) * s, (ux + 366) * s, (uy + 9) * s), fill="#f1f5ec")
        for a in range(-30, 31, 15):
            v = uy - 3 * a
            line(ux - 366, v, ux + 366, v, "#9eb2c2" if not a else "#dce5ec")
            text(ux - 379, v, f"{a:+d}°" if a else "0°", 18, gray, 480, "rm")
        for d in range(-30, 31, 10):
            u = ux - d * 12.2
            line(u, uy - 90, u, uy + 90, "#9eb2c2" if not d else "#dce5ec")
            text(u, uy + 113, f"{d:+d}" if d else "0 cm", 18, gray, 480, "mm")
        for m in group:
            dot(ux - m["front_center_mm"] * 1.22, uy - m["tilt_deg"] * 3, colors[m["label_face"]])
    text(
        42,
        1831,
        "每个点代表一条轨迹。浅绿色区域为正放（±3°）。各箱型目录含逐条俯视图，标注面单与近侧面的两个端点。",
        21,
        gray,
    )
    im.resize((1800, 1860), Image.Resampling.LANCZOS).save(dest)
