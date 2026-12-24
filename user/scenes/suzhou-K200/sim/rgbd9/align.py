"""Measure the registered head view and calibrate the tool finishes on Dec 23."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from capture23.verify import landmarks
from fonts import font
from photo.render import Camera, MODELS
from photo.engine import SIM, sha
from photo.verify import SOURCES, N, identity, decoder, read

OUT = SIM / 'results/rgbd9'
PROFILE = OUT / 'head-fit.json'
REGIONS = ('full', 'workspace', 'moving', 'robot')
VARIANTS = ('standard', 'photo', 'fitted')
# Centre of each fixed 32-level bin. Keep the endpoints anchored to black and white.
KNOTS = np.r_[0, np.arange(16, 256, 32), 255]
# Eight cycles of four seconds train, four seconds validation. Only use
# sparse frames per block, with no updates from validation blocks.
TRAIN = tuple(i for i in range(10, N, 20) if (i//120)%2 == 0)
TEST = tuple(i for i in range(10, N, 20) if (i//120)%2 == 1)
STILLS = (430, 1150, 1390)


class Instrumented(Camera):
    def depth(self, i):
        dist, ids = super().depth(i)
        # Index -1 denotes the static plate. 8 is the old parcel, whose
        # unknown dye/albedo must not be learned for transfer to another SKU.
        self.tags = np.r_[self.materials, -1].astype(np.int8)[ids]
        return dist, ids


def response(knots):
    """One small smooth residual curve per tool finish, independent of time."""
    lut = np.zeros((10, 256, 3), np.float32)
    for mat, block in knots.items():
        for c, values in enumerate(np.asarray(block).T):
            lut[int(mat), :, c] = np.interp(np.arange(256), KNOTS, values)
    return lut


def adjust(rgb, tags, lut):
    # No changes to the measured cardboard or static radiance. Filter the
    # correction at mixed pixels instead of introducing new ID edges.
    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Flatten the lookup table. Negative tag -1 wraps to the static plate.
    indices = tags.astype(np.int32)*256 + v
    offsets = np.take(lut.reshape(-1, 3), indices, axis=0, mode="wrap")
    shift = cv2.GaussianBlur(offsets, (5, 5), .78)
    return cv2.add(rgb, shift, dtype=cv2.CV_8U)


def fit(pairs):
    # Median matched-pixel residuals reject misregistered edges. Shrink
    # sparse bins towards identity, smooth across adjacent brightness levels.
    hist = np.zeros((8, 8, 3, 511), np.int64)
    for _, real, _, rgb, tags in pairs:
        y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        interior = cv2.erode(tags.astype('f'), np.ones((3, 3), 'B')) == cv2.dilate(
            tags.astype('f'), np.ones((3, 3), 'B'))
        mask = interior & (tags >= 0) & (tags < 8)
        ix = (tags[mask].astype('i')*8 + y[mask]//32)*511
        diff = real[mask].astype('i') - rgb[mask] + 255
        for c in range(3):
            hist[:, :, c] += np.bincount(ix + diff[:, c], minlength=64*511).reshape(8, 8, 511)
    counts = hist.sum(axis=-1)
    median = np.argmax(2*hist.cumsum(axis=-1) >= counts[..., None], axis=-1) - 255.
    raw = median.clip(-28, 28)*counts/(counts+3500)
    pad = np.pad(raw, ((0,0),(1,1),(0,0)))
    fit = (.2*pad[:, :-2]+.6*raw+.2*pad[:, 2:])
    return {str(k): np.vstack([np.zeros(3), row, np.zeros(3)]).round(4).tolist()
            for k, row in enumerate(fit)}


def selected(camera, indices):
    wanted = set(indices)
    with decoder(SOURCES[0]) as recording, decoder(SOURCES[1]) as standard:
        for i in range(N):
            real = read(recording, i, 640, 480)
            base = read(standard, i, 640, 480)
            if i in wanted:
                rgb, _ = camera.image(i)
                yield i, real, base, rgb, camera.tags


def benchmark(camera, lut):
    sums = np.zeros((4, 3), 'd')
    counts = np.zeros(4, 'i8')
    rows = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    desk = np.zeros((480,640), 'B')
    desk[235:412, 35:625] = 1
    for i, real, base, rgb, tags in selected(camera, TEST):
        fitted = adjust(rgb, tags, lut)
        masks = [np.ones_like(desk), desk] + [
            cv2.erode(mask.astype('B'), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            for mask in [tags >= 0, (tags >= 0) & (tags < 8)]]
        counts += [cv2.countNonZero(m) for m in masks]
        target = cv2.cvtColor(real, cv2.COLOR_RGB2GRAY)
        for k, sample in enumerate((base, rgb, fitted)):
            err = cv2.absdiff(cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY), target)
            sums[:, k] += [cv2.norm(err, cv2.NORM_L1, m) for m in masks]
        if i in STILLS:
            rows.append((i, real, base, fitted))
    metrics = {region: dict(zip(VARIANTS, (total/count).tolist()))
               for region, total, count in zip(REGIONS, sums, counts)}
    return metrics, rows


def sheet(rows, metrics):
    result = Image.new('RGB', (1920, 110 + len(rows)*482 + 64), '#10161e')
    pen = ImageDraw.Draw(result)
    pen.text((26, 18), '苏州 K200    /    主相机视觉对齐', fill='white', font=font(31,600))
    pen.text((1894, 36), '12 月 23 日采集回放     ·     640 × 480     ·     同一时刻', anchor='rm',
             fill='#c0cfdb', font=font(22))
    for k, name in enumerate(('实拍', '标准仿真', '对齐后仿真')):
        pen.text((25+640*k, 72), name, fill='#8fe4cc' if k==2 else 'white', font=font(23,600))
    for j, (i, *frames) in enumerate(rows):
        for k, fr in enumerate(frames):
            result.paste(Image.fromarray(fr), (k*640,110+j*482))
    a, b = metrics['workspace'], metrics['moving']
    line = (f"同段录像取 {len(TEST)} 帧评估    /    灰度平均绝对误差（0–255）"
            f"       工作区    {a['standard']:.2f} → {a['fitted']:.2f}"
            f"       机械臂、吸盘与纸箱内部    {b['standard']:.2f} → {b['fitted']:.2f}")
    pen.text((25, result.height-35), line, fill='#c0cfdb', font=font(23), anchor='lm')
    result.save(OUT/'alignment.jpg', quality=96, subsampling=0)


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    checks = identity(True)
    cam = Instrumented()
    knots = fit(selected(cam, TRAIN))
    metrics, rows = benchmark(cam, response(knots))
    assert len(rows) == len(STILLS)
    sheet(rows, metrics)
    report = dict(sensor='head', intrinsics=MODELS['head'], capture='dec23',
                  source_sha256=sha(SOURCES[0]), reference_arrays=checks['byte_identical_arrays'],
                  geometry=landmarks(cam.q), train=TRAIN, evaluation=TEST, sheet_indices=STILLS,
                  note='Temporal split for extra finish fit only. Existing plate, camera pose and '
                       'exposure use the same recording. Different 0.600 m deck in free rollouts. '
                       'No corresponding real recordings of these nine rollouts.',
                  grayscale_mae_0_255=metrics, brightness_knots=KNOTS.tolist(), rgb_offsets=knots)
    PROFILE.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
