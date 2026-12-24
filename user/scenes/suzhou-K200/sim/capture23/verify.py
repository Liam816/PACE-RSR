"""Check the measured replay, box projection and all six video tiles."""
import json
import subprocess
import hashlib
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import tables
from build import AJ, CJ, SJ, HALF, FRONT, LATERAL, STROKE, DEFORM
from .model import XML
from .registration import DIR, N, MODELS, sensor, feedback, table
from .track import CHECK
from .regression import SAMPLE, compare_frames, compare_states, fingerprint
from .compare import SOURCES, NAMES, PLACES, W, H, TW, TH, OUT, WRIST, MOVIE


def percentiles(a):
    return np.percentile(a, [50, 90, 100]).tolist()


def project(points):
    p, cam = sensor('head')
    k = MODELS['head']
    x, y, z = np.moveaxis((points-p) @ cam, -1, 0)
    x, y = x/z, y/z
    k1, k2, p1, p2, k3 = k['distortion']
    radius = x*x+y*y
    scale = 1+radius*(k1+radius*(k2+radius*k3))
    x, y = x*scale, y*scale
    return np.stack([k['cx']+k['fx']*(x+2*p1*x*y+p2*(radius+2*x*x)),
                     k['cy']+k['fy']*(y+2*p2*x*y+p1*(radius+2*y*y))], -1)


def landmarks(q):
    pos = q[:, -7:-4]
    R = Rotation.from_quat(np.roll(q[:, -4:], -1, axis=1)).as_matrix()
    a, b, h = HALF
    offsets = np.array([[-a,b,h], [-a,-b,h], [a,-b,h], [a,b,h]])
    world = pos[:, None, :] + offsets @ R.transpose(0, 2, 1)
    corners = project(world)
    track = np.load(DIR/'track.npz')
    references = [np.linalg.norm(corners[i, j]-pt)
                  for i, row in CHECK.items() for j, pt in enumerate(row) if pt]
    error = np.linalg.norm(corners-track['corners_px'], axis=2)
    center = np.linalg.norm(project(world.mean(1))-track['center_px'], axis=1)
    x, y, yaw = table()
    near = x - tables.DEPTH/2*np.cos(yaw) - tables.DECK_LENGTH/2*abs(np.sin(yaw))
    underside = world-2*h*R[:, None, :, 2]
    local = (underside-[x,y,tables.H]) @ Rotation.from_euler('z', yaw).as_matrix()
    margins = np.stack([local[:,:,0]+tables.DEPTH/2, tables.DEPTH/2-local[:,:,0],
                        local[:,:,1]+tables.DECK_LENGTH/2+tables.LINE_LENGTH,
                        tables.DECK_LENGTH/2-local[:,:,1]], -1)
    assert np.median(references) < 5 and np.median(center) < 4
    return dict(head_manual_count=len(references), head_manual_px_p50_p90_max=percentiles(references),
                fitted_corners_px_p50_p90_max=percentiles(error),
                fitted_center_px_p50_p90_max=percentiles(center),
                deck_front_gap_m=near-FRONT, bottom_corner_margins_mm=(1000*margins.min((0,1))).tolist(),
                minimum_bottom_z_over_plane_mm=float(1000*local[:,:,2].min()))


def states():
    record = np.load(DIR/'record.npz')
    a = dict(np.load(OUT/'capture.npz'))
    assert all(np.isfinite(x).all() and len(x) == N for x in a.values())
    assert np.allclose(a['time'], record['timestamp'], rtol=0, atol=1.e-5)
    np.testing.assert_allclose(a['feedback'], feedback(), atol=1.e-9)
    np.testing.assert_array_equal(a['ctrl'], a['qpos'][:, AJ])
    assert np.array_equal(a['valid'], record['observation.suction_valid'])
    v = record['observation.suction'].astype(bool)
    for i in range(1, N):
        v[i, ~a['valid'][i]] = v[i-1, ~a['valid'][i]]
    np.testing.assert_array_equal(a['valves'], v)
    compression = a['compression']
    displacement = np.linalg.norm(a['lateral'], axis=-1)
    assert compression.shape == displacement.shape == (N,2,14)
    assert compression.min() >= 0 and compression.max() <= STROKE+1.e-9
    assert displacement.max() <= LATERAL+1.e-9
    assert max(displacement[-1].max(), compression[-1].max()) < 1.e-5
    assert not a['sealed'][:365].any() and not a['sealed'][:,0].any() and not a['sealed'][590:].any()
    if DEFORM:
        np.testing.assert_array_equal(compression, a['qpos'][:, CJ])
        np.testing.assert_array_equal(a['lateral'], a['qpos'][:, SJ])
        assert a['sealed'].any() and displacement[a['sealed']].max() > .001
        assert (compression[590:641,1].max(axis=1) > .001).all()
        for hand in range(2):
            push = a['cup_force'][1050:, hand] > .01
            assert compression[1050:,hand][push].max() > .001 and displacement[1050:,hand][push].max() > .001
    else:
        assert not compression.any() and not displacement.any()
    skew = np.abs(np.diff(record['observation.camera_time'], axis=1))*1000
    return dict(deformation=DEFORM, capture_clock_duration_to_last_sample_s=float(a['physics_time'][-1]),
                camera_pair_skew_ms_p50_p90_max=percentiles(skew), peak_sealed=int(a['sealed'].sum((1,2)).max()),
                axial_peak_mm=1000*compression.max(), lateral_peak_mm=1000*displacement.max(),
                post_vent_590_640_peak_per_frame_mm_p50_p90_max=percentiles(compression[590:641,1].max(1)*1000),
                reprojection=landmarks(a['qpos']), v1_states=compare_states(a, DEFORM))


def probe(path, size, count=N):
    args = ['ffprobe', '-v','error','-select_streams','v:0','-show_entries',
            'stream=width,height,avg_frame_rate,nb_frames,duration', '-of','json', str(path)]
    info = json.loads(subprocess.check_output(args))['streams'][0]
    assert int(info['nb_frames']) == count and info['avg_frame_rate'] == '30/1'
    assert abs(float(info['duration'])-count/30) < 1e-4
    assert (info['width'],info['height']) == size
    return info


def videos():
    movie = MOVIE
    paths = [*SOURCES, movie]
    names = [*NAMES, 'comparison']
    sizes = {movie:(W,H), WRIST:(TW,TH)}
    streams = {name: probe(path,sizes.get(path,(640,480))) for name,path in zip(names,paths,strict=True)}
    assert {name: (y,x) for name,(x,y,w,h) in zip(NAMES, PLACES)} == {
        'real_head': (110,60), 'sim_head': (110,880), 'overview': (110,1700),
        'real_fisheye': (730,60), 'sim_fisheye': (730,880), 'right_wrist': (730,1700)}
    sample = list(SAMPLE)
    fingerprints = []
    sources = [cv2.VideoCapture(str(p)) for p in paths]
    diffs = []
    full = np.empty((N,6))
    visible = np.empty(N)
    neutral = 0
    try:
        for i in range(N):
            frames = []
            for stream in sources:
                ok,pixels = stream.read()
                if not ok:
                    raise EOFError(i)
                frames.append(pixels)
            image = frames[-1]
            row = []
            tiles = []
            for j,(x,y,w,h) in enumerate(PLACES):
                # Equal-size thumbnails make it feasible to compare every
                # stream at every index. Ignore label overlays and corner masks.
                crop = image[y:y+h,x:x+w]
                src = cv2.resize(frames[j],(100,75),interpolation=cv2.INTER_AREA)
                dst = cv2.resize(crop,(100,75),interpolation=cv2.INTER_AREA)
                full[i,j] = cv2.absdiff(src,dst)[11:-3,3:-3].mean()
                if j==5:
                    b,g,r = cv2.split(dst[11:-3,3:-3].astype(np.int16))
                    visible[i] = ((g-r>25) & (g-b>9)).mean()
                if i in sample:
                    tiles.append(fingerprint(crop))
                    expected = cv2.resize(frames[j],(w,h),interpolation=cv2.INTER_CUBIC)
                    row.append(float(cv2.absdiff(expected[80:-24],crop[80:-24]).mean()))
            if i in sample:
                fingerprints.append(tiles)
                diffs.append(row)
                surround = np.vstack([image[:105], image[1336:],
                                      image[713:727]]).astype(np.int16)
                b,g,r = cv2.split(surround)
                neutral = max(neutral, int((np.minimum(b,g)-r).max()))
        assert not any(s.grab() for s in sources)
    finally:
        for stream in sources:
            stream.release()
    assert full.max()<10 and np.max(diffs)<10, (full.max(),np.max(diffs))
    assert visible.min()>.04, (np.argmin(visible), visible.min())
    assert neutral < 35, neutral
    return dict(streams=streams, fully_decoded=N, frames_compared_per_tile=N,
                tile_order=NAMES, checked_indices=sample,
                minimum_visible_green_fraction=float(visible.min()),
                minimum_visible_green_index=int(visible.argmin()),
                maximum_thumbnail_error_per_tile=full.max(0).tolist(),
                maximum_mean_abs_pixel_error_per_tile=np.max(diffs,axis=0).tolist(),
                v1_tiles=compare_frames(fingerprints, DEFORM),
                peak_cyan_excess_on_sampled_bars=neutral)


if __name__ == '__main__':
    results = states()
    print(json.dumps(results, indent=2), flush=True)
    results.update(videos())
    artifacts = [XML, OUT/'capture.npz', MOVIE, OUT/'strokes.csv', OUT/'lateral.csv', WRIST, *SOURCES[:3]]
    if DEFORM and (OUT/'cups.mp4').exists():
        path = OUT/'cups.mp4'
        results['detail'] = probe(path, (1920,1080), 1380)
        subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-f','null','-'], check=True)
        artifacts.append(path)
    results['sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts}
    (OUT/'verification.json').write_text(json.dumps(results, indent=2)+'\n')
    print('Verified', N, 'frames per stream.', results['maximum_mean_abs_pixel_error_per_tile'])
