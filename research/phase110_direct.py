"""Evaluate the first unmodified 30-command chunk on each fixed MuJoCo scene.

This test can establish a failed task if the first action is vetoed. It does
not send unapproved actions. A surviving path needs a separate full rollout.
"""
from hashlib import sha256
import importlib.util
import sys
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from phase110_clips import checked, reduce_rgb
from phase110_explore import OUT, open_rig, local_rig, probe, read, write, save, digest
from phase110_labels import fixture
from phase110_rgbpath import predict, SEEDS
import phase09_trajectory as replay


def calibration(path):
    checked(path, replay.sim.CAL)
    spec = importlib.util.spec_from_file_location('lerobot_calibration', path)
    cal = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = cal
    spec.loader.exec_module(cal)
    assert tuple(cal.LEROBOT_JOINT_ORDER) == replay.NAMES
    return cal


def propose(cal, angle, rgb, files):
    native = replay.from_angles(cal, angle)
    err = np.max(abs(replay.to_angles(cal, [native])[0] - angle))
    # Same constant pre-start history and cameras as the original 9n experiment.
    q = np.tile(native, (1, 6, 1)).astype(np.float32)
    frames = reduce_rgb(rgb)[None]
    pred = np.mean([predict(file, q, frames) for file in files], axis=0)[0]
    assert pred.shape == (30, 6) and np.isfinite(pred).all()
    lo, hi = np.array([cal.lerobot_position_bounds(k) for k in replay.NAMES]).T
    return replay.to_angles(cal, pred), int(((pred < lo) | (pred > hi)).sum()), err


def inspect(z, rig, f, cal, files):
    from phase09_policy import observe
    from phase09_compare import stamp
    t, renderer, planner, _ = rig
    seed = int(f['seed'])
    actual = probe(t, seed)
    assert actual['accepted'] and all(actual[k] == f[k] for k in ('scene', 'initial', 'shape'))
    state = z.motion.fb.Robot.read(t)
    with t.mj.Renderer(t.m, height=96, width=128) as camera:
        rgb = observe(t.mj, camera, t.opts, t.d)
    assert rgb.shape == (2, 96, 128, 3) and np.min(rgb.std(axis=(1, 2, 3))) > 1
    # The separate supervisor receives the standard depth observation.
    packet, (_, sensing) = z.view.observe(t, renderer, seed, 0)
    for arm, paths in files.items():
        start = perf_counter()
        u, outside, err = propose(cal, state.q, rgb, paths)
        ms = 1000*(perf_counter()-start)
        rates = z.motion.arm.rates(state.ctrl, u)
        rates_max = z.motion.arm.MAX_RATE
        internal = [float(np.max(abs(np.diff(u[:, :5], n=n, axis=0))))*30**n for n in (1, 2, 3)]
        try:
            gate = z.motion.preview(planner, state, u, {}, packet)
        except z.Stop as exc:
            gate = str(exc)
        assert stamp(t, f['shape']) == f['initial'] and t.d.time == 0
        yield dict(seed=seed, initial=f['initial'], shape=f['shape'], model=arm,
                   image_sha=sha256(rgb.tobytes()).hexdigest(), path_sha=sha256(u.tobytes()).hexdigest(),
                   roundtrip_rad=err, native_outside=outside,
                   range_ok=int(((t.lo <= u) & (u <= t.hi)).all()),
                   peak_v=rates[0], peak_a=rates[1], peak_jerk=rates[2],
                   internal_v=internal[0], internal_a=internal[1], internal_jerk=internal[2],
                   first_delta_rad=np.max(abs(u[0, :5]-state.ctrl[:5])),
                   rate_ok=int((rates <= rates_max).all()), sensing=sensing, gate=gate,
                   issued=0, recovered=0 if gate != 'clear' else '', load_and_infer_ms=ms)


def evaluate(root):
    torch.set_num_threads(1)
    cal = calibration(root/'lerobot_calibration.py')
    files = {}
    for arm in ('state', 'rgb'):
        models = [r for r in read(OUT/'rgb_checkpoints.csv')
                  if r['method'] == arm and float(r['size']) == 1.]
        assert tuple(int(r['seed']) for r in models) == SEEDS
        files[arm] = [checked(root/r['name'], r['sha256']) for r in models]
    plan = dict(source=digest(Path(__file__)), calibration=replay.sim.CAL,
                draws=digest(OUT/'test_draws.csv'), checkpoints=digest(OUT/'rgb_checkpoints.csv'),
                horizon=30, hz=30, condition='both', gate='existing motion.preview before first chunk',
                scoring='first veto fails task, a clear chunk requires further evaluation')
    save(OUT/'direct_protocol.json', plan)
    z = open_rig(root/'direct', root/'weights/depth.joblib')
    with local_rig(z, True) as rig:
        rows = [row for f in fixture('test') for row in inspect(z, rig, f, cal, files)]
        assert len(rows) == 60 and len(set(r['image_sha'] for r in rows)) == 30
        assert len(set(r['path_sha'] for r in rows if r['model']=='state')) == 1
        write(OUT/'direct.csv', rows)
        print('approved', sum(r['gate']=='clear' for r in rows), 'out of', len(rows))
        print('limits', z.motion.arm.MAX_RATE)


if __name__ == '__main__':
    evaluate(Path(sys.argv[1]).resolve())
