"""SO-101 SmolVLA 진단. VS Code의 Run Python File로 실행하세요.

기존 view_smolvla_15.py와 같은 환경을 사용합니다. 기존 평가와 가중치는 읽기만 합니다.
첫 관측으로 생성한 50개 명령만 비교합니다. 새 RGB를 받기 전까지의 구간입니다.
각도 차이는 클리핑 전의 팔 5축, 위치는 MuJoCo에서 2.5초 후 양쪽 집게 끝의 중점입니다.
성공 판정이나 실물 제어는 없습니다. --check 는 렌더링과 통계 코드만 검사합니다.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from itertools import combinations
import os
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from tqdm.auto import tqdm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# 같은 폴더에 저장하거나, 기존 프로젝트의 뷰어를 자동으로 찾는다.
sys.path.append(str(Path.home() / "SO-101-learning" / "research" / "smolvla"))
import view_smolvla_15 as v

MODES = ("prompt", "colors", "noise")
CAPTION = {"prompt":"지시 색만 변경", "colors":"큐브 색 배치만 변경", "noise":"추론 시드만 변경"}


def simulate(model, layout, commands):
    d = v.reset_world(model, layout)
    n = round(1 / (v.FPS * model.opt.timestep))
    assert np.isclose(n * model.opt.timestep * v.FPS, 1.0)
    for a in commands:
        d.ctrl[:] = np.clip(a, *model.actuator_ctrlrange.T)
        mj.mj_step(model, d, nstep=n)
    mj.mj_forward(model, d)
    if not np.isclose(d.time, len(commands) / v.FPS) or not np.isfinite(d.qpos).all():
        raise RuntimeError("MuJoCo 진행 상태를 확인해 주세요.")
    ends = [d.geom(name + "_jaw_sph_tip1").xpos for name in ("fixed", "moving")]
    return np.mean(ends, axis=0)[:2] * 1000.0


def images(model, renderer, layout):
    d = v.reset_world(model, layout)
    state = d.qpos[:6].copy()
    top = v.image(renderer, d, "top")
    wrist = v.image(renderer, d, "wrist_cam")
    return tuple(np.repeat(x[None], 3, axis=0) for x in (state, top, wrist))


def compare(commands, pos, targets, seeds):
    # All tensors use layout, color assignment, noise seed and instruction as their first axes.
    pairs = []
    for mode, axis in zip(MODES, (3, 1, 2)):
        shape = list(pos.shape[:4])
        shape[axis] = 1
        for base in np.ndindex(*shape):
            for i, j in combinations(range(3), 2):
                a, b = list(base), list(base)
                a[axis], b[axis] = i, j
                a, b = tuple(a), tuple(b)
                delta = pos[b] - pos[a]
                goal = targets[b] - targets[a]
                dist = np.linalg.norm(goal)
                rotation = np.rad2deg((commands[b] - commands[a])[:, :5])
                pairs.append(dict(change=mode, layout=a[0]+1,
                    color_shift_a=a[1], color_shift_b=b[1], seed_a=int(seeds[a[0], a[2]]),
                    seed_b=int(seeds[b[0], b[2]]), prompt_a=v.COLORS[a[3]], prompt_b=v.COLORS[b[3]],
                    arm_rms_deg=float(np.sqrt(np.mean(rotation**2))),
                    tip_shift_mm=float(np.linalg.norm(delta)), target_shift_mm=float(dist),
                    along_target_mm=float(delta @ goal / dist) if dist else ""))
    return pairs


def check(model, layouts):
    # Purely synthetic positions for checking paired comparisons. No policy is loaded.
    with mj.Renderer(model, height=240, width=320) as renderer:
        a = images(model, renderer, layouts[0])
        b = images(model, renderer, np.roll(layouts[0], -1, axis=0))
        assert np.array_equal(a[0], b[0]) and not np.array_equal(a[1], b[1])
        assert np.array_equal(a[1][0], a[1][2])
    target = np.stack([np.roll(layouts, -i, axis=1) for i in range(3)], axis=1)
    target = np.repeat(target[:, :, None], 3, axis=2) * 1000
    zeros = np.zeros((*target.shape[:4], 50, 6))
    pairs = compare(zeros, target, target, np.tile(np.arange(3), (len(layouts), 1)))
    assert len(pairs) == len(layouts) * 81
    for r in pairs:
        assert np.isclose(r['tip_shift_mm'], r['target_shift_mm'])
        if r['change'] == "noise":
            assert r['tip_shift_mm'] == 0
        else:
            assert np.isclose(r['along_target_mm'], r['target_shift_mm'])
    print("렌더링과 비교 계산 확인 완료. 모델 추론 및 결과 저장은 생략했습니다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=v.DEFAULT_RUN)
    parser.add_argument("--model", type=Path, default=v.DEFAULT_MODEL)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    info, layouts, source, labels = v.load_plan(args.run)
    model = v.build_world(v.robot_path())
    if args.check:
        return check(model, layouts)

    policy = v.Policy(args.model)
    if policy.chunk != 50 or policy.cfg.n_action_steps != 50 or v.FPS != 20:
        raise ValueError("기존 50스텝, 20 Hz 실험용 코드입니다.")
    prompts = [lab.text for lab in labels]
    seeds = np.array([[int(r["noise_seed"]) + i for i in range(3)] for r in source[::3]])
    shape = (len(layouts), 3, 3, 3)
    commands = np.empty((*shape, 50, 6))
    pos = np.empty((*shape, 2))
    targets = np.empty_like(pos)
    trials = []
    out = v.ROOT / "outputs" / "smolvla_probe" / datetime.now().strftime("probe_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print("저장 경로", out)
    with mj.Renderer(model, height=240, width=320) as renderer, tqdm(
            total=len(layouts)*9, desc="SmolVLA", unit="batch") as bar:
        for j, layout in enumerate(layouts):
            for shift in range(3):
                scene = np.roll(layout, -shift, axis=0)
                # No coordinates or color labels from the simulator are passed to the model.
                obs = images(model, renderer, scene)
                for k, seed in enumerate(seeds[j]):
                    batch = policy.encode(*(o.copy() for o in obs), prompts)
                    actions = policy.predict(batch, int(seed))
                    if actions.shape != (3, 50, 6):
                        raise ValueError(f"예상하지 못한 출력 {actions.shape}")
                    commands[j, shift, k] = actions
                    for c, name in enumerate(v.COLORS):
                        key = (j, shift, k, c)
                        xy = simulate(model, scene, actions[c])
                        pos[key] = xy
                        targets[key] = scene[c] * 1000.0
                        trials.append(dict(layout=j+1, color_shift=shift, seed=int(seed), requested=name,
                            x_mm=xy[0], y_mm=xy[1], target_x_mm=targets[key][0], target_y_mm=targets[key][1],
                            distance_mm=np.linalg.norm(xy-targets[key])))
                    bar.update()
    pairs = compare(commands, pos, targets, seeds)
    v.save_csv(out / "positions.csv", trials)
    v.save_csv(out / "paired_changes.csv", pairs)
    np.savez_compressed(out / "commands.npz", actions_rad=commands, tip_mm=pos, target_mm=targets, seeds=seeds)
    v.save_json(out / "settings.json", dict(run=str(args.run), model=str(args.model), prompts=prompts,
                colors=list(v.COLORS), fps=v.FPS, steps=50, seeds=seeds.tolist(),
                axes=["layout","color_shift","seed_index","prompt_index","time_step","joint"]))
    summary = []
    print("첫 2.5초 후의 위치 차이. 집게 끝 간격과 성공률은 계산하지 않습니다.")
    for mode in MODES:
        group = [r for r in pairs if r['change'] == mode]
        av = {col:float(np.mean([r[col] for r in group])) for col in
              ("arm_rms_deg", "tip_shift_mm", "target_shift_mm")}
        direction = float(np.mean([r["along_target_mm"] for r in group])) if mode != "noise" else ""
        summary.append(dict(change=mode, pair_count=len(group), **av, along_target_mm=direction))
        note = f"   목표 이동 방향 성분 {direction:+.1f} mm" if mode != "noise" else ""
        print(f"{CAPTION[mode]}   집게 이동 {av['tip_shift_mm']:.1f} mm   목표 이동 {av['target_shift_mm']:.1f} mm{note}")
    v.save_csv(out / "summary.csv", summary)
    print("결과", out / "summary.csv")


if __name__ == "__main__":
    main()
