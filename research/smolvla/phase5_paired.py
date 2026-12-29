"""SO-101 Phase 5. Run in VS Code next to view_smolvla_15.py.
Default: 100 accepted layouts x three prompts. --count 1 for a quick test.
Only writes a new directory. No hardware, network upload, training or model changes.
The teacher uses ground truth only for building demonstrations and checking contacts.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

PROJECT = Path.home() / "SO-101-learning" / "research" / "smolvla"
if not (Path(__file__).parent / "view_smolvla_15.py").exists():
    sys.path.insert(0, str(PROJECT))
import view_smolvla_15 as v

REPO = "local/so101_paired"
OUTPUT = v.ROOT / "outputs" / "smolvla_phase5"
LABELS = v.task_labels(None)
SEED, HOLDOUT, OLD = 1002026, 73018, 73017
FRAMES = 12 * v.FPS
COMMON = 10  # t=0..9 observations precede the first target-dependent command


class Unreachable(ValueError):
    pass


def ik(m, d, xy, z, dx=.0062):
    """Numerical IK for a downward jaw. Offsets are in metres in the gripper frame."""
    body = d.body("gripper")
    goal = np.array([*xy, z])

    def at(u):
        pan, lift, elbow = u
        flex = min(1.62, np.pi / 2 - lift - elbow)
        d.qpos[:6] = [pan, lift, elbow, flex, pan + .0487, .3]
        mj.mj_kinematics(m, d)
        return body.xpos + body.xmat.reshape(3, 3) @ np.array([dx, 0, -.090])

    u = np.array([-np.arctan2(xy[1], xy[0] - .04), -.12, .4])
    for _ in range(24):
        pt = at(u)
        if np.linalg.norm(goal - pt) < .00005:
            break
        jac = np.column_stack([(at(u + axis * .0001) - pt) / .0001 for axis in np.eye(3)])
        step = np.linalg.lstsq(jac, goal - pt, rcond=None)[0]
        u += np.clip(step, -.24, .24)
    error = np.linalg.norm(goal - at(u))
    q = d.qpos[:6].copy()
    if error > .0001 or (q < m.actuator_ctrlrange[:, 0]).any() or (q > m.actuator_ctrlrange[:, 1]).any():
        raise Unreachable(f"IK residual {error:.7f} m, q={q}")
    return q


def plan(m, xy):
    """Position targets (rad), one every 50 ms. Only the original moving jaw actuates."""
    d = mj.MjData(m)
    bin_xy = m.body("blue_bin").pos[:2]
    high = ik(m, d, xy, .105)
    pre = ik(m, d, xy, .023, dx=.0135)
    low = ik(m, d, xy, .023)
    above = ik(m, d, bin_xy, .105)
    drop = ik(m, d, bin_xy, .053)
    cur = np.array([0, -1.5, .5, 0, 0, 0.])
    opened, closed = .52, .123
    commands = []

    def move(q, jaw, n):
        nonlocal cur
        q = q.copy()
        q[5] = jaw
        t = np.arange(1, n + 1) / n
        f = t**3 * (10 + t * (-15 + 6 * t))
        commands.extend(cur + (q - cur) * f[:, None])
        cur = q

    move(cur, opened, 9)
    move(high, opened, 31)
    move(pre, opened, 19)
    move(pre, opened, 3)
    # Translate the wrist slightly as the original one-sided jaw closes.
    move(low, closed, 11)
    move(low, closed, 4)
    move(high, closed, 22)
    move(above, closed, 41)
    move(drop, closed, 15)
    move(drop, closed, 3)
    move(drop, opened, 11)
    move(above, opened, 19)
    move(above, opened, FRAMES - len(commands))
    ctrl = np.asarray(commands, dtype=np.float32)
    v.need(np.isfinite(ctrl).all() and (ctrl >= m.actuator_ctrlrange[:, 0]).all()
           and (ctrl <= m.actuator_ctrlrange[:, 1]).all(), "관절 명령 범위 오류")
    return ctrl


def trial(m, layout, label, attempt, ctrl):
    d = v.reset_world(m, layout)
    audit = v.Contacts(m, label, attempt)
    q = np.empty((FRAMES + 1, m.nq))
    q[0] = d.qpos
    for k, command in enumerate(ctrl):
        d.ctrl[:] = command
        for _ in range(25):
            t = d.time
            mj.mj_step(m, d)
            audit.observe(d, t)
        mj.mj_forward(m, d)
        q[k + 1] = d.qpos
    v.need(np.isfinite(q).all() and abs(d.time - 12) < 1e-6, "물리 적분 오류")
    audit.observe(d, d.time)
    row = audit.report(d, "", 0, 0)
    return q, row, audit.events


def layouts(seed):
    rng = np.random.default_rng(seed)
    return [v.sample_layout(rng) for _ in range(5)]


def layout_key(x):
    return tuple(sorted(tuple(p) for p in x.round(8)))


def collect(m, out, count):
    blocked = set()
    for name, seed in (("regression", OLD), ("heldout", HOLDOUT)):
        pts = layouts(seed)
        blocked.update(map(layout_key, pts))
        v.save_json(out / (name + ".json"), dict(seed=seed, layouts=[
            dict(zip(v.COLORS, x.tolist())) for x in pts]))
    rng = np.random.default_rng(SEED)
    attempts, events, index = [], [], []
    cache = out / "traces"
    cache.mkdir()
    with tqdm(total=count, desc="1/3 무충돌 시범", unit="배치") as bar:
        for attempt in range(1, 10 * count + 1):
            xy = v.sample_layout(rng)
            key = layout_key(xy)
            if key in blocked:
                continue
            blocked.add(key)
            histories, actions, rows = [], [], []
            for label in LABELS:
                try:
                    ctrl = plan(m, xy[label.index])
                    q, r, contacts = trial(m, xy, label, attempt, ctrl)
                    events.extend(contacts)
                    histories.append(q)
                    actions.append(ctrl)
                    reason = r["first_collision"] or ("" if r["success"] else "not_placed")
                except Unreachable as err:
                    r = dict(target_placed="", collision="", success=0, outcome="")
                    reason = str(err)
                rows.append(dict(attempt=attempt, color=label.key, task=label.text,
                                 target_placed=r["target_placed"], collision=r["collision"],
                                 success=r["success"], outcome=r["outcome"], reason=reason,
                                 scene_xy_m=xy.tolist()))
            keep = all(row["success"] for row in rows)
            for row in rows:
                row["accepted"] = int(keep)
                row["episode_index"] = len(index) if keep else ""
                if keep:
                    index.append(row)
            attempts.extend(rows)
            v.save_csv(out / "attempts.csv", attempts)
            if events:
                v.save_csv(out / "contacts.csv", events)
            if keep:
                q = np.stack(histories)
                v.need(np.all(q[:, :COMMON] == q[:1, :COMMON]), "지시별 공통 구간 상태 오류")
                v.need(len({a[:50].tobytes() for a in actions}) == 3, "첫 명령 묶음 중복")
                np.savez_compressed(cache / f"{len(index)//3:04d}.npz", xy=xy, q=q,
                                    action=np.stack(actions))
                bar.update()
            bar.set_postfix(tried=attempt, rejected=attempt - len(index) // 3)
            if len(index) == count * 3:
                break
    v.need(len(index) == count * 3, "시범 수 부족. attempts.csv에서 원인을 확인하세요.")
    v.save_csv(out / "episodes.csv", index)


def make_dataset(root):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    features = {k: dict(dtype="float32", shape=(6,), names=list(v.JOINTS))
                for k in (v.STATE, v.ACTION)}
    features.update({k: dict(dtype="video", shape=(240, 320, 3),
                             names=["height", "width", "channels"])
                     for k in (v.TOP, v.WRIST)})
    return LeRobotDataset.create(
        repo_id=REPO, root=root, fps=v.FPS, robot_type="so101_sim", features=features,
        use_videos=True, video_backend="pyav", streaming_encoding=True,
        encoder_drop_on_full=False, encoder_threads=2, video_files_size_in_mb=32,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", g=1, crf=18, preset="veryfast"))

def preview(out, panels):
    # Side by side, synchronized. No titles or overlays are ever added to policy inputs.
    frames = []
    for k, views in enumerate(zip(*panels, strict=True)):
        img = Image.new("RGB", (960, 518), "#102033")
        draw = ImageDraw.Draw(img)
        for i, (top, wrist) in enumerate(views):
            x = i * 320
            key = v.COLORS[i]
            draw.ellipse((x+12, 12, x+25, 25), fill=v.SWATCH[key])
            draw.text((x+35, 18), "Pick " + key, font=v.ui_font(17), fill="white", anchor="lm")
            draw.text((x+305, 18), f"{k / 10:04.1f} s", font=v.ui_font(14),
                      fill="#c9d6e6", anchor="rm")
            img.paste(Image.fromarray(top), (x, 38))
            img.paste(Image.fromarray(wrist), (x, 278))
            if x:
                draw.line((x, 0, x, 517), fill="#274159")
        frames.append(img.quantize(colors=256, dither=Image.Dither.NONE))
    frames[0].save(out / "phase5_preview.gif", save_all=True, append_images=frames[1:],
                   duration=[100]*(len(frames)-1) + [1000], loop=0, optimize=False)


def export(m, out, root, count):
    import av
    av.logging.set_level(av.logging.ERROR)
    ds = make_dataset(root)
    av.logging.set_libav_level(av.logging.WARNING)
    d = mj.MjData(m)
    try:
        with mj.Renderer(m, height=240, width=320) as renderer, tqdm(
                total=count * 3 * FRAMES, desc="2/3 LeRobot v3", unit="frame",
                mininterval=.6) as bar:
            for j in range(count):
                with np.load(out / "traces" / f"{j+1:04d}.npz") as data:
                    q, actions = data["q"], data["action"]
                shared = []
                panels = [[], [], []]
                for i, label in enumerate(LABELS):
                    for k in range(FRAMES + 1):
                        if k == FRAMES and j:
                            break
                        if k < COMMON and i:
                            top, wrist = shared[k]
                        else:
                            # Render the state BEFORE applying command k, never after it.
                            d.time = k / v.FPS
                            d.qpos[:] = q[i, k]
                            mj.mj_forward(m, d)
                            top = v.image(renderer, d, "top")
                            wrist = v.image(renderer, d, "wrist_cam")
                            if k < COMMON:
                                shared.append((top.copy(), wrist.copy()))
                        if not j and k % 2 == 0:
                            panels[i].append((top.copy(), wrist.copy()))
                        if k == FRAMES:
                            break
                        ds.add_frame({v.STATE:q[i, k, :6].astype(np.float32),
                                      v.ACTION:actions[i, k].copy(), v.TOP:top, v.WRIST:wrist,
                                      "task":label.text})
                        bar.update()
                    ds.save_episode(parallel_encoding=False)
                    bar.set_postfix(layout=j+1, color=label.key)
                if not j:
                    preview(out, panels)
    finally:
        ds.finalize()


def verify(out, root, count):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    info = v.read_json(root / "meta" / "info.json")
    v.need(info["codebase_version"] == "v3.0" and info["fps"] == 20
           and info["total_episodes"] == count * 3 and info["total_frames"] == count * 3 * FRAMES,
           "LeRobot 저장 수량 또는 버전 불일치")
    ds = LeRobotDataset(REPO, root=root, video_backend="pyav")
    for j in tqdm(range(count), desc="3/3 저장본 읽기", unit="배치"):
        with np.load(out / "traces" / f"{j+1:04d}.npz") as f:
            q, actions = f["q"], f["action"]
        for i, label in enumerate(LABELS):
            start = (j*3+i)*FRAMES
            for k in (0, 65, FRAMES-1):
                frame = ds[start+k]
                v.need(frame["task"] == label.text and int(frame["episode_index"]) == j*3+i
                       and int(frame["frame_index"]) == k, f"에피소드 정렬 오류 {j}, {i}, {k}")
                v.need(np.array_equal(frame[v.STATE].numpy(), q[i,k,:6].astype(np.float32))
                       and np.array_equal(frame[v.ACTION].numpy(), actions[i,k]), "상태와 명령 정렬 오류")
                if k == 0:
                    rgb = [frame[key].numpy() for key in (v.TOP, v.WRIST)]
                    if not i:
                        reference = rgb
                    v.need(all(np.array_equal(a,b) for a,b in zip(reference, rgb)),
                           f"저장된 초기 영상 불일치 {j+1}, {label.key}")
    print("저장 및 검사 완료", root, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--reexport", type=Path, help="시범 수집 완료 후 저장이 중단된 실행 폴더")
    args = p.parse_args()
    v.need(args.count > 0, "--count는 양수여야 합니다.")
    m = v.build_world(v.robot_path())
    v.need(np.isclose(m.opt.timestep, .002) and v.FPS == 20, "제어 주기 불일치")
    tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if args.reexport:
        out = args.reexport.resolve()
        cfg = v.read_json(out / "collected.json")
        v.need(not (out / "ready.json").exists(), "이미 저장 검사를 통과한 실행입니다.")
    else:
        out = args.output.resolve() / ("paired_" + tag)
        out.mkdir(parents=True)
        print("시뮬레이션 시범, GPU 학습 없음", out, flush=True)
        collect(m, out, args.count)
        cfg = dict(layouts=args.count, episodes=args.count * 3, frames_per_episode=FRAMES,
                   fps=v.FPS, common_observations=COMMON, train_seed=SEED, heldout_seed=HOLDOUT,
                   regression_seed=OLD, repo_id=REPO, units="absolute joint position (rad)",
                   source="MuJoCo IK teacher", tasks=v.PROMPTS, mujoco=mj.__version__)
        v.save_json(out / "collected.json", cfg)
    root = out / ("lerobot_" + tag)
    export(m, out, root, cfg["layouts"])
    verify(out, root, cfg["layouts"])
    v.save_json(out / "ready.json", dict(cfg, dataset=root.name))
    print("시범", cfg["episodes"], "개, 평가용 5개 배치는 별도 보관")
    print("결과 폴더", out)


if __name__ == "__main__":
    main()
