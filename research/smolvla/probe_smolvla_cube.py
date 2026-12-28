"""SO-101 SmolVLA, fixed-state diagnostics for the FT50 run (Python 3.12).

Only static MuJoCo renders and policy predictions. No physics steps, training,
Hub downloads or hardware. The two position pairs are diagnostic inputs,
not additional benchmark trials. Angles refer to requested joint setpoints.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np

DEFAULT_RUN = "ft50_20261228_173824_640640"
N = 15


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def grasp_sample(root, row):
    # Select the strongest 15-command closing segment in a successful example.
    # It is deliberately aligned to closing, not a random frame or rollout.
    with zipfile.ZipFile(root / row["source"]) as archive:
        raw = archive.read(row["track"] + ".npz")
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Archive changed for seed {row['seed']}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        q, u, cube = data["q"], data["command"], data["cube"]
        if len(q) != len(u) + 1 or len(u) < N:
            raise ValueError("Unexpected demo lengths")
        k = int(np.argmax(q[:-N, 5] - u[N-1:, 5]))
        return k, q[k].copy(), cube[k].copy(), u[k:k+N].copy()


def render(v, world, renderer, agent, row, q=None, pose=None, remove=False):
    world.reset(row)
    if q is not None:
        world.d.qpos[world.qa] = q
    block = world.d.joint("block_free").qpos
    if pose is not None:
        block[:] = pose
        block[3:] /= np.linalg.norm(block[3:])
    if remove:
        block[:3] = [-4., -4., -5.]
    v.mj.mj_forward(world.m, world.d)
    images = {}
    for name in agent.views.values():
        renderer.update_scene(world.d, camera=name, scene_option=world.opts)
        images[name] = renderer.render().copy()
    return images


def predict(agent, seed, q, images):
    agent.reset(seed)
    y = np.asarray(agent.predict(q, images), dtype=float)
    if y.shape != (N, 6) or not np.isfinite(y).all():
        raise ValueError("Expected 15 finite joint commands")
    return np.degrees(y)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def direction_test(v, world, renderer, agent, repeats, out):
    from PIL import Image
    rows = []
    # In the successful archive examples for these two regions, shoulder
    # pan typically goes negative at +Y and positive at -Y. Check the
    # paired shift separately from the stricter sign reversal check.
    for xmm in (200, 230):
        scene = dict(shape="round_bin", draws=1, cube_x=xmm/1000, cube_y=.150,
                     cube_yaw=0., dest_x=.115, dest_y=-.228, dest_yaw=0.)
        def view(**kw):
            return render(v, world, renderer, agent, **kw)
        views = {
            "plus": view(row=scene),
            "minus": view(row=dict(scene, cube_y=-.060)),
            "absent": view(row=scene, remove=True),
        }
        for name, pair in views.items():
            for cam, frame in pair.items():
                Image.fromarray(frame).save(out / f"x{xmm}_{name}_{cam}.png")
        for name in ("plus", "minus"):
            delta = np.abs(views[name]["top"].astype(int) - views["absent"]["top"].astype(int))
            pixels = int((delta.max(axis=-1) > 12).sum())
            print(f"x={xmm} {name} / 상단 영상에서 큐브 제거로 달라진 픽셀 {pixels}")
            if pixels == 0:
                raise RuntimeError("Cube invisible in top input. Inspect saved images.")
        group = []
        for i in range(repeats):
            seed = 170000 + i
            def run(name):
                return predict(agent, seed, v.HOME.copy(), views[name])
            pos, neg, absent = (run(n) for n in ("plus", "minus", "absent"))
            repeat = run("plus")
            a, b, c = (float(u[-1, 0]) for u in (pos, neg, absent))
            result = dict(x_mm=xmm, noise_seed=seed, plus150_pan_deg=a, minus60_pan_deg=b,
                          absent_pan_deg=c, paired_shift_deg=b-a,
                          expected_sign_both=int(a < 0 < b),
                          mean_abs_pan_diff_deg=float(np.abs(pos[:, 0]-neg[:, 0]).mean()),
                          repeat_max_diff_deg=float(np.abs(pos-repeat).max()))
            group.append(result)
            rows.append(result)
        def median(key):
            return np.median([r[key] for r in group])
        print(f"X={xmm} mm | 15번째 어깨 목표각 중앙값 [deg]")
        print(f"  Y+150 {median('plus150_pan_deg'):+.2f} / Y-60 {median('minus60_pan_deg'):+.2f}"
              f" / 큐브 제거 {median('absent_pan_deg'):+.2f}")
        print(f"  같은 난수로 비교한 각도 차이 중앙값 {median('paired_shift_deg'):+.2f} deg"
              f" / 기대 방향으로 양쪽 모두 회전 {sum(r['expected_sign_both'] for r in group)}/{repeats}")
        print(f"  동일 입력 반복 시 최대 편차 {max(r['repeat_max_diff_deg'] for r in group):.5f} deg")
    write_csv(out / "direction.csv", rows)
    print("차이가 양수일수록 기대 방향으로 변합니다. 같은 방향 안에서 각도만 바뀔 수도 있습니다.")
    print("큐브 제거 시에도 명령은 생성됩니다. 움직임 자체는 인식 실패의 증거가 아닙니다.")


def closing_test(v, world, renderer, agent, examples, repeats, out):
    rows, medians = [], []
    print("성공 시연의 파지 직전 상태를 입력합니다. 닫힘량은 양수가 닫는 방향입니다.")
    for row, (k, q, cube, u) in examples:
        images = render(v, world, renderer, agent, row, q, cube)
        start = float(np.degrees(q[5]))
        target = np.degrees(u[:, 5])
        ref_close = start - float(target[-1])
        close = []
        for i in range(repeats):
            seed = 270000 + i
            pred = predict(agent, seed, q, images)[:, 5]
            close.append(start - float(pred[-1]))
            rows.append(dict(scene=row["seed"], frame=k, noise_seed=seed, start_deg=start,
                             demo_close_deg=ref_close, predicted_close_deg=close[-1],
                             gripper_mae_deg=float(np.abs(pred-target).mean())))
        medians.append((ref_close, np.median(close)))
        print(f"  {row['seed']} | 시연 {ref_close:+.2f} / 모델 중앙값 {np.median(close):+.2f} deg")
    write_csv(out / "closing.csv", rows)
    ref, predicted = np.median(medians, axis=0)
    print(f"검증 시연 {len(medians)}개 닫힘량 중앙값 | 시연 {ref:+.2f} / 모델 {predicted:+.2f} deg")
    print("시연과 비슷하면 실제 접근 중 누적 오차를, 훨씬 작으면 파지 구간 학습을 먼저 확인하세요.")
    print("고정 상태에서 예측한 목표 명령입니다. 실제 접촉과 파지 성공률은 별도 평가가 필요합니다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "SO-101-learning")
    parser.add_argument("--run", type=Path, help="Training output folder containing best and settings.json")
    parser.add_argument("--repeats", type=int, default=6, help="Paired noise seeds at each x position")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    root = args.root.resolve()
    source = root / "research" / "smolvla"
    run = (args.run or root / "outputs" / "smolvla_ft" / DEFAULT_RUN).resolve()
    cfg = read_json(run / "settings.json")
    adapter = read_json(run / "best" / "so101_adapter.json")
    src_hash = hashlib.sha256((source/"eval_smolvla_4cases.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if src_hash != cfg["eval_script"]:
        parser.error("This run used a different eval_smolvla_4cases.py. Check the original adapter.")
    if not (run / "best" / "model.safetensors").is_file():
        parser.error("Missing local fine-tuned weights")
    rows = [r for r in cfg["demonstrations"] if r["split"] == "val"]
    if not rows:
        parser.error("Missing validation examples")
    examples = [(r, grasp_sample(root, r)) for r in rows]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.chdir(root)
    sys.path.insert(0, str(source))
    import eval_smolvla_4cases as v
    if v.STRIDE != N or v.TASK != adapter["task"] or v.ROOT.resolve() != root:
        parser.error("Unexpected task, stride or project")
    print(f"SmolVLA step {adapter['best_step']} | {run}")
    print("정지 화면 추론만 실행합니다. 재학습과 120회 평가는 실행하지 않습니다.", flush=True)
    world = v.World(v.ASSETS)
    agent = v.Agent(run / "best")
    if agent.views != adapter["views"]:
        raise ValueError("Camera mapping changed")
    for attr, key in (("smean","state_mean"), ("sstd","state_std"),
                      ("amean","action_mean"), ("astd","action_std")):
        np.testing.assert_allclose(getattr(agent, attr), adapter[key], atol=1e-8, rtol=0)
    out = root / "outputs" / "smolvla_probes" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print("저장 위치", out, flush=True)
    with v.mj.Renderer(world.m, height=192, width=256) as renderer:
        direction_test(v, world, renderer, agent, args.repeats, out)
        closing_test(v, world, renderer, agent, examples, min(3, args.repeats), out)
    print("완료", out)


if __name__ == "__main__":
    main()
