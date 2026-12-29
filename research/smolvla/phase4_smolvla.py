"""SO-101 SmolVLA Phase 4. 기존 15개 지시를 5개 설정에서 비교합니다.

VS Code의 Run Python File로 실행합니다. 기존 eval_smolvla_tasks.py와
view_smolvla_15.py를 같은 폴더 또는 기존 프로젝트에서 불러옵니다.
기존 결과와 모델은 읽기 전용입니다. MuJoCo 전용이며 로봇을 제어하지 않습니다.

--check               모델 추론 없이 설정, 필터와 카메라 검사
--no-gif              GIF만 생략
--resume              가장 최근 실행에서 저장된 배치 이후부터 계속
--resume --folder DIR 특정 실행 이어서 진행
--replay ma7          최근 실행의 ma7 조건을 3D로 재생
--replay stride5 --folder DIR --start 7 --speed 0.5 --paused
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.path.append(str(Path.home() / "SO-101-learning" / "research" / "smolvla"))
import mujoco as mj
import numpy as np
from tqdm.auto import tqdm
import view_smolvla_15 as v
import eval_smolvla_tasks as ev

ROOT = v.ROOT / "outputs" / "smolvla_phase4"
# Flow integration steps, commands executed per new observation, moving average width
CASES = {
    "base": (10, 50, 1),
    "flow20": (20, 50, 1),
    "flow50": (50, 50, 1),
    "stride5": (10, 5, 1),
    "ma7": (10, 50, 7),
}
FPS, T = v.FPS, v.TICKS
DT = 0.002
SUB = 25
METRICS = ("raw_d2_deg", "ctrl_d2_deg", "measured_d2_deg", "first50_ctrl_d2_deg",
           "first50_measured_d2_deg", "max_joint_step_deg")


def smooth(chunk, width):
    """The full predicted chunk is available. Never read future simulator observations."""
    if width == 1:
        return chunk
    out = chunk.copy()
    pad = width // 2
    padded = np.pad(chunk[:, :, :5], ((0, 0), (pad, pad), (0, 0)), mode="edge")
    out[:, :, :5] = np.lib.stride_tricks.sliding_window_view(padded, width, axis=1).mean(
        axis=-1, dtype=np.float64)
    return out


def d2(a):
    delta = np.diff(a[:, :5].astype(np.float64), n=2, axis=0)
    return float(np.rad2deg(np.sqrt(np.mean(delta * delta))))


def motion(raw, ctrl, q):
    actual = q[SUB::SUB, :6]
    return dict(raw_d2_deg=d2(raw), ctrl_d2_deg=d2(ctrl), measured_d2_deg=d2(actual),
                first50_ctrl_d2_deg=d2(ctrl[:50]), first50_measured_d2_deg=d2(actual[:50]),
                max_joint_step_deg=float(np.rad2deg(np.abs(np.diff(ctrl[:, :5], axis=0)).max())))


def prepare(run, model):
    plan = v.load_plan(run)
    cfg = v.read_json(model / "config.json")
    v.need((cfg["chunk_size"], cfg["n_action_steps"], cfg["num_steps"]) == (50, 50, 10),
           "기준 모델 설정이 달라졌습니다. 기존 Multicolor 모델 경로를 확인하세요.")
    v.need(not cfg.get("compile_model") and not cfg.get("rtc_config"), "기존 eager 모델이 필요합니다.")
    v.need(v.read_json(model / "train_config.json")["dataset"]["repo_id"] == v.MULTI,
           "Multicolor 모델을 지정하세요.")
    v.need(FPS == 20 and T == 240 and v.N == 15 and all(int(r["stride"]) == 50 for r in plan[2]),
           "기준 평가의 주기와 시나리오 수가 다릅니다.")
    for i in range(5):
        v.need(len({r["noise_seed"] for r in plan[2][i*3:i*3+3]}) == 1, "지시별 기준 시드 불일치")
    return plan


def signature(run, model, xml, gif):
    # Guard against mixing checkpoints or changed code when continuing a run.
    h = hashlib.sha256()
    for path in [Path(__file__), Path(v.__file__), Path(ev.__file__), xml,
                 run/"trials.csv", run/"layouts.json", run/"run.json"]:
        h.update(path.read_bytes())
    for path in sorted(model.rglob("*")):
        if path.is_file():
            st = path.stat()
            h.update(str((str(path.relative_to(model)), st.st_size, st.st_mtime_ns)).encode())
    return dict(model=str(model.resolve()), source=str(run.resolve()), xml=str(xml.resolve()),
                fingerprint=h.hexdigest(), gif=gif,
                packages={k:version(k) for k in ("torch", "lerobot", "transformers", "mujoco", "numpy")},
                cases={k:list(a) for k,a in CASES.items()}, fps=FPS, duration_s=v.DURATION, dt=DT,
                case_fields=["num_steps", "stride", "moving_average"],
                seed_rule="original layout seed + control tick, shared by three prompts",
                filter="Centered edge-padded mean on arm joints 0..4 in each predicted 50-step plan before clipping. Gripper unchanged.",
                d2="Per-trial RMS of second differences at 20 Hz over the five arm joints in degrees. Includes replanning boundaries. Measured positions sampled after each tick.",
                scoring="Original contact audit every 2 ms. Final released target on bin floor with zero unexpected contacts.")


def predict(policy, batch, seed, steps, verify):
    # LeRobot 0.7.1 reads num_steps from the inner VLAFlowMatching config.
    net = policy.net.model
    net.config.num_steps = steps
    if not verify:
        return policy.predict(batch, seed)
    calls = []
    def count(*_):
        calls.append(1)
    hook = net.action_out_proj.register_forward_hook(count)
    try:
        result = policy.predict(batch, seed)
    finally:
        hook.remove()
    v.need(len(calls) == steps, f"필요한 추론 단계 {steps}, 실제 {len(calls)}")
    return result


def rollout(m, renderer, policy, plan, case, i, dest, gif, bar):
    steps, stride, width = CASES[case]
    _, layouts, source, labels = plan
    refs = source[i*3:i*3+3]
    seed = int(refs[0]["noise_seed"])
    names = [lab.text for lab in labels]
    ds = [v.reset_world(m, layouts[i]) for _ in labels]
    audits = [v.Contacts(m, lab, i+1) for lab in labels]
    movie = ev.LayoutGif(i+1, labels) if gif else None
    gif_name = f"layout_{i+1:02d}.gif" if gif else ""
    q = np.empty((3, T*SUB+1, m.nq), dtype=np.float64)
    q[:,0] = [d.qpos.copy() for d in ds]
    raw = np.empty((3,T,6), dtype=np.float32)
    ctrl = np.empty_like(raw)
    infer_s = 0.0
    n = 0
    for k in range(T):
        if k % stride == 0:
            top = np.stack([v.image(renderer, d, "top") for d in ds])
            wrist = np.stack([v.image(renderer, d, "wrist_cam") for d in ds])
            state = np.stack([d.qpos[:6].copy() for d in ds])
            if k == 0:
                v.need(all(np.all(a == a[:1]) for a in (top,wrist,state)), "지시별 초기 관찰이 다릅니다.")
            start = perf_counter()
            batch = policy.encode(state, top, wrist, names)
            pred = predict(policy, batch, seed+k, steps, k==0)
            infer_s += perf_counter()-start
            n += 1
            actions = smooth(pred, width)
        u = k % stride
        raw[:,k] = pred[:,u]
        for j, (d, audit) in enumerate(zip(ds, audits, strict=True)):
            d.ctrl[:] = np.clip(actions[j,u], *m.actuator_ctrlrange.T)
            ctrl[j,k] = d.ctrl
            for h in range(SUB):
                t = d.time
                mj.mj_step(m, d)
                audit.observe(d, t)
                q[j,1+k*SUB+h] = d.qpos
            mj.mj_forward(m,d)
            v.need(np.isfinite(d.qpos).all() and np.isclose(d.time, (k+1)/FPS), "물리 상태 오류")
            if k == T-1:
                audit.observe(d,d.time)
        if movie is not None and k%2 == 1:
            movie.append([v.image(renderer,d,"top") for d in ds], (k+1)/FPS, audits, k==T-1)
        bar.update(1)

    rows, events = [], []
    for j,(d,audit,ref) in enumerate(zip(ds,audits,refs,strict=True)):
        first = audit.events[0] if audit.events else None
        row = audit.report(d,gif_name,stride,seed)
        row.update(case=case,scenario=i*3+j+1,num_steps=steps,window=width,
                   first_pair=(first["geom_a"]+" / "+first["geom_b"]) if first else "",
                   predictions=n, batch_mean_ms=1000*infer_s/n,
                   baseline_matches_original=(int(all(str(row[k])==ref[k] for k in
                          ("target_placed","collision","success","outcome"))) if case=="base" else ""),
                   **motion(raw[j],ctrl[j],q[j]))
        rows.append(row)
        events.extend(audit.events)
    if movie is not None:
        movie.save(dest / gif_name)
    return dict(rows=rows,events=events,q=q,ctrl=ctrl,raw=raw)


def cache(dest,i):
    return dest / f"trace_{i+1:02d}.npz"


def save_trace(path,block):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, q=block["q"], ctrl=block["ctrl"], raw=block["raw"],
                 rows=json.dumps(block["rows"]),events=json.dumps(block["events"]))
    tmp.replace(path)


def read_trace(path):
    with np.load(path,allow_pickle=False) as a:
        return dict(q=a["q"],ctrl=a["ctrl"],raw=a["raw"],
                    rows=json.loads(a["rows"].item()),events=json.loads(a["events"].item()))


def report(folder, entries, labels):
    summary = []
    for case, blocks in entries.items():
        if not blocks:
            continue
        out = folder/case
        rows = [r for b in blocks for r in b["rows"]]
        events = [r for b in blocks for r in b["events"]]
        scores, matrix = ev.write_tables(out, rows, events, labels)
        ev.plot_matrix(out, scores, matrix)
        steps, stride, width = CASES[case]
        totals = scores[-1].copy()
        del totals["requested"]
        summary.append(dict(case=case,num_steps=steps,stride=stride,window=width,**totals,
                      **{k:float(np.mean([r[k] for r in rows])) for k in METRICS},
                      mean_batch_ms=float(np.mean([r["batch_mean_ms"] for r in rows])),
                      model_batches=sum(b["rows"][0]["predictions"] for b in blocks)))
    v.save_csv(folder/"comparison.csv",summary)
    return summary


def joint_csv(dest,blocks):
    with (dest/"joint_trace.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["scenario","layout","color","time_s","new_chunk","chunk_seed"]+
                   [a+"_"+key for a in ("raw","ctrl","q_before","q_after") for key in v.JOINTS])
        for b in blocks:
            for j,row in enumerate(b["rows"]):
                q = b["q"][j,::SUB,:6]
                data = np.column_stack((b["raw"][j],b["ctrl"][j],q[:-1],q[1:])).round(7).tolist()
                for t,vals in enumerate(data):
                    rem = t % row["stride"]
                    w.writerow([row["scenario"],row["layout"],row["requested"],t/FPS,int(rem==0),
                                row["noise_seed"]+t-rem,*vals])


def run(folder, m, plan, model, gif):
    v.need(np.isclose(DT,m.opt.timestep) and np.isclose(DT*SUB*FPS,1), "제어 주기 불일치")
    entries = {}
    policy = None
    with mj.Renderer(m,height=240,width=320) as renderer:
        for index,(case,(steps,stride,width)) in enumerate(CASES.items(),1):
            dest=folder/case
            dest.mkdir(exist_ok=True)
            blocks=entries[case]=[]
            print(f"\n[{index}/{len(CASES)}] {case}   추론 {steps}단계   재관측 {stride/FPS:g}초   이동평균 {width}",flush=True)
            with tqdm(total=T*5,desc=case,unit="tick",dynamic_ncols=True) as bar:
                for i in range(5):
                    path=cache(dest,i)
                    if path.is_file():
                        block=read_trace(path)
                        bar.update(T)
                    else:
                        if policy is None:
                            policy=v.Policy(model)
                        bar.set_postfix_str(f"layout {i+1}/5")
                        block=rollout(m,renderer,policy,plan,case,i,dest,gif,bar)
                        save_trace(path,block)
                    blocks.append(block)
                    for row in block["rows"]:
                        tqdm.write(f"  {case}  {i+1:02d} {row['requested']:6}   안착 {row['target_placed']}   "
                                   f"충돌 {row['collision']}   성공 {row['success']}   "
                                   f"실측 2차 차분 {row['measured_d2_deg']:.2f}°   {row['first_collision']}")
            summary=report(folder,entries,plan[3])
            joint_csv(dest,blocks)
            # Only small summaries are needed for earlier conditions.
            for block in blocks:
                for key in ("raw","ctrl","q"):
                    del block[key]
            if case=="base":
                matches=sum(r["baseline_matches_original"] for b in blocks for r in b["rows"])
                print(f"기존 평가와 안착 및 충돌 결과 일치 {matches}/15")
                if matches!=15:
                    print("주의. 기존 실행과 차이가 있어 이번 base를 기준으로 비교합니다.")
    print("\n조건        무충돌 안착    안착     충돌 시도     명령 변화    실측 변화")
    for s in summary:
        print(f"{s['case']:<10} {s['collision_free_placements']:2}/15        {s['placed']:2}/15    "
              f" {s['collision_trials']:2}/15          {s['ctrl_d2_deg']:.2f}°       {s['measured_d2_deg']:.2f}°")
    print("변화량은 팔 5축의 20 Hz 2차 차분 RMS입니다. 무충돌 안착만 성공으로 집계합니다.")
    print("비교표",folder/"comparison.csv")
    print("재생 예시   python",Path(__file__).name,"--replay ma7")


def check(m, plan):
    # Local wiring only. No model loading, new evaluation, or saved results.
    u=np.random.default_rng(19).normal(size=(3,50,6)).astype(np.float32)
    f=smooth(u,7)
    expected=np.stack([u[:,np.clip(np.arange(k-3,k+4),0,49),:5].astype(float).mean(axis=1)
                       for k in range(50)],axis=1)
    v.need(np.allclose(f[:,:,:5],expected) and np.array_equal(u[:,:,5],f[:,:,5]) and
           np.array_equal(u,smooth(u,1)), "필터 확인 실패")
    v.need(d2(f[0])<d2(u[0]) and d2(np.zeros_like(f[0]))==0, "지표 확인 실패")
    v.need(np.isclose(m.opt.timestep*SUB*FPS,1), "제어 주기 불일치")
    with mj.Renderer(m,height=240,width=320) as renderer:
        for layout in plan[1]:
            d=v.reset_world(m,layout)
            for cam in ("top","wrist_cam"):
                v.need(v.image(renderer,d,cam).shape==(240,320,3),"카메라 오류")
    print("배치 5개, 지시 3개, 카메라, 이동평균, 주기와 지표 검사 완료. GPU 추론은 생략했습니다.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--resume",action="store_true")
    mode.add_argument("--replay",choices=CASES)
    p.add_argument("--folder",type=Path,help="재생 또는 이어서 실행할 폴더")
    p.add_argument("--run",type=Path,default=v.DEFAULT_RUN)
    p.add_argument("--model",type=Path,default=v.DEFAULT_MODEL)
    p.add_argument("--no-gif",action="store_true")
    p.add_argument("--start",type=int,choices=range(1,16),default=1)
    p.add_argument("--speed",type=float,choices=v.SPEEDS,default=1.)
    p.add_argument("--loop",action="store_true")
    p.add_argument("--paused",action="store_true")
    args=p.parse_args()
    if args.folder and not (args.resume or args.replay):
        p.error("--folder는 --resume 또는 --replay와 함께 사용하세요.")
    folder=None
    if args.resume or args.replay:
        folder=args.folder or next(iter(sorted((p.parent for p in ROOT.glob("phase4_*/settings.json")),
                                                reverse=True)),None)
        v.need(folder is not None, "저장된 Phase 4 실행이 없습니다.")
        settings=v.read_json(folder/"settings.json")
        args.run, args.model = Path(settings["source"]), Path(settings["model"])
        if args.replay:
            dest=folder/args.replay
            v.need(all(cache(dest,i).is_file() for i in range(5)), "이 조건이 아직 완료되지 않았습니다.")
            m=v.build_world(Path(settings["xml"]))
            blocks=[read_trace(cache(dest,i)) for i in range(5)]
            rows=[r for b in blocks for r in b["rows"]]
            trace=(np.concatenate([b["q"] for b in blocks]),np.concatenate([b["ctrl"] for b in blocks]),rows)
            print("MuJoCo",args.replay,dest,"\nSpace 재생/정지   ↑↓ 배속   P/N 시나리오   F 충돌   Esc 종료")
            v.player(m,trace,args)
            return
    plan=prepare(args.run,args.model)
    xml=v.robot_path(plan[0]["arguments"].get("robot_xml"))
    m=v.build_world(xml)
    if args.check:
        check(m,plan)
        return
    if args.resume:
        gif=settings["gif"]
        v.need(settings==signature(args.run,args.model,xml,gif),"파일이나 환경이 변경됐습니다. 새로 실행하세요.")
    else:
        gif=not args.no_gif
        folder=ROOT/datetime.now().strftime("phase4_%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True,exist_ok=False)
        v.save_json(folder/"settings.json",signature(args.run,args.model,xml,gif))
        v.save_json(folder/"layouts.json",v.read_json(args.run/"layouts.json"))
    print("SmolVLA Phase 4    5개 조건 × 15회    20 Hz    12초")
    print("결과 폴더",folder,flush=True)
    run(folder,m,plan,args.model,gif)


if __name__=="__main__":
    main()
