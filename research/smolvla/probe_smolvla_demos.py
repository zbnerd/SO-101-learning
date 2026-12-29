"""SmolVLA | 원본 시범에서 지시, 영상, 추론 시드의 영향을 비교합니다.

VS Code에서 Run Python File. 기존 view_smolvla_15.py와 같은 환경이 필요합니다.
--check 는 로컬 메타데이터와 분할만 확인합니다. --data-root 로 로컬 데이터셋 지정 가능.
첫 관측 1개에서 50 스텝을 예측합니다. 각 에피소드의 시범은 하나라서 다른 지시의
성공 여부는 채점할 수 없습니다. 구동, 학습, 모델 변경, 외부 업로드는 없습니다.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import av
import numpy as np
import pyarrow.parquet as pq
import requests
from tqdm.auto import tqdm

sys.path.append(str(Path.home() / "SO-101-learning" / "research" / "smolvla"))
import view_smolvla_15 as v

REV = "1d47ca0df5c9b958acd005817fdb5bf6a1e42bd7"
CACHE = Path.home() / ".cache/huggingface/lerobot/hub/datasets--caspar--so101_multicolor_sim"
SEEDS = (730170000, 730170001, 730170002)
STEPS = 50


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def load_plan(root, model):
    config = v.read_json(model / "train_config.json")
    info = v.read_json(root / "meta/info.json")
    require(config["dataset"]["repo_id"] == v.MULTI and info["fps"] == 20, "Multicolor 20 Hz 전용입니다.")
    require(tuple(info["features"]["action"]["names"]) == tuple(v.JOINTS), "관절 순서를 확인하세요.")
    episodes = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    meta = {r["episode_index"]: r for r in episodes}
    train = set(config["dataset"]["episodes"])
    held = sorted(set(meta) - train)
    require(len(meta) == 150 and len(train) == 135 and len(held) == 15, "학습 에피소드 목록이 다릅니다.")
    tasks = {r["task_index"]: r["task"] for r in pq.read_table(root / "meta/tasks.parquet").to_pylist()}
    require(set(tasks.values()) == set(v.PROMPTS.values()), "지시문이 다릅니다.")
    # 같은 지시와 같은 영상 파일에서 중복 없이 추출해 추가 전송을 줄인다.
    rng = np.random.default_rng(20261229)
    picked = []
    for e in held:
        pool = [j for j in sorted(train) if j not in picked and meta[e]["tasks"] == meta[j]["tasks"]
                and meta[e]["videos/observation.images.top/file_index"] == meta[j]["videos/observation.images.top/file_index"]]
        require(len(pool) > 0, f"학습 비교군을 찾지 못했습니다. episode {e}")
        picked.append(int(rng.choice(pool)))
    selected = {}
    for split, ids in (("train", picked), ("heldout", held)):
        for label, text in v.PROMPTS.items():
            group = [j for j in ids if meta[j]["tasks"] == [text]]
            require(len(group) == 5, "지시별 시범 개수 불일치")
            # 같은 지시, 같은 분할 안에서 다른 에피소드의 두 카메라 영상으로 교체한다.
            for j, other in zip(group, group[1:] + group[:1]):
                selected[j] = dict(split=split, color=label, swap=other)
    jobs = defaultdict(dict)
    for j in selected:
        row = meta[j]
        require(row["length"] >= STEPS and row["data/file_index"] == 0 and row["data/chunk_index"] == 0,
                "데이터 파일 구성 불일치")
        for camera in ("top", "wrist"):
            key = "observation.images." + camera
            prefix = "videos/" + key + "/"
            filename = info["video_path"].format(video_key=key, chunk_index=row[prefix+"chunk_index"],
                                                file_index=row[prefix+"file_index"])
            start = row[prefix+"from_timestamp"] * info["fps"]
            require(abs(start - round(start)) < 1e-4, "영상 타임스탬프 오류")
            jobs[filename][round(start)] = (j, camera)
    return selected, tasks, jobs


def fetch(root, name, files):
    spec = files[name]
    local = root / name
    if local.is_file():
        data = local.read_bytes()
    else:
        url = f"https://huggingface.co/datasets/{v.MULTI}/resolve/{REV}/{name}"
        for attempt in range(3):
            try:
                with requests.get(url, stream=True, timeout=(15, 90)) as res:
                    res.raise_for_status()
                    buf = BytesIO()
                    with tqdm(total=spec["size"], unit="B", unit_scale=True, leave=False,
                              desc=name.split("/")[1] + " " + name.split("/")[-1]) as bar:
                        for part in res.iter_content(256 * 1024):
                            buf.write(part)
                            bar.update(len(part))
                            require(buf.tell() <= spec["size"], "예상 크기 초과")
                    data = buf.getvalue()
                if len(data) != spec["size"]:
                    raise IOError("불완전한 응답")
                break
            except (requests.RequestException, IOError) as exc:
                if attempt == 2:
                    raise RuntimeError(f"Hugging Face 연결 실패. {name} 또는 --data-root 경로를 확인하세요.") from exc
                time.sleep(2 ** attempt)
    require(sha256(data).hexdigest() == spec["lfs_sha256"], f"파일 버전 또는 내용 불일치 {name}")
    return BytesIO(data)


def read_frames(stream, wanted):
    found = {}
    with av.open(stream) as video:
        track = video.streams.video[0]
        track.thread_count = 2
        # 첫 프레임부터 순차 디코딩해 AV1 키프레임 탐색 오차를 피한다.
        for i, fr in enumerate(video.decode(track)):
            if i not in wanted:
                continue
            if fr.pts is not None:
                number = (fr.pts - (track.start_time or 0)) * float(track.time_base) * 20
                require(abs(number-i) < .5, f"영상 프레임과 시간 불일치 {i}")
            rgb = fr.to_ndarray(format="rgb24")
            require(rgb.shape == (240, 320, 3), "영상 해상도 불일치")
            found[wanted[i]] = rgb
            if len(found) == len(wanted):
                break
    require(len(found) == len(wanted), "필요한 영상 프레임이 없습니다.")
    return found


def read_actions(stream, selected, tasks):
    table = pq.read_table(stream, columns=["episode_index","frame_index","task_index","observation.state","action"])
    eid = table["episode_index"].to_numpy()
    idx = table["frame_index"].to_numpy()
    for j, item in selected.items():
        ids = np.flatnonzero((eid == j) & (idx < STEPS))
        ids = ids[np.argsort(idx[ids])]
        require(np.array_equal(idx[ids], np.arange(STEPS)), f"행동 프레임 누락 {j}")
        records = table.take(ids).to_pylist()
        require(all(tasks[r["task_index"]] == v.PROMPTS[item["color"]] for r in records), f"지시 라벨 불일치 {j}")
        item["state"] = np.asarray(records[0]["observation.state"], dtype=np.float32)
        item["gt"] = np.asarray([r["action"] for r in records], dtype=np.float64)
        require(item["state"].shape == (6,) and item["gt"].shape == (STEPS,6)
                and np.isfinite(item["state"]).all() and np.isfinite(item["gt"]).all(), f"시범 확인 필요 {j}")


def rms_deg(x):
    return float(np.rad2deg(np.sqrt(np.mean(np.square(x, dtype=np.float64)))))


def measure(actions, item, other, seed, j):
    target = item["gt"][:, :5]
    pred = actions[:, :, :5].astype(float)
    err, alt1, alt2, swap = [rms_deg(p-target) for p in pred]
    return dict(split=item["split"], episode=j, color=item["color"], seed=seed, swapped_episode=item["swap"],
                matched_deg=err, wrong_prompt_deg=(alt1+alt2)/2, swapped_image_deg=swap,
                text_gain_deg=(alt1+alt2)/2-err, image_gain_deg=swap-err,
                matched_best=float(err < min(alt1,alt2)),
                demo_d2_deg=rms_deg(np.diff(target, n=2, axis=0)),
                pred_d2_deg=rms_deg(np.diff(pred[0], n=2, axis=0)),
                swap_start_state_deg=rms_deg(item["state"]-other["state"]))


def summarize(rows):
    metrics = ["matched_deg","wrong_prompt_deg","swapped_image_deg","text_gain_deg","image_gain_deg",
               "matched_best","demo_d2_deg","pred_d2_deg","swap_start_state_deg"]
    def averages(group):
        return {k: float(np.mean([r[k] for r in group])) for k in metrics}
    per_episode, summary = [], []
    for split in ("train","heldout"):
        sub = [r for r in rows if r["split"] == split]
        for j in sorted({r["episode"] for r in sub}):
            group = [r for r in sub if r["episode"]==j]
            require(len(group) == len(SEEDS), "시드 누락")
            per_episode.append(dict(split=split, episode=j, color=group[0]["color"], **averages(group)))
        cases = [r for r in per_episode if r["split"]==split]
        summary.append(dict(split=split, episodes=len(cases), **averages(cases),
                            text_gain_positive=sum(r["text_gain_deg"]>0 for r in cases),
                            image_gain_positive=sum(r["image_gain_deg"]>0 for r in cases)))
    return per_episode, summary


def run(policy, selected, frames, out):
    rows = []
    with tqdm(total=len(selected)*len(SEEDS), desc="SmolVLA", unit="batch") as bar:
        for j, item in selected.items():
            other = selected[item["swap"]]
            order = [item["color"]] + [c for c in v.COLORS if c != item["color"]] + [item["color"]]
            texts = [v.PROMPTS[c] for c in order]
            obs = [np.stack([frames[e, cam] for e in (j,j,j,item["swap"])]) for cam in ("top","wrist")]
            state = np.repeat(item["state"][None],4,axis=0)
            for seed in SEEDS:
                # Policy.predict repeats the same noise for all four rows.
                batch = policy.encode(state.copy(), obs[0].copy(), obs[1].copy(), texts)
                pred = policy.predict(batch, seed)
                require(pred.shape == (4,STEPS,6) and np.isfinite(pred).all(), "모델 출력 오류")
                rows.append(measure(pred, item, other, seed, j))
                bar.update()
            v.save_csv(out/"by_seed.csv", rows)
    by_ep, summary = summarize(rows)
    v.save_csv(out/"episodes.csv", by_ep)
    v.save_csv(out/"summary.csv", summary)
    print("\n첫 50개 팔 명령과 원본 시범의 RMSE. 작을수록 시범과 가깝습니다.")
    for r in summary:
        print(f"{r['split']:8}  원본 {r['matched_deg']:.2f}°   다른 지시 {r['wrong_prompt_deg']:.2f}°   다른 영상 {r['swapped_image_deg']:.2f}°")
        print(f"          지시 효과 {r['text_gain_deg']:+.2f}° ({r['text_gain_positive']}/{r['episodes']})   영상 효과 {r['image_gain_deg']:+.2f}° ({r['image_gain_positive']}/{r['episodes']})")
        print(f"          명령의 2차 차분 RMS    시범 {r['demo_d2_deg']:.2f}°   모델 {r['pred_d2_deg']:.2f}°")
    print("효과가 양수일수록 원래 입력이 시범 재현에 유리합니다. 괄호는 양수인 에피소드 수입니다.")
    print("결과", out/"summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--model", type=Path, default=v.DEFAULT_MODEL)
    parser.add_argument("--data-root", type=Path, default=CACHE/"snapshots"/REV)
    args = parser.parse_args()
    files = v.read_json(CACHE/"trees"/f"{REV}.json")["files"]
    selected, tasks, jobs = load_plan(args.data_root, args.model)
    name = "data/chunk-000/file-000.parquet"
    mb = sum(files[k]["size"] for k in [name,*jobs] if not (args.data_root/k).is_file()) / 1e6
    for split in ("train","heldout"):
        print(split, sorted(i for i,r in selected.items() if r["split"] == split))
    print(f"최대 약 {mb:.1f} MB 전송 예상 (재시도 제외). 영상과 시범 원본은 메모리에서만 읽습니다.")
    if args.check:
        return
    out = v.ROOT/"outputs"/"smolvla_demo_probe"/datetime.now().strftime("demo_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print("저장 경로",out)
    v.save_json(out/"plan.json",dict(episodes=selected,model=str(args.model),dataset=v.MULTI,revision=REV,
                                    seeds=SEEDS,steps=STEPS,order=["correct","wrong1","wrong2","swapped_rgb"]))
    read_actions(fetch(args.data_root, name, files), selected, tasks)
    frames = {}
    for path, wanted in tqdm(jobs.items(),desc="원본 시범 읽기",unit="video"):
        with fetch(args.data_root, path, files) as stream:
            frames.update(read_frames(stream, wanted))
    policy = v.Policy(args.model)
    require(policy.chunk == STEPS and policy.cfg.n_action_steps == STEPS, "50스텝 모델이 필요합니다.")
    run(policy, selected, frames, out)


if __name__ == "__main__":
    main()
