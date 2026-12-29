"""SO-101 Multicolor 1000. Run Python File in VS Code for one epoch and validation.

--prepare       Verify archive and write the fixed split, without loading a model.
--check         Also run a small CPU preflight, no optimizer update.
--resume latest Resume the newest recovery from this experiment.
--val           Repeat validation on the last export or use --model PATH.
--test          Explicit final test, requires --model PATH.

Uses the local project's existing camera, policy and batching helpers. No downloads.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if "--check" in sys.argv or "--prepare" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm

PROJECT = Path.home() / "SO-101-learning"
SCRIPTS = PROJECT / "research" / "smolvla"
sys.path.insert(0, str(SCRIPTS))
import multicolor_8000 as common
from multicolor_8000 import KEYS, STATE, JOINTS, RENAME, require, read, save, digest, stamp, prompt, v

NAME = "so101_multicolor_sim_1000"
ARCHIVE = SCRIPTS / (NAME + ".zip")
OUT = PROJECT / "outputs" / "smolvla_single_1000"
MANIFEST = "57e3138547bf658fabaaf71532bad09ec896b3bee7a9320c8cfa3256ae2cfd18"
BASE_REV = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
BASE_SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
BASE = v.HUB / "models--lerobot--smolvla_base" / "snapshots" / BASE_REV
VLM = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
COLORS = ("red", "yellow", "green")
TASKS = ("red", "green", "yellow")
PARTS = ("train", "val", "test")
QUOTAS = {
    "fixed": {"red": (35, 8, 7), "yellow": (35, 7, 8), "green": (35, 7, 8)},
    "varied": {"red": (199, 42, 43), "yellow": (198, 43, 42), "green": (198, 43, 42)},
}
LENGTH, HORIZON, BATCH = 172, 50, 4
PER_EPOCH = 700 * LENGTH // BATCH
SPLIT_SEED = 8103


def sha(data):
    return hashlib.sha256(data).hexdigest()


def group(e):
    return ("fixed" if e < 150 else "varied"), TASKS[e % 3]


def split_episodes(layouts):
    # Preserve the original 6 validation and 9 test IDs in their old roles.
    original = {"val": [3, 21, 19, 25, 17, 104], "test": [51, 120, 141, 43, 46, 142, 113, 131, 143]}
    reserved = set(original["val"] + original["test"])
    split = {key: [] for key in PARTS}
    for kind, by_color in QUOTAS.items():
        for color, (ntrain, nval, ntest) in by_color.items():
            members = [i for i in range(1000) if group(i) == (kind, color)]
            require(len(members) == ntrain + nval + ntest, "그룹 크기 불일치")
            pools = defaultdict(list)
            for e in members:
                if e not in reserved:
                    side = int(e >= 150 and float(layouts[e]["box_y_m"]) > 0)
                    pools[side].append(e)
            for pool in pools.values():
                pool.sort(key=lambda e: sha(f"{SPLIT_SEED}/{e}".encode()))
            for part, total in (("val", nval), ("test", ntest)):
                chosen = [e for e in original[part] if e in members]
                if kind == "fixed":
                    count = total - len(chosen)
                    chosen.extend(pools[0][:count])
                    del pools[0][:count]
                else:
                    # Keep both sides of the workspace represented in each evaluation group.
                    left = total // 2 + int(total % 2 == 1 and color == "yellow")
                    for side, count in enumerate((left, total - left)):
                        chosen.extend(pools[side][:count])
                        del pools[side][:count]
                require(len(chosen) == total, "평가 할당 오류")
                split[part].extend(chosen)
            split["train"].extend(e for pool in pools.values() for e in pool)
    for key in PARTS:
        split[key].sort()
    require(sorted(sum(split.values(), [])) == list(range(1000)), "중복 또는 누락 에피소드")
    require([len(split[k]) for k in PARTS] == [700, 150, 150], "분할 수 오류")
    for i, part in enumerate(PARTS):
        counts = Counter(group(e) for e in split[part])
        require(all(counts[k, c] == QUOTAS[k][c][i] for k in QUOTAS for c in COLORS), "층화 분할 오류")
    return split


def csv_file(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixed_file(path, value):
    if path.exists():
        require(read(path) == value, f"기존 분할 또는 정규화 설정이 다릅니다. {path}")
    else:
        save(path, value)


class Data:
    def __init__(self, out):
        self.out = out
        self.index, self.video, self.count = {}, {}, {}
        with zipfile.ZipFile(ARCHIVE) as z:
            sums = z.read(NAME + "/SHA256SUMS")
            require(sha(sums) == MANIFEST, "원본 ZIP의 SHA256SUMS가 다릅니다.")
            self.hashes = {key: value for value, key in
                           (line.split("  ", 1) for line in sums.decode().splitlines())}
            info = json.loads(self.get(z, "meta/info.json"))
            require((info["total_episodes"], info["total_frames"], info["fps"]) == (1000, 172000, 20),
                    "데이터 크기 또는 FPS 불일치")
            for key in (STATE, "action"):
                require(info["features"][key]["names"] == JOINTS, "관절 순서 불일치")
            for key in KEYS:
                require(info["features"][key]["shape"] == [240, 320, 3], "카메라 크기 오류")
            def table(key):
                return pq.read_table(pa.BufferReader(self.get(z, key)), use_threads=False)
            tasks = table("meta/tasks.parquet").to_pylist()
            require({r["task_index"]: r["task"] for r in tasks} == {i: prompt(i) for i in range(3)},
                    "자연어 지시문 불일치")
            layouts = list(csv.DictReader(io.StringIO(self.get(z, "provenance/layouts.csv").decode("utf-8-sig"))))
            self.layouts = {int(row["episode_index"]): row for row in layouts}
            require(len(layouts) == 850 and sorted(self.layouts) == list(range(150, 1000)), "배치 ID 오류")
            require(all(row["target"] == group(e)[1] for e, row in self.layouts.items()), "색 라벨 불일치")
            self.split = split_episodes(self.layouts)
            self.split_sha = sha(json.dumps(self.split, sort_keys=True).encode())
            episodes = table("meta/episodes/chunk-000/file-000.parquet")
            meta = [k for k in episodes.column_names if not k.startswith("stats/")]
            self.map_videos(episodes.select(meta).to_pylist(), info)
            tables = [table(f"data/chunk-000/file-{j:03d}.parquet") for j in range(2)]
            require([len(t) for t in tables] == [25800, 146200], "데이터 파일 크기 불일치")
            rows = pa.concat_tables(tables)
            all_ids = np.arange(172000)
            for key, expected in (("index", all_ids), ("frame_index", all_ids % LENGTH),
                                  ("episode_index", all_ids // LENGTH), ("task_index", all_ids // LENGTH % 3)):
                require(np.array_equal(rows[key].to_numpy(), expected), f"프레임 순서 오류 {key}")
            np.testing.assert_allclose(rows["timestamp"].to_numpy(), (all_ids % LENGTH) / 20, atol=1e-5)
            self.arrays, self.stats = {}, {}
            for key in (STATE, "action"):
                arr = np.asarray(rows[key].to_pylist(), dtype=np.float32).reshape(1000, LENGTH, 6)
                require(np.isfinite(arr).all(), "유효하지 않은 관절값")
                self.arrays[key] = arr
                tr = arr[self.split["train"]].astype(np.float64).reshape(-1, 6)
                self.stats[key + ".mean"] = tr.mean(axis=0).astype(np.float32)
                self.stats[key + ".std"] = tr.std(axis=0).astype(np.float32)
                require((self.stats[key + ".std"] > 0).all(), "표준편차 0")
            seen = {}
            for part, ids in self.split.items():
                for e in ids:
                    key = sha(self.arrays["action"][e].tobytes())
                    require(seen.setdefault(key, part) == part, f"분할 간 궤적 중복 {e}")
        self.report()

    def get(self, z, key):
        data = z.read(NAME + "/" + key)
        require(sha(data) == self.hashes[key], f"파일 손상 {key}")
        return data

    def map_videos(self, rows, info):
        starts = defaultdict(list)
        require(len(rows) == 1000, "에피소드 수 오류")
        for e, row in enumerate(rows):
            require(row["episode_index"] == e and row["tasks"] == [prompt(e)] and
                    row["length"] == LENGTH and row["dataset_from_index"] == LENGTH * e and
                    row["dataset_to_index"] == LENGTH * (e + 1) and row["data/file_index"] == int(e >= 150),
                    f"메타데이터 불일치 {e}")
            for key in KEYS:
                prefix = f"videos/{key}/"
                path = info["video_path"].format(video_key=key, chunk_index=row[prefix+"chunk_index"],
                                                 file_index=row[prefix+"file_index"])
                raw = float(row[prefix+"from_timestamp"]) * 20
                first = round(raw)
                require(abs(raw-first) < .001 and abs(row[prefix+"to_timestamp"]*20-first-LENGTH) < .001,
                        f"비디오 시간축 오류 {e}")
                self.video[e, key] = path, first
                starts[path].append(first)
        require(len(starts) == 78 and set(starts) == {k for k in self.hashes if k.endswith(".mp4")}, "영상 목록 오류")
        for path, offsets in starts.items():
            self.count[path] = LENGTH * len(offsets)
            require(sorted(offsets) == list(range(0, self.count[path], LENGTH)), "동영상 프레임 불연속")

    def report(self):
        self.out.mkdir(parents=True, exist_ok=True)
        fixed_file(self.out / "split_1000.json", dict(manifest=MANIFEST, split_sha256=self.split_sha,
                   split_seed=SPLIT_SEED, episodes=self.split))
        fixed_file(self.out / "train_stats.json", {k: a.tolist() for k, a in self.stats.items()})
        part_of = {e: part for part in PARTS for e in self.split[part]}
        data = [dict(episode=e, split=part_of[e], bin=group(e)[0], color=group(e)[1], task=prompt(e),
                     box_y_m=self.layouts.get(e, {}).get("box_y_m", "")) for e in range(1000)]
        csv_file(self.out / "split_1000.csv", data)
        print("통 배치     색        train  val  test")
        for kind in QUOTAS:
            for color in COLORS:
                counts = [sum(group(e) == (kind, color) for e in self.split[k]) for k in PARTS]
                print(f"{kind:10} {color:8}", *(f"{n:4}" for n in counts))
        print("총 700 / 150 / 150, 학습 정규화 120,400프레임", self.out, flush=True)

    def verify(self):
        with zipfile.ZipFile(ARCHIVE) as z:
            for path in tqdm(self.hashes, desc="ZIP 무결성", unit="file"):
                self.get(z, path)


    def cache(self, parts):
        # Reuse the existing one-file-at-a-time AV1 worker, isolated from the GPU process.
        common.ROOT, common.REV = self.out, MANIFEST
        paths = {self.video[e, key][0] for part in parts for e in self.split[part] for key in KEYS}
        with zipfile.ZipFile(ARCHIVE) as z, tempfile.TemporaryDirectory(dir=self.out) as folder:
            for rel in tqdm(sorted(paths), desc="두 카메라 준비", unit="video"):
                kind = rel.split("/")[1].split(".")[-1]
                src = Path(folder) / Path(rel).name
                src.write_bytes(self.get(z, rel))
                self.index[rel] = common.cache_camera(src, kind, self.count[rel])
                src.unlink()
        require(shutil.disk_usage(self.out).free > 7 * 1024**3, "모델과 복구본 저장용 여유 공간이 부족합니다.")

    def sample_frames(self, where, temp):
        # CPU check uses only a few training images, without building the whole disk cache.
        from contextlib import closing
        needed = defaultdict(set)
        self.examples = {}
        for e, k in where:
            for key in KEYS:
                path, first = self.video[e, key]
                needed[path].add(first + k)
        with zipfile.ZipFile(ARCHIVE) as z:
            for rel, ids in needed.items():
                src = temp / "sample.mp4"
                src.write_bytes(self.get(z, rel))
                with closing(common.pyav_frames(src)) as frames:
                    for i, buf in enumerate(frames):
                        if i in ids:
                            self.examples[rel, i] = np.frombuffer(buf, np.uint8).reshape(240, 320, 3).copy()
                        if i == max(ids):
                            break
                src.unlink()

    def __getitem__(self, idx):
        import torch
        e, k = divmod(int(idx), LENGTH)
        require(0 <= e < 1000, "잘못된 프레임")
        ids = np.arange(HORIZON) + k
        row = dict(episode_index=e, frame_index=k, task=prompt(e),
                   action=torch.from_numpy(self.arrays["action"][e, np.minimum(ids, LENGTH-1)]),
                   action_is_pad=torch.from_numpy(ids >= LENGTH))
        row[STATE] = torch.from_numpy(self.arrays[STATE][e, k])
        for key in KEYS:
            path, first = self.video[e, key]
            rgb = (common.frame_from_disk(self.index[path], first+k) if path in self.index
                   else self.examples[path, first+k])
            row[key] = torch.from_numpy(rgb).permute(2, 0, 1)
        return row


def make_policy(ds, stage, cpu=False):
    import torch
    from safetensors.numpy import save_file
    from transformers import AutoTokenizer
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    require(BASE.is_dir() and digest(BASE / "model.safetensors") == BASE_SHA, f"순정 Base 파일 확인 필요 {BASE}")
    vlm = v.local_snapshot(VLM, ["config.json", "tokenizer.json", "model.safetensors"])
    require(vlm, "로컬 SmolVLM2 캐시가 필요합니다.")
    stage.mkdir(parents=True)
    cfg = read(BASE / "config.json")
    require(cfg["type"] == "smolvla" and cfg["train_expert_only"] and cfg["freeze_vision_encoder"]
            and cfg["chunk_size"] == HORIZON and cfg["vlm_model_name"] == VLM, "Base 모델 설정 불일치")
    cfg["input_features"] = {STATE: {"type": "STATE", "shape": [6]}}
    for k in RENAME.values():
        cfg["input_features"][k] = {"type": "VISUAL", "shape": [3, 240, 320]}
    cfg.update(push_to_hub=False, device="cpu" if cpu else "cuda")
    save(stage / "config.json", cfg)
    AutoTokenizer.from_pretrained(str(vlm), local_files_only=True).save_pretrained(stage / "tokenizer")
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        spec = read(BASE / name)
        for step in spec["steps"]:
            op = step["registry_name"]
            params = step["config"]
            if op == "rename_observations_processor":
                params["rename_map"] = RENAME
            if op == "tokenizer_processor":
                params["tokenizer_name"] = "tokenizer"
                step["artifacts"] = {"tokenizer_name": "tokenizer"}
            if op in ("normalizer_processor", "unnormalizer_processor"):
                features = dict(cfg["output_features"])
                if op == "normalizer_processor":
                    features.update(cfg["input_features"])
                params["features"] = features
                stats = {key: x for key, x in ds.stats.items() if key.rsplit(".", 1)[0] in features}
                save_file(stats, str(stage / step["state_file"]))
        save(stage / name, spec)
    p = v.Policy(stage, check=True)
    if not cpu:
        require(torch.cuda.is_available(), "CUDA를 확인하세요.")
        p.device = "cuda"
        p.cfg, p.pre, p.post = v.processors(stage, p.device)
        print("GPU", torch.cuda.get_device_name(), flush=True)
    p.cfg.vlm_model_name = str(vlm)
    print("순정 lerobot/smolvla_base 로드", BASE_REV, flush=True)
    p.net = SmolVLAPolicy.from_pretrained(str(BASE), config=p.cfg, local_files_only=True,
                                          strict=True).float().to(p.device).eval()
    for key in ds.stats:
        np.testing.assert_allclose(p.stats[key], ds.stats[key], atol=1e-7)
    return p


def order_for(ds, seed, epoch):
    ids = np.array(ds.split["train"])[:, None] * LENGTH + np.arange(LENGTH)
    return np.random.default_rng(seed + epoch).permutation(ids.ravel()).reshape(PER_EPOCH, BATCH)


def check_cpu(ds):
    import torch
    torch.set_num_threads(3)
    order = order_for(ds, 42, 0)
    require(len(np.unique(order)) == 120400 and set(order.ravel() // LENGTH) == set(ds.split["train"]),
            "학습 프레임 오류")
    with tempfile.TemporaryDirectory(dir=ds.out) as tmp:
        where = [(next(e for e in ds.split["train"] if group(e) == (kind, c)), k)
                 for kind in QUOTAS for c, k in zip(COLORS, (0, 123, 171))]
        ds.sample_frames(where, Path(tmp))
        p = make_policy(ds, Path(tmp) / "processors", cpu=True)
        b, raw = common.training_input(p, ds, where)
        np.testing.assert_allclose(p.post(b["action"]).cpu().numpy(), raw.numpy(), atol=1e-5)
        expected = np.stack([ds.arrays[STATE][e, k] for e, k in where])
        np.testing.assert_allclose(b[STATE].numpy(), (expected-ds.stats[STATE+".mean"]) /
                                   (ds.stats[STATE+".std"] + 1e-8), atol=1e-5)
        require(b["action_is_pad"].sum(1).tolist() == [0, 1, 49] * 2, "패딩 불일치")
        with torch.no_grad():
            one, _ = common.training_input(p, ds, where[:1])
            loss, _ = p.net(one)
            require(torch.isfinite(loss).item(), "CPU 순전파 손실 오류")
            obs, _, _ = common.get_batch(p, ds, where[3:4])
            pred = p.predict(obs, 123)
            print("CPU 검사 통과. 학습용 6개 그룹, 토큰, 영상, 정규화, 패딩, 순전파와 추론", pred.shape)



def config(ds, args):
    return dict(format="single1000-v1", manifest=MANIFEST, split=ds.split_sha, base=BASE_SHA,
                base_repo="lerobot/smolvla_base", revision=BASE_REV, epochs=args.epochs,
                total=PER_EPOCH * args.epochs, seed=args.seed, micro=args.micro, batch=BATCH,
                amp=not args.fp32, lr=args.lr, lerobot=common.metadata.version("lerobot"),
                numpy=np.__version__, torch=common.metadata.version("torch"))


def recovery(p, opt, scaler, run, cfg, n, skips):
    t = p.torch
    final = run / f"recovery_{n:06d}.pt"
    temp = run / f"writing_{n:06d}.part"
    payload = dict(config=cfg, step=n, skips=skips, cpu_rng=t.get_rng_state(), cuda_rng=t.cuda.get_rng_state(),
                   weights={k: w.detach() for k, w in common.recovery_parameters(p.net).items()},
                   optimizer=opt.state_dict(), scaler=scaler.state_dict())
    with temp.open("xb") as stream:
        t.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(final)
    # Only retire a checkpoint created in the same new run. Keep two.
    stale = run / f"recovery_{n-200:06d}.pt"
    if stale.is_file() and not stale.is_symlink():
        try:
            stale.unlink()
        except OSError as exc:
            tqdm.write(f"이전 복구본 유지 {exc}")
    tqdm.write(f"복구본 저장 {final.name}")


def restore(ds, args):
    import torch
    path = args.resume
    if path == "latest":
        path = max(ds.out.glob("fit_*/recovery_*.pt"), key=lambda x: x.stat().st_mtime_ns, default=None)
        require(path, "이 실험의 복구본이 없습니다.")
    path = Path(path).resolve()
    require(path.is_file() and path.name.startswith("recovery_") and path.parent.parent == ds.out.resolve(),
            "해당 실험이 생성한 복구 파일을 지정하세요.")
    info = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    saved = info["config"]
    args.epochs, args.seed, args.lr = saved["epochs"], saved["seed"], saved["lr"]
    args.micro, args.fp32 = saved["micro"], not saved["amp"]
    require(saved == config(ds, args) and 0 < info["step"] <= saved["total"], "분할, 가중치 또는 환경 불일치")
    print("체크포인트 복구", path, info["step"], flush=True)
    return info


def export_model(ds, p, stage, cfg, run, n):
    folder = run / f"step_{n:06d}"
    temp = run / f"exporting_{n:06d}"
    dest = temp / "pretrained_model"
    shutil.copytree(stage, dest)
    p.net.save_pretrained(dest)
    model_config = read(dest / "config.json")
    model_config.update(vlm_model_name=VLM, pretrained_path="lerobot/smolvla_base", push_to_hub=False,
                        optimizer_lr=cfg["lr"], scheduler_warmup_steps=100, scheduler_decay_steps=cfg["total"],
                        scheduler_decay_lr=cfg["lr"] * .1)
    save(dest / "config.json", model_config)
    save(dest / "train_config.json", dict(dataset=dict(repo_id="local/"+NAME, episodes=ds.split["train"]),
         policy=model_config, rename_map=RENAME, steps=n, batch_size=BATCH, seed=cfg["seed"]))
    save(dest / "single_1000.json", dict(config=cfg, step=n, weights_sha256=digest(dest / "model.safetensors")))
    shutil.copyfile(ds.out / "split_1000.json", dest / "split_1000.json")
    temp.rename(folder)
    final = folder / "pretrained_model"
    save(ds.out / "last_export.json", {"model": str(final.resolve())})
    tqdm.write(f"저장 완료 {final}")
    return final


def train(ds, args):
    import torch as t
    state = restore(ds, args) if args.resume else None
    cfg = config(ds, args)
    total = cfg["total"]
    run = ds.out / ("fit_" + stamp())
    run.mkdir()
    stage = run / "processors"
    save(run / "run.json", dict(config=cfg, resume=args.resume, dataset=str(ARCHIVE)))
    print("출력", run, "학습", total, "스텝", flush=True)
    t.manual_seed(args.seed)
    p = make_policy(ds, stage)
    p.net.train()
    params = list(common.recovery_parameters(p.net).values())
    require(len(params) > 0, "학습 파라미터 없음")
    opt = t.optim.AdamW(params, lr=args.lr, betas=(.9, .95), eps=1e-8, weight_decay=1e-10)
    scaler = t.amp.GradScaler("cuda", enabled=cfg["amp"], init_scale=4096.)
    n = skips = 0
    if state is not None:
        common.copy_parameters(p, state.pop("weights"))
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        t.set_rng_state(state["cpu_rng"])
        t.cuda.set_rng_state(state["cuda_rng"])
        n, skips = state["step"], state["skips"]
        del state
    if n == total:
        return export_model(ds, p, stage, cfg, run, n)
    current = -1
    with (run / "train.csv").open("w", encoding="utf-8-sig", newline="") as log, tqdm(
            total=total, initial=n, desc="SmolVLA 700", unit="step", mininterval=.5) as bar:
        writer = csv.writer(log)
        writer.writerow(["step", "epoch", "loss", "lr", "grad", "amp_skips", "vram_gib", "ram_free_gib"])
        ram = common.windows_memory()[0]
        while n < total:
            epoch, pos = divmod(n, PER_EPOCH)
            if epoch != current:
                order = order_for(ds, args.seed, epoch)
                current = epoch
            ids = [divmod(int(i), LENGTH) for i in order[pos]]
            lr = args.lr * ((n+1)/100 if n < 100 else .55+.45*math.cos(math.pi*(n+1-100)/(total-100)))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            running = 0.
            for start in range(0, BATCH, args.micro):
                b, _ = common.training_input(p, ds, ids[start:start+args.micro])
                with t.autocast("cuda", dtype=t.float16, enabled=cfg["amp"]):
                    losses, _ = p.net(b, reduction="none")
                    loss = losses.sum() / BATCH
                require(t.isfinite(loss).item(), "손실이 유한하지 않습니다. 마지막 복구본을 확인하세요.")
                running += loss.item()
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = t.nn.utils.clip_grad_norm_(params, 10., error_if_nonfinite=args.fp32)
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < scale:
                skips += 1
                require(scaler.get_scale() > 1e-5, "FP16 오류가 반복됩니다.")
                continue
            n += 1
            mem = t.cuda.memory_allocated() / 1024**3
            if n % 10 == 0:
                ram = common.windows_memory()[0]
            writer.writerow([n, epoch+1, running, lr, norm.item(), skips, mem, ram])
            bar.set_postfix_str(f"loss={running:.4f} lr={lr:.2g} grad={norm.item():.2f} "
                                f"skip={skips} VRAM={mem:.1f}GiB RAMfree={ram}GiB", refresh=False)
            bar.update()
            if n % 10 == 0:
                log.flush()
            if n % 100 == 0:
                opt.zero_grad(set_to_none=True)
                recovery(p, opt, scaler, run, cfg, n, skips)
            if n == 8000 or n % PER_EPOCH == 0:
                final = export_model(ds, p, stage, cfg, run, n)
    return final



def verify_export(ds, dest):
    require(dest.is_dir() and (dest / "single_1000.json").is_file(),
            f"이 실험의 pretrained_model 폴더를 지정하세요. {dest}")
    meta = read(dest / "single_1000.json")
    cfg = meta["config"]
    require(cfg["base"] == BASE_SHA and cfg["manifest"] == MANIFEST and cfg["split"] == ds.split_sha
            and read(dest / "split_1000.json")["episodes"] == ds.split
            and digest(dest / "model.safetensors") == meta["weights_sha256"], "모델 또는 분할 불일치")
    return meta


def summary(rows, split):
    result = []
    for kind in ("all", "fixed", "varied"):
        for color in ("all", *COLORS):
            values = [r for r in rows if (kind == "all" or r["bin"] == kind)
                      and (color == "all" or r["color"] == color)]
            count = sum(r["frames"] for r in values)
            arm = math.sqrt(sum(r["arm_sse"] for r in values) / (count * 5))
            grip = math.sqrt(sum(r["gripper_sse"] for r in values) / count)
            result.append(dict(split=split, bin=kind, color=color, episodes=len(values), frames=count,
                               arm_rmse_deg=arm, gripper_rmse_deg=grip))
    return result


def evaluate(ds, dest, split):
    meta = verify_export(ds, dest)
    report = ds.out / (split + "_" + stamp())
    report.mkdir()
    save(report / "eval.json", dict(model=str(dest), meta=meta, split=split, episodes=ds.split[split],
         starts=list(range(0, LENGTH, HORIZON)), metric="Non-overlapping action RMSE in degrees, offline only"))
    print(split.upper(), dest, flush=True)
    p = v.Policy(dest)
    for key in ds.stats:
        np.testing.assert_allclose(p.stats[key], ds.stats[key], atol=1e-7)
    rows = []
    with tqdm(total=len(ds.split[split])*4, unit="chunk", desc=split.upper()) as bar:
        for e in ds.split[split]:
            kind, color = group(e)
            frames, arm, grip = 0, 0., 0.
            for k in range(0, LENGTH, HORIZON):
                b, raw, pad = common.get_batch(p, ds, [(e, k)])
                pred = p.predict(b, 8000000 + e*1000 + k)
                n, a, g = common.error_sums(pred[0], raw[0].numpy(), pad[0].numpy())
                frames += n
                arm += a
                grip += g
                bar.update()
            require(frames == LENGTH, "평가 프레임 중복 또는 누락")
            rows.append(dict(episode=e, bin=kind, color=color, frames=frames, arm_sse=arm, gripper_sse=grip,
                             arm_rmse_deg=math.sqrt(arm/(5*frames)), gripper_rmse_deg=math.sqrt(grip/frames)))
    totals = summary(rows, split)
    require(totals[0]["frames"] == 25800 and totals[0]["episodes"] == 150, "평가 수 불일치")
    csv_file(report / "episodes.csv", rows)
    csv_file(report / "summary.csv", totals)
    for row in totals:
        print(f"{row['bin']:7} {row['color']:7} {row['episodes']:3}개 "
              f"팔 {row['arm_rmse_deg']:.3f}° 집게 {row['gripper_rmse_deg']:.3f}°")
    print("시범 대비 행동 RMSE입니다. 실제 무충돌 안착률은 별도 MuJoCo 평가가 필요합니다.")
    print("결과", report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    for name in ("prepare", "check", "val", "test"):
        mode.add_argument("--" + name, action="store_true")
    mode.add_argument("--resume", metavar="latest|FILE")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--micro", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    if args.model and not (args.val or args.test):
        parser.error("--model은 --val 또는 --test에서만 사용합니다. 학습은 순정 Base로 시작합니다.")
    if args.test and not args.model:
        parser.error("최종 테스트는 --test --model 경로 로 직접 지정하세요.")
    if args.epochs < 1 or args.lr <= 0 or not math.isfinite(args.lr) or args.seed < 0:
        parser.error("epochs, lr, seed 값을 확인하세요.")
    print("SmolVLA Base / SO-101 Multicolor 1000", sys.executable, flush=True)
    ds = Data(args.out.resolve())
    if args.prepare or args.check:
        ds.verify()
        if args.check:
            check_cpu(ds)
        return
    import torch
    require(torch.cuda.is_available(), f"CUDA 사용 불가 {sys.executable}")
    if args.val or args.test:
        part = "test" if args.test else "val"
        if not args.model:
            require((ds.out / "last_export.json").exists(), "저장 모델이 없습니다. --model을 지정하세요.")
            args.model = Path(read(ds.out / "last_export.json")["model"])
        dest = args.model.resolve()
        require((dest / "single_1000.json").is_file(), f"모델 폴더 오류 {dest}")
        ds.cache([part])
        evaluate(ds, dest, part)
        return
    print("학습 영상 캐시를 처음 한 번 생성합니다. 이후 같은 캐시를 사용합니다.", flush=True)
    ds.cache(["train", "val"])
    model = train(ds, args)
    gc.collect()
    torch.cuda.empty_cache()
    print("학습 완료. 모델을 다시 로드해서 고정 검증 150개를 평가합니다.", flush=True)
    evaluate(ds, model, "val")
    print("최종 테스트 미실행. 후보 모델", model)


if __name__ == "__main__":
    main()

