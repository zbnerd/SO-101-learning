"""SO-101 Multicolor local run for VS Code (LeRobot 0.7.1).

First launch creates a lossless disk cache one AV1 file at a time.
Run Python File: 2,000 -> 8,000 + fixed 1,000-window validation. No test.
--val [--model PATH]         Repeat the fixed validation of a candidate.
--test [--model PATH]        Final test only. Omit PATH to use the last validated candidate.
--resume latest              Continue the latest interrupted run. No automatic restart.
--resume PATH                A recovery_00XXXX.pt or legacy step_004000/step_006000.
Each 100 updates saves trainable weights and training state. Keep the two most
recent recovery files per run. Full exports at 4k, 6k, 8k are retained separately.
--check                      Download and check the dataset and CPU processors only.
--micro 2                    Two microbatches per optimizer update instead of one batch of four.

The two evaluation budgets count observations. Each observation predicts one
50-action chunk. Padding is masked. This is offline evaluation, not robot control.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING","1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","120")
os.environ.setdefault("HF_HUB_DISABLE_XET","1")


# Separate worker, started before the GPU model. It never imports torch/LeRobot.
import subprocess
import zlib
import struct

HEIGHT, WIDTH, FPS = 240, 320, 20
RGB_BYTES = HEIGHT * WIDTH * 3
HEAD = struct.Struct("<8sII")
MAGIC = b"MCRGB001"


def pyav_frames(source):
    import av
    with av.open(str(source), mode="r") as container:
        track = container.streams.video[0]
        decoder = track.codec_context
        decoder.thread_count = 1
        if int(decoder.width) != WIDTH or int(decoder.height) != HEIGHT:
            raise ValueError("원본 카메라 크기가 다릅니다.")
        start = track.start_time
        for i, frame in enumerate(container.decode(track)):
            if frame.pts is not None:
                if start is None:
                    start = frame.pts
                pos = float((frame.pts - start) * track.time_base) * FPS
                if abs(pos - i) >= .5:
                    raise ValueError(f"영상 시각 오류 {source.name} frame {i}, PTS={pos}")
            yield frame.to_ndarray(format="rgb24").tobytes()


def ffmpeg_frames(source):
    # Optional fallback on machines with ffmpeg and no working PyAV installation.
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("PyAV를 사용할 수 없고 FFmpeg가 없습니다.")
    cmd = [exe,"-nostdin","-hide_banner","-loglevel","error","-threads","1",
           "-i",str(source),"-map","0:v:0","-an","-filter_threads","1",
           "-vsync","0","-pix_fmt","rgb24","-threads","1","-f","rawvideo","pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as child:
        try:
            while True:
                data = child.stdout.read(RGB_BYTES)
                if not data:
                    break
                yield data
            if child.wait():
                raise RuntimeError(f"FFmpeg 변환 실패 {source.name}")
        finally:
            if child.poll() is None:
                child.terminate()


def write_camera(path, frames, expected):
    # One compressed frame per record and a small offset index. No full-video RGB arrays.
    with path.open("xb") as f:
        f.write(HEAD.pack(MAGIC, expected, RGB_BYTES))
        f.write(bytes(8*(expected+1)))
        offsets = []
        for frame in frames:
            if len(frame) != RGB_BYTES or len(offsets) >= expected:
                raise ValueError("RGB 프레임 크기 또는 개수 오류")
            offsets.append(f.tell())
            f.write(zlib.compress(frame, level=1))
        if len(offsets) != expected:
            raise ValueError(f"디코딩 개수 오류 {len(offsets)}/{expected}")
        offsets.append(f.tell())
        f.seek(HEAD.size)
        f.write(struct.pack(f"<{expected+1}Q",*offsets))
        f.flush()
        os.fsync(f.fileno())


def camera_index(path, expected):
    with path.open("rb") as f:
        if f.read(HEAD.size) != HEAD.pack(MAGIC, expected, RGB_BYTES):
            raise ValueError("캐시 헤더 오류")
        offsets = struct.unpack(f"<{expected+1}Q", f.read((expected+1)*8))
        if offsets[0] != f.tell() or offsets[-1] != path.stat().st_size:
            raise ValueError("캐시 파일 크기 오류")
        if any(not (0 < b-a <= RGB_BYTES+1024) for a,b in zip(offsets,offsets[1:])):
            raise ValueError("캐시 프레임 위치 오류")
    return offsets


def decode_worker(source, path, count):
    try:
        import av
        decoder = pyav_frames
    except ImportError:
        decoder = ffmpeg_frames
    write_camera(path, decoder(source), count)
    camera_index(path, count)


if __name__ == "__main__" and sys.argv[1:2] == ["--_camera_worker"]:
    decode_worker(Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]))
    raise SystemExit(0)


import numpy as np
from tqdm.auto import tqdm

PROJECT = Path.home() / "SO-101-learning"
sys.path.insert(0,str(PROJECT / "research" / "smolvla"))
import view_smolvla_15 as v

ROOT = PROJECT / "outputs" / "smolvla_multicolor_8k"
BASE = PROJECT / "research" / "smolvla" / "pretrained_model"
REPO = "caspar/so101_multicolor_sim"
REV = "1d47ca0df5c9b958acd005817fdb5bf6a1e42bd7"
WEIGHT = "bc08d62435d120103dec349a541debb9b4c9a6ccae82fe567f8dc22a018b9cce"
SPLITS = {
    "val": {"red":[3,21], "green":[19,25], "yellow":[17,104]},
    "test":{"red":[51,120,141], "green":[43,46,142], "yellow":[113,131,143]}}
HELD = [e for split in SPLITS.values() for group in split.values() for e in group]
TRAIN = sorted(set(range(150)) - set(HELD))
KEYS = ["observation.images.top", "observation.images.wrist"]
STATE = "observation.state"
RENAME = dict(zip(KEYS, ["observation.images.camera1", "observation.images.camera2"]))
JOINTS = ["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper"]
PHRASE = "Pick up the {} cube and put it in the blue box."


def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def save(p,obj):
    new = p.with_suffix(".tmp")
    new.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf8")
    new.replace(p)

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def check_model(model, initial=False):
    for fn in ("model.safetensors", "train_config.json", "config.json", "tokenizer/tokenizer.json",
               "policy_preprocessor.json", "policy_postprocessor.json"):
        require((model/fn).is_file(), f"모델 파일 누락 {model/fn}")
    t = read(model/"train_config.json")
    d, c = t["dataset"], read(model/"config.json")
    require(d["repo_id"] == REPO and sorted(d.get("episodes") or []) == TRAIN,
            "원본 Multicolor 학습 135개와 일치해야 합니다. 다른 데이터나 분할은 중지합니다.")
    require(d.get("revision") in (None, REV), "데이터 버전 불일치")
    require(c["type"] == "smolvla" and c["chunk_size"] == 50 and c["n_obs_steps"] == 1
            and c["output_features"]["action"]["shape"] == [6], "SmolVLA 50 x 6 모델이 필요합니다.")
    require(all(t.get("rename_map",{}).get(k) == v for k,v in RENAME.items()), "카메라 매핑 확인 필요")
    for name in ("policy_preprocessor", "policy_postprocessor"):
        for s in read(model/(name+".json"))["steps"]:
            if "state_file" in s:
                require((model/s["state_file"]).is_file(), "전처리 통계 파일 누락")
    if initial:
        require(t["steps"] == 2000, "기존 2,000스텝 학습본이 필요합니다.")
        require(digest(model/"model.safetensors") == WEIGHT,
                "현재 로컬 Multicolor 2,000 모델과 가중치가 다릅니다. 캐글의 002000 폴더를 확인하세요.")
    return t

def anchors(split):
    # Each step is ONE observation, with up to 50 real target actions.
    # Select unique anchors uniformly across each episode, including first/last.
    groups = SPLITS[split]
    plan = {}
    for color, total in zip(("red","green","yellow"), (334,333,333), strict=True):
        ids = groups[color]
        for i,e in enumerate(ids):
            n = total//len(ids) + int(i < total%len(ids))
            for k in np.rint(np.linspace(0,171,n)).astype(int).tolist():
                # Independent noise per anchor. Reproducible across every model.
                plan[e,k] = (color, 8000000+e*1000+k)
    require(len(plan) == 1000 and len(set(HELD)) == len(HELD) == 15
            and not set(TRAIN).intersection(HELD), "분할 또는 평가 프레임 오류")
    return plan


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def prompt(e):
    return PHRASE.format(("red","green","yellow")[e % 3])


def cache_camera(source, kind, count):
    folder=ROOT/"frames_v1"/REV
    folder.mkdir(parents=True,exist_ok=True)
    filename=f"{kind}_{source.stem}_{digest(source)}.zrgb"
    dest=folder/filename
    if dest.is_file():
        try:
            return dest, camera_index(dest,count)
        except (ValueError,OSError,struct.error):
            print("부분 캐시 재생성", dest.name)
    require(shutil.disk_usage(folder).free > (count*RGB_BYTES+1024**3),
            "영상 캐시용 디스크 공간이 부족합니다.")
    temp=folder/(filename+f".{os.getpid()}.{stamp()}.part")
    try:
        print("카메라 캐시 생성",kind,source.name,flush=True)
        subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),"--_camera_worker",
                        str(source),str(temp),str(count)],check=True)
        offsets=camera_index(temp,count)
        temp.replace(dest)
        return dest, offsets
    finally:
        if temp.is_file():
            temp.unlink()


def frame_from_disk(index, frame):
    name,offsets=index
    start,end=offsets[frame],offsets[frame+1]
    with name.open("rb") as source:
        source.seek(start)
        packed=source.read(end-start)
    try:
        data=zlib.decompress(packed)
    except zlib.error as err:
        raise RuntimeError(f"프레임 캐시 손상. 해당 캐시 파일만 이동한 뒤 재실행하세요. {name}") from err
    require(len(data)==RGB_BYTES, f"잘못된 프레임 길이 {name} {frame}")
    return np.frombuffer(data,dtype=np.uint8).reshape(HEIGHT,WIDTH,3).copy()


class CachedMulticolor:
    """Read pinned LeRobot v3 tables, preserving the original episode boundary masks."""
    def __init__(self, local, info, rows, episodes):
        self.video_map={}
        self.index={}
        def six(name):
            x=np.asarray(rows[name].to_pylist(), dtype=np.float32)
            require(x.shape==(25800,6) and np.isfinite(x).all(), f"관절 데이터 오류 {name}")
            return x
        self.states=six(STATE)
        self.actions=six("action")
        source_meta={}
        require(len(episodes)==150,"에피소드 수 오류")
        for ep in episodes:
            e=int(ep["episode_index"])
            require(0<=e<150 and int(ep["dataset_from_index"])==172*e and
                    int(ep["length"])==172 and ep["tasks"]==[prompt(e)],f"에피소드 불일치 {e}")
            for key in KEYS:
                prefix=f"videos/{key}/"
                raw=float(ep[prefix+"from_timestamp"])*FPS
                first=round(raw)
                require(first>=0 and abs(first-raw)<.001, "영상 시작점 불일치")
                path=local/info["video_path"].format(video_key=key,
                        chunk_index=int(ep[prefix+"chunk_index"]),file_index=int(ep[prefix+"file_index"]))
                self.video_map[e,key]=(path,first)
                source_meta.setdefault(path,[]).append(first)
        require(len(self.video_map)==300 and len(source_meta)==10,"카메라 맵 불일치")
        for path in tqdm(sorted(source_meta),desc="AV1 영상 준비",unit="video"):
            starts=sorted(source_meta[path])
            require(starts==list(range(0,len(starts)*172,172)),f"영상 시간축 오류 {path.name}")
            self.index[path]=cache_camera(path,path.parent.parent.name.rsplit(".",1)[-1],len(starts)*172)

    def __len__(self):
        return len(self.states)

    def __getitem__(self,i):
        import torch
        e,k=divmod(int(i),172)
        require(0<=e<150, "프레임 범위 오류")
        idx=k+np.arange(50)
        action=self.actions[e*172+np.minimum(idx,171)]
        item={"episode_index":e,"frame_index":k,"task":prompt(e),
              STATE:torch.from_numpy(self.states[i]),"action":torch.from_numpy(action),
              "action_is_pad":torch.from_numpy(idx>=172)}
        for key in KEYS:
            source,first=self.video_map[e,key]
            item[key]=torch.from_numpy(frame_from_disk(self.index[source],first+k)).permute(2,0,1)
        return item


def load_data():
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq
    print("원본 데이터 확인",REPO, "최초 약 110 MB. 캐시 재사용", flush=True)
    cache = Path(os.environ.get("HF_LEROBOT_HOME",Path(os.environ.get("HF_HOME",Path.home()/".cache"/"huggingface"))/"lerobot"))/"hub"
    local = cache/"datasets--caspar--so101_multicolor_sim"/"snapshots"/REV
    def present():
        return (all((local/f).is_file() for f in [
            "meta/info.json","meta/stats.json","meta/tasks.parquet",
            "meta/episodes/chunk-000/file-000.parquet","data/chunk-000/file-000.parquet"])
            and all((local/"videos"/key/"chunk-000"/f"file-{i:03d}.mp4").is_file()
                    for key in KEYS for i in range(5)))
    if not present():
        try:
            local = Path(snapshot_download(REPO, repo_type="dataset", revision=REV, cache_dir=cache,
                          allow_patterns=["meta/*","data/*","videos/*"],max_workers=3))
        except Exception as exc:
            raise RuntimeError(f"원본 다운로드 중단. 인터넷 연결을 확인한 뒤 다시 실행하세요. 캐시 {local}") from exc
    require(present(), "원본 데이터 파일이 누락됐습니다.")
    info = read(local/"meta/info.json")
    require((info["total_episodes"],info["total_frames"],info["fps"])==(150,25800,20),
            "원본 데이터 크기 오류")
    require(info["features"]["action"]["names"] == JOINTS, "행동 순서 불일치")
    tasks = {r["task_index"]:r["task"] for r in pq.read_table(local/"meta/tasks.parquet").to_pylist()}
    rows = pq.read_table(local/"data/chunk-000/file-000.parquet",
                         columns=["episode_index","frame_index","task_index",STATE,"action"],use_threads=False)
    require(np.array_equal(rows["episode_index"].to_numpy(),np.repeat(np.arange(150),172))
            and np.array_equal(rows["frame_index"].to_numpy(),np.tile(np.arange(172),150)),
            "원본 프레임 순서 불일치")
    for e, indices in enumerate(rows["task_index"].to_numpy().reshape(150,172)):
        require(len(set(indices)) == 1 and tasks[int(indices[0])] == prompt(e),
                f"자연어 라벨 불일치 {e}")
    episodes=pq.read_table(local/"meta/episodes/chunk-000/file-000.parquet",use_threads=False).to_pylist()
    ds = CachedMulticolor(local, info, rows, episodes)
    require(len(ds)==25800, "LeRobot 행 수 불일치")
    print("Train 135, Val 6, Test 9 | 20 Hz | 50 actions |", local,flush=True)
    return ds


def get_batch(p, ds, where):
    t = p.torch
    rows = []
    for e,k in where:
        x = ds[e*172+k]
        require((int(x["episode_index"]), int(x["frame_index"]), x["task"]) == (e,k,prompt(e)),
                f"잘못된 관측 인덱스 {e}, {k}")
        require(tuple(x["action"].shape) == (50,6) and
                np.array_equal(x["action_is_pad"].numpy(),np.arange(50)+k>=172),
                f"행동 구간 오류 {e}, {k}")
        rows.append(x)
    def stack(key):
        return t.stack([r[key] for r in rows])
    raw = stack("action").float()
    b = p.encode(stack(STATE),stack(KEYS[0]),stack(KEYS[1]),[r["task"] for r in rows])
    return b, raw, stack("action_is_pad").bool()


def training_input(p, ds, where):
    b, raw, pad = get_batch(p,ds,where)
    mean = p.torch.as_tensor(p.stats["action.mean"])
    std = p.torch.as_tensor(p.stats["action.std"])
    b["action"] = ((raw - mean) / (std+1e-8)).to(p.device)
    b["action_is_pad"] = pad.to(p.device)
    return b, raw


def cpu_check(ds, base):
    p = v.Policy(base,check=True)
    for k in (0,80,122,123,171):
        b, raw = training_input(p, ds, [(e,k) for e in (0,1,2)])
        np.testing.assert_allclose(p.post(b["action"]).cpu().numpy(), raw.numpy(), atol=1e-5)
    require(set(anchors("val")).isdisjoint(anchors("test")), "분할 중첩")
    print("CPU 검사 통과. 입력, 정규화 왕복, 패딩, 분할 확인. 가중치 변경 없음.")


def sample_order(seed):
    # Two seeded permutations cover 24,000 training samples without entering Val/Test.
    pool = np.array(TRAIN)[:,None]*172 + np.arange(172)
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(pool.ravel()) for _ in range(2)])[:6000*4]
    require(set(order//172)==set(TRAIN), "학습 범위 불일치")
    return order.reshape((6000,4))


def lr_at(n,lr):
    if n <= 100:
        return lr*n/100
    return lr*(.55+.45*math.cos(math.pi*(n-100)/5900))


def run_config(a):
    return dict(dataset=REPO, revision=REV, base_sha256=WEIGHT, initial_step=2000,
                train_episodes=TRAIN, val_episodes=SPLITS["val"], test_episodes=SPLITS["test"],
                seed=a.seed, lr=a.lr, micro=a.micro, effective_batch=4, additional_steps=6000,
                amp=not a.fp32, optimizer="fresh AdamW", schedule="100 warmup, cosine to 0.1x",
                recovery_interval=100, recovery_keep=2, source=str(BASE), lerobot=metadata.version("lerobot"), torch=metadata.version("torch"))


def windows_memory():
    """GiB available physical RAM and remaining system commit. Optional diagnostics."""
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes as wt
        class Perf(ct.Structure):
            _fields_ = [("cb",wt.DWORD)] + [(key,ct.c_size_t) for key in
                ("used","limit","peak","total","free","cache","kernel","paged","nonpaged","page_size")
            ] + [(key,wt.DWORD) for key in ("handles","processes","threads")]
        entry = Perf()
        entry.cb = ct.sizeof(entry)
        try:
            if ct.windll.psapi.GetPerformanceInfo(ct.byref(entry), entry.cb):
                scale = entry.page_size / 1024**3
                return (round(entry.free * scale, 2), round((entry.limit-entry.used) * scale, 2))
        except (OSError, AttributeError):
            pass
    return ("","")


RECOVERY_INTERVAL = 100


def recovery_parameters(net):
    # Frozen tensors come from the byte-verified 2,000-step model.
    return {key: p for key, p in net.named_parameters() if p.requires_grad}


def rolling_save(p, opt, scaler, out, n, a, skipped):
    """Commit one update-boundary checkpoint. Never overwrite a completed file in place."""
    torch = p.torch
    step = 2000 + n
    require(0 < n <= 6000 and n % RECOVERY_INTERVAL == 0, "저장 단계 오류")
    checkpoint = out / f"recovery_{step:06d}.pt"
    temp = out / f"writing_{step:06d}_{stamp()}.part"
    # Only the trainable layers change in this expert-only setup.
    weights = {k: w.detach() for k, w in recovery_parameters(p.net).items()}
    require(weights, "학습할 파라미터가 없습니다.")
    config = dict(run_config(a), completed_extra=n, multicolor_step=step, skipped_amp=skipped)
    payload = dict(format="mc8-v1", info=json.dumps(config), weights=weights,
                   optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                   cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                   done=n, skipped=skipped)
    with temp.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    require(temp.stat().st_size > 0, "빈 체크포인트")
    temp.replace(checkpoint)
    # Only this invocation's newly created fit folder. Never prune prior runs or full models.
    old = out / f"recovery_{step - 2 * RECOVERY_INTERVAL:06d}.pt"
    if old.is_file() and not old.is_symlink():
        try:
            old.unlink()
        except OSError as exc:
            tqdm.write(f"이전 복구본 유지 {exc}")
    tqdm.write(f"복구본 저장 {checkpoint.name}")
    return checkpoint


def normalize_resume(path):
    if path.is_file() and path.name == "resume.pt":
        path = path.parent
    if path.name == "pretrained_model":
        path = path.parent
    return path


def find_latest():
    # Compare runs by file time. Ignore partial writes and empty failed restarts.
    available = []
    for run in ROOT.glob("fit_*"):
        for path in run.glob("recovery_??????.pt"):
            if path.is_file() and path.stem[9:].isdigit():
                available.append((path.stat().st_mtime_ns, path))
        for k in (4000, 6000):
            cp = run / f"step_{k:06d}"
            if (cp/"resume.pt").is_file() and (cp/"pretrained_model"/"model.safetensors").is_file():
                available.append(((cp/"resume.pt").stat().st_mtime_ns, cp))
    require(available, "복구본이 없습니다. 처음부터 시작하려면 --resume latest를 빼고 실행하세요.")
    path = max(available, key=lambda x:x[0])[1]
    complete = path.parent/"step_008000"/"pretrained_model"
    require(not (complete/"model.safetensors").is_file(),
            f"이미 8000까지 저장된 실행입니다. --val --model \"{complete}\" 로 검증하세요.")
    return path.resolve()


def read_recovery(torch, path):
    if path.is_dir():
        check_model(path/"pretrained_model")
        info = read(path/"pretrained_model"/"multicolor_run.json")
        state = torch.load(path/"resume.pt", map_location="cpu", weights_only=True, mmap=True)
        require(info["completed_extra"] in (2000,4000), "기존 복구 단계 오류")
    else:
        require(path.name.startswith("recovery_") and path.suffix == ".pt", "복구 파일명 오류")
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        require(state.get("format") == "mc8-v1", "복구 파일 형식 오류")
        info = json.loads(state["info"])
        require(path.name == f"recovery_{state['done']+2000:06d}.pt", "복구본 단계 불일치")
    n = state["done"]
    require(info["base_sha256"] == WEIGHT and info["revision"] == REV and info["dataset"] == REPO
            and info["train_episodes"] == TRAIN and info["effective_batch"] == 4
            and n == info["completed_extra"] and 0 < n <= 6000 and n % RECOVERY_INTERVAL == 0
            and info["multicolor_step"] == n + 2000, "모델, 데이터 또는 복구 단계 불일치")
    return info, state


def copy_parameters(p, saved):
    live = recovery_parameters(p.net)
    require(live.keys() == saved.keys(), "복구 파라미터 이름 불일치")
    with p.torch.no_grad():
        for key, value in saved.items():
            require(live[key].shape == value.shape and live[key].dtype == value.dtype,
                    f"파라미터 형식 오류 {key}")
            live[key].copy_(value)


def snapshot(p, opt, scaler, out, n, a, skipped):
    t = p.torch
    step = n+2000
    final = out/f"step_{step:06d}"
    folder = out/f"writing_{step:06d}_{stamp()}"
    folder.mkdir()
    dest = folder/"pretrained_model"
    p.net.save_pretrained(dest)
    for pat in ("policy_preprocessor*", "policy_postprocessor*"):
        for src in BASE.glob(pat):
            shutil.copy2(src, dest/src.name)
    shutil.copytree(BASE/"tokenizer", dest/"tokenizer")
    c = read(dest/"config.json")
    c.update(vlm_model_name=read(BASE/"config.json")["vlm_model_name"],
             pretrained_path=str(BASE),push_to_hub=False, optimizer_lr=a.lr,
             scheduler_warmup_steps=100,scheduler_decay_steps=6000,scheduler_decay_lr=a.lr*.1)
    save(dest/"config.json",c)
    tc = read(BASE/"train_config.json")
    tc["dataset"].update(root=None,revision=REV,streaming=False,episodes=TRAIN,video_backend="pyav")
    tc.update(policy=c,steps=n,batch_size=a.micro,output_dir=str(out),seed=a.seed,
              job_name="multicolor_local",resume=False,checkpoint_path=None,save_freq=2000)
    tc["parallelism"]["dp_replicate"] = 1
    tc["accelerator"]["gradient_accumulation"]["steps"] = 4//a.micro
    tc["accelerator"]["mixed_precision"] = "no" if a.fp32 else "fp16"
    tc["optimizer"].update(lr=a.lr,grad_clip_norm=10.)
    tc["scheduler"].update(num_decay_steps=6000,num_warmup_steps=100,peak_lr=a.lr,decay_lr=a.lr*.1)
    save(dest/"train_config.json",tc)
    save(dest/"multicolor_run.json",dict(run_config(a),completed_extra=n, multicolor_step=step,
                                        skipped_amp=skipped))
    check_model(dest)
    if n < 6000:
        t.save(dict(optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                    cpu_rng=t.get_rng_state(),cuda_rng=t.cuda.get_rng_state(),
                    done=n,skipped=skipped), folder/"resume.pt")
    folder.rename(final)
    tqdm.write(f"저장 완료 {final}")
    return final/"pretrained_model"


def train(ds, a):
    import torch as t
    initial = BASE
    resume = None
    n = skipped = 0
    if a.resume:
        resume = find_latest() if str(a.resume).lower() == "latest" else normalize_resume(a.resume.resolve())
        print("복구 대상",resume,flush=True)
        info,state = read_recovery(t,resume)
        if resume.is_dir():
            initial = resume/"pretrained_model"
        a.seed, a.lr, a.micro, a.fp32 = info["seed"],info["lr"],info["micro"],not info["amp"]
        print("누적", info["multicolor_step"], "스텝 복구",flush=True)
    out = ROOT / ("fit_"+stamp())
    out.mkdir(parents=True)
    save(out/"run.json",dict(run_config(a),resume=resume))
    print("저장 경로",out,flush=True)
    print("100스텝마다 복구본 저장, 실행별 최근 2개 유지",flush=True)
    order = sample_order(a.seed)
    t.manual_seed(a.seed)
    p = v.Policy(initial)
    require(p.chunk==50 and p.cfg.train_expert_only and p.cfg.freeze_vision_encoder,
            "저장 모델의 학습 설정이 달라졌습니다.")
    p.net.train()
    params = [w for w in p.net.parameters() if w.requires_grad]
    opt = t.optim.AdamW(params,lr=a.lr,betas=(.9,.95),weight_decay=1e-10,eps=1e-8)
    scaler = t.amp.GradScaler("cuda",enabled=not a.fp32,init_scale=4096.)
    if resume:
        if not resume.is_dir():
            copy_parameters(p,state.pop("weights"))
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        t.set_rng_state(state["cpu_rng"])
        t.cuda.set_rng_state(state["cuda_rng"])
        n,skipped=state["done"],state["skipped"]
        require(n==info["completed_extra"],"저장된 진행 단계 불일치")
        del state
        if n == 6000:
            dest = snapshot(p,opt,scaler,out,n,a,skipped)
            save(ROOT/"last_trained.json",{"model":dest})
            return dest
    with (out/"train.csv").open("w",encoding="utf-8-sig",newline="") as file, tqdm(
            total=8000,initial=2000+n,desc="Multicolor",unit="step",mininterval=.6) as bar:
        log = csv.writer(file)
        log.writerow(["mc_step","extra_step","loss","lr","grad_norm","amp_skips","vram_GiB",
                      "time_local","ram_free_GiB","commit_free_GiB","torch_peak_GiB"])
        free,headroom=windows_memory()
        while n < 6000:
            ids = [divmod(int(i),172) for i in order[n]]
            opt.zero_grad(set_to_none=True)
            lr = lr_at(n+1,a.lr)
            opt.param_groups[0]["lr"] = lr
            total = 0.
            for j in range(0,4,a.micro):
                b,_ = training_input(p,ds,ids[j:j+a.micro])
                with t.autocast("cuda",dtype=t.float16,enabled=not a.fp32):
                    loss,_ = p.net(b)
                    loss = loss * (a.micro/4.)
                require(t.isfinite(loss).item(), "비정상 loss. --fp32로 확인하세요.")
                total += loss.item()
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = t.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=a.fp32)
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < old:
                skipped += 1
                require(scaler.get_scale()>1e-5,"FP16 오류가 반복됩니다.")
                continue
            n += 1
            mem=t.cuda.memory_allocated()/1024**3
            if n % 10 == 0:
                free,headroom=windows_memory()
            log.writerow([n+2000,n,total,lr,norm.item(),skipped,mem,
                          datetime.now().isoformat(timespec="seconds"),free,headroom,
                          round(t.cuda.max_memory_allocated()/1024**3,3)])
            bar.set_postfix_str(f"loss={total:.4f} lr={lr:.2e} grad={norm.item():.2f} "
                                f"skip={skipped} VRAM={mem:.1f}GiB RAMfree={free}GiB",refresh=False)
            bar.update()
            if n%10 == 0:
                file.flush()
            if n % RECOVERY_INTERVAL == 0:
                opt.zero_grad(set_to_none=True)
                rolling_save(p,opt,scaler,out,n,a,skipped)
            if n%2000==0:
                dest = snapshot(p,opt,scaler,out,n,a,skipped)
    save(ROOT/"last_trained.json",{"model":dest})
    return dest

def error_sums(pred,target,pad):
    valid = ~np.asarray(pad,dtype=bool)
    require(valid.shape == (50,) and valid.any(), "빈 정답 구간")
    diff = np.rad2deg(pred[valid].astype(np.float64)-target[valid])
    require(np.isfinite(diff).all(),"예측값에 NaN 또는 Inf가 있습니다.")
    return int(valid.sum()), float((diff[:,:5]**2).sum()),float((diff[:,5]**2).sum())


def summarize(rows,split):
    summary = []
    for key in ["all","red","green","yellow"]:
        group = [r for r in rows if key=="all" or r["color"]==key]
        count = sum(r["valid_actions"] for r in group)
        arm = math.sqrt(sum(r["arm_sse_deg2"] for r in group)/(count*5))
        jaw = math.sqrt(sum(r["gripper_sse_deg2"] for r in group)/count)
        summary.append(dict(split=split,color=key,observations=len(group),
                            episodes=len(set(r["episode"] for r in group)),
                            valid_action_steps=count,arm_rmse_deg=arm,gripper_rmse_deg=jaw))
    return summary


def evaluate(ds, model, split):
    import torch as t
    plan = anchors(split)
    out = ROOT / (split+"_"+stamp())
    out.mkdir(parents=True)
    model = model.resolve()
    check_model(model)
    fingerprint = digest(model/"model.safetensors")
    print("평가 모델", model, flush=True)
    print("저장 경로",out,flush=True)
    if split=="test":
        # The test runs only on explicit request, never in the training/validation loop.
        if (ROOT/"test_history.csv").exists():
            print("주의. 이미 최종 테스트 기록이 있습니다. 결과를 튜닝에 사용하지 마세요.")
    save(out/"eval.json", dict(repo=REPO,revision=REV,model=model,weights_sha256=fingerprint,
        split=split,episodes=SPLITS[split], observations=len(plan), horizon=50, fps=20,
        measure="RMSE in degrees over nonpadded targets. Overlapping windows, not task success.",
        split_history="All 15 held-out episodes were used for the earlier exploratory demo probe."))
    p = v.Policy(model)
    p.net.eval()
    rows = []
    with t.inference_mode(), tqdm(total=len(plan),desc=split.upper(),unit="step") as progress:
        for (e,k),(color,seed) in plan.items():
            require(e not in TRAIN and e in SPLITS[split][color] and prompt(e)==PHRASE.format(color),
                    "평가 분할 누수")
            b, raw, pad = get_batch(p,ds,[(e,k)])
            pred = p.predict(b,seed)[0]
            n,s1,s2 = error_sums(pred,raw[0].numpy(),pad[0].numpy())
            rows.append(dict(episode=e,frame=k,color=color,task=prompt(e),noise_seed=seed,
                valid_actions=n,arm_sse_deg2=s1,gripper_sse_deg2=s2,
                arm_rmse_deg=math.sqrt(s1/(n*5)),gripper_rmse_deg=math.sqrt(s2/n)))
            progress.update()
            if len(rows)%100==0:
                v.save_csv(out/"windows.csv",rows)
                progress.set_postfix(arm_deg=round(summarize_all(rows),3))
    summary=summarize(rows,split)
    require(len(rows)==1000 and len({(r["episode"],r["frame"]) for r in rows})==1000,
            "평가 샘플 개수 오류")
    v.save_csv(out/"summary.csv",summary)
    for r in summary:
        print(f'{r["color"]:6} {r["observations"]:4d}  팔 RMSE {r["arm_rmse_deg"]:.3f}°  '
              f'집게 RMSE {r["gripper_rmse_deg"]:.3f}°')
    history = ROOT/(split+"_history.csv")
    header = not history.exists()
    with history.open("a",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        if header:
            w.writerow(["run","model","sha256","observations","arm_rmse_deg","gripper_rmse_deg"])
        w.writerow([out.name,model,fingerprint,len(rows),summary[0]["arm_rmse_deg"],summary[0]["gripper_rmse_deg"]])
    if split=="val":
        save(ROOT/"last_validated.json",dict(model=model,weights_sha256=fingerprint,report=out))
    print("오프라인 행동 오차입니다. 실제 안착과 충돌은 MuJoCo에서 별도로 측정합니다.")
    return summary


def summarize_all(rows):
    return math.sqrt(sum(r["arm_sse_deg2"] for r in rows)/(5*sum(r["valid_actions"] for r in rows)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--val",action="store_true",help="학습 없이 고정 검증만 다시 실행")
    mode.add_argument("--test",action="store_true",help="최종 모델을 확정한 뒤 테스트만 실행")
    mode.add_argument("--check",action="store_true",help="다운로드, 데이터와 전처리만 검사")
    mode.add_argument("--resume",type=Path,help="latest, recovery_*.pt 또는 기존 4000/6000 폴더")
    cli.add_argument("--model",type=Path,help="검증 또는 최종 테스트용 pretrained_model 폴더")
    cli.add_argument("--lr",type=float,default=1e-5)
    cli.add_argument("--seed",type=int,default=8103)
    cli.add_argument("--micro",type=int,choices=(1,2,4),default=2)
    cli.add_argument("--fp32",action="store_true",help="AMP 대신 FP32로 새로 시작")
    a = cli.parse_args()
    require(not a.model or a.val or a.test, "--model은 --val 또는 --test와 함께 사용하세요.")
    require(0<a.lr<1 and a.seed>=0, "학습률과 시드를 확인하세요.")
    ROOT.mkdir(parents=True,exist_ok=True)
    print("Python",sys.executable,flush=True)
    print("SO-101 | Multicolor | 로컬 추가 학습과 고정 검증",flush=True)
    target = None
    if a.val or a.test:
        target = a.model
        if not target:
            name = "last_validated.json" if a.test else "last_trained.json"
            require((ROOT/name).is_file(), "먼저 학습과 검증을 완료하거나 --model로 평가할 모델 경로를 지정하세요.")
            ref = read(ROOT/name)
            target = Path(ref["model"])
            if a.test:
                require(digest(target/"model.safetensors")==ref["weights_sha256"],
                        "마지막 검증 후 모델이 바뀌었습니다. 다시 검증하세요.")
        check_model(target)
    else:
        print("시작 모델 검사",BASE,flush=True)
        check_model(BASE,initial=True)
    ds = load_data()
    if not a.check:
        import torch
        require(torch.cuda.is_available(),"CUDA가 없습니다. 기존 .venv 인터프리터를 확인하세요.")
    if a.check:
        cpu_check(ds,BASE)
        return
    if target is None:
        need_gib = 12 if not a.resume else 10
        require(shutil.disk_usage(ROOT).free > need_gib * 1024**3,
                f"저장 공간 {need_gib} GiB 이상을 확보하세요.")
        print("학습 전 CPU 입력 확인",flush=True)
        cpu_check(ds,BASE)
        import gc
        gc.collect()
        target = train(ds,a)
        gc.collect()
        torch.cuda.empty_cache()
        print("누적 8,000 스텝 완료. 저장 모델을 다시 읽어 고정 검증을 시작합니다.",flush=True)
    evaluate(ds,target,"test" if a.test else "val")
    if not a.test:
        print("검증 완료. 최종 테스트는 실행하지 않았습니다.")
        print("최종 후보",target)


if __name__=="__main__":
    main()
