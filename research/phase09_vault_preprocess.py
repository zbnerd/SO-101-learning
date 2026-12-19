"""Second stage. Offline CPU-only RGB preparation from the immutable AV1 dataset."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from time import monotonic
from tempfile import TemporaryDirectory

import numpy as np
from phase09_real_media import MEDIA, REVISION, _check
from phase09_real_stream import Camera, Streams, SIZE, read_rows, tensors
from phase09_resume_feed import decode
from phase09_resume_state import sha
from phase09_vault import write
from phase09_vault_bench import compare
from phase09_vault_progress import Progress
from phase09_vault_codec import FORMAT, Reader, pack, load_timeline, save_timeline, raw_hash

ROOT = Path(os.environ.get("SO101_AV1_ROOT", "/kaggle/input/datasets/geekdele/so101-bench-real-av1-4367"))
OUT = Path("/kaggle/working/rgb4367")


class MountedCamera(Camera):
    def __init__(self, view, directory, roots, progress):
        super().__init__(view, directory, roots)
        self.progress = progress

    def open(self, rel, length):
        root, = self.roots
        self.progress.camera(self.view, Path(rel).name, "원본 SHA-256 확인")
        path = _check(root/rel, rel)
        raw = self.directory/f"{self.view}.rgb"
        self.pixels = None
        def status(action, done, total, attempt):
            self.progress.camera(self.view, path.name, action, done, total, attempt)
        self.pts = decode(path, raw, length, status)
        status("디코딩 완료", len(self.pts), len(self.pts), 1)
        self.pixels = np.memmap(raw, mode="r", dtype=np.uint8, shape=(len(self.pts), *SIZE))
        self.active = rel


def copy_verified(source, path, entry):
    """Copy read-only Kaggle inputs. Never accept a prefix of a saved file."""
    size, digest = entry
    if not source.is_file() or source.stat().st_size != size:
        return False
    temporary = path.with_suffix(".partial")
    try:
        shutil.copyfile(source, temporary)
        if temporary.stat().st_size != size or sha(temporary) != digest:
            return False
        temporary.replace(path)
        return True
    finally:
        temporary.unlink(missing_ok=True)


def build(start, stop, title="02 · CPU 전처리", *, repair=None):
    if not 0 <= start < stop <= 289:
        raise ValueError("Invalid split")
    with Progress(f"{title} · 블록 {start}~{stop-1}", stop-start) as progress:
        _build(start, stop, progress, repair)


def _build(start, stop, progress, repair=None):
    # Nothing is fetched on a miss. This notebook has Internet disabled.
    for count, (rel, (n, _)) in enumerate(MEDIA.items(), 1):
        if not (ROOT/rel).is_file() or (ROOT/rel).stat().st_size != n:
            raise ValueError(f"Missing or incomplete raw file {rel}")
        progress.update(stage="원본 파일 크기 확인", sub=("영상", count, len(MEDIA)))
    OUT.mkdir(parents=True, exist_ok=True)
    progress.update(stage="관절·명령·카메라 시각 정합 및 메타데이터 검사", sub=None)
    rows = read_rows()
    manifest = OUT/f"rgb-part-{start:03d}.json"
    record = dict(format=FORMAT, revision=REVISION, start=start, stop=stop,
                  complete=False, files={}, blocks=[])
    mounted = []
    if repair:
        if (repair["format"],repair["revision"],repair["start"],repair["stop"]) != (
                FORMAT, REVISION, start, stop):
            raise ValueError("Repair reference differs from requested interval")
        mounted = [p.parent for p in Path("/kaggle/input").rglob(manifest.name)
                   if sha(p) == repair["manifest_sha256"]]
        record["repair"] = dict(source_sha256=repair["manifest_sha256"], reused=[], rebuilt=[])
        print("일치하는 저장본", len(mounted), "개 · 검증한 파일만 복사합니다." if mounted
              else "개 · 마운트된 원본 영상에서 이 구간을 재생성합니다.", flush=True)

    def add(p):
        record["files"][p.name] = [p.stat().st_size, sha(p)]

    first = rows["starts"][rows["spans"][start][0]]
    last = rows["starts"][rows["spans"][stop-1][1]]
    def counters(done, frames, stage):
        progress.update(done=done, frames=int(frames), total=int(last-first),
                        size=sum(v[0] for v in record["files"].values()),
                        free=shutil.disk_usage(OUT).free, stage=stage, sub=None)

    counters(0, 0, "시연 경계와 작업 ID 저장 준비")
    if start == 0:
        path = OUT/"timeline.npz"
        save_timeline(path, rows)
        copied = load_timeline(path)
        for key in ("q", "a", "tid", "ep", "starts", "stamp", "sizes", "views"):
            if not np.array_equal(rows[key], copied[key]):
                raise ValueError(f"Timeline mismatch {key}")
        for count, (i, j) in enumerate(rows["spans"], 1):
            if not all(np.array_equal(x,y) for x,y in zip(tensors(rows,i,j), tensors(copied,i,j), strict=True)):
                raise ValueError("Rebuilt supervision differs from original")
            progress.update(stage="기존 학습 입력과 일치 여부 확인", sub=("시계열", count, len(rows["spans"])))
        add(path)
        if repair and record["files"][path.name] != repair["files"][path.name]:
            raise ValueError("Timeline differs from the original saved manifest")
        del copied
    with TemporaryDirectory(dir="/kaggle/temp") as name:
        tmp = Path(name)
        streams = Streams.__new__(Streams)
        streams.directory, streams.rows = tmp, rows
        streams.cameras = [MountedCamera(v, tmp, [ROOT], progress) for v in range(2)]
        for k in range(start,stop):
            if (shutil.disk_usage(OUT).free < 1_200_000_000 or
                    sum(p.stat().st_size for p in OUT.iterdir() if p.is_file()) >= 18_000_000_000):
                print("Stopping at a verified block. Continue from", k, flush=True)
                record["stop"] = k
                break
            tick = monotonic()
            i,j = rows["spans"][k]
            label = f"블록 ID {k:03d} · 에피소드 {i}~{j-1} · "
            path = OUT/f"rgb-{k:03d}.bin"
            if repair:
                original = repair["blocks"][k-start]
                if (original["index"] != k or original["episodes"] != [i,j]
                        or original["frames"] != rows["starts"][j]-rows["starts"][i]
                        or (k < 97 and original["issues"])):
                    raise ValueError(f"Original block boundary or mask changed at {k}")
                progress.update(stage=label+"기존 파일 복사 및 SHA-256 검증", sub=None)
                entry = repair["files"][path.name]
                if any(copy_verified(root/path.name, path, entry) for root in mounted):
                    record["files"][path.name] = entry
                    record["repair"]["reused"].append(k)
                    record["blocks"].append(dict(original, total_s=monotonic()-tick))
                    write(manifest, record)
                    counters(k+1-start, rows["starts"][j]-first, label+"기존 출력 재사용")
                    continue
            progress.update(stage=label+"카메라 디코딩과 시각 정합", sub=None)
            issues = streams.block(k)
            if k < 97 and issues:
                raise ValueError("Previously exposed view no longer aligns")
            data = np.load(tmp/f"batch{k%2}.npy", mmap_mode="r")
            before = raw_hash(data)
            if repair:
                if before != original["rgb_sha256"] or issues != original["issues"]:
                    raise ValueError(f"Rebuilt RGB or alignment differs at {k}")
                record["repair"]["rebuilt"].append(k)
            elif not k:
                progress.update(stage=label+"저장 형식별 속도와 용량 비교")
                record["benchmark"] = compare(data,tmp)
            elapsed = monotonic()-tick
            progress.update(stage=label+"RGB 무손실 압축")
            pack(path, data)
            progress.update(stage=label+"복원 픽셀과 SHA-256 검증")
            verify = hashlib.sha256()
            for tile in Reader(path).tiles():
                verify.update(memoryview(tile).cast("B"))
            if verify.hexdigest() != before:
                raise ValueError("Cache verification failed")
            add(path)
            record["blocks"].append(dict(index=k, episodes=[i,j], frames=len(data),
                rgb_sha256=before, issues=issues, prepare_s=elapsed, total_s=monotonic()-tick))
            write(manifest, record)
            counters(k+1-start, rows["starts"][j]-first, label+"검증 및 기록 완료")
            if repair:
                print(f"블록 {k:03d} 복원 검증 완료 · {k+1-start}/{stop-start}", flush=True)
            del data
    record["complete"] = bool(record["blocks"]) and len(record["blocks"]) == record["stop"]-start
    write(manifest, record)
    progress.update(stage=("이 구간 검증 완료 · Save Output으로 저장하세요" if record["stop"] == stop
                           else f"공간 부족 · 부분 저장 후 다음 START_BLOCK = {record['stop']}"))
    print("VERIFIED interval", start, record["stop"], "requested stop", stop, flush=True)
