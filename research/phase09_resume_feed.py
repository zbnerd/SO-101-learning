"""9r-g. Isolated CPU producer, two decoded views and two shared block slots."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
from time import monotonic, sleep
import traceback

import numpy as np
import requests

from phase09_real_media import MEDIA, REVISION, SPEC, _check
from phase09_real_stream import Camera, ROOT, SIZE, Streams, VIEWS


def publish(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    tmp.replace(path)


def download(rel, dest, status):
    """Resume a short read from its byte offset. Never treat an HTTP error as a missing view."""
    size = MEDIA[rel][0]
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    url = f"https://huggingface.co/datasets/{SPEC['repo']}/resolve/{REVISION}/{rel}"
    for attempt in range(1, 4):
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            break
        if shutil.disk_usage(dest.parent).free < size-offset+(512 << 20):
            raise OSError(f"Insufficient cache space for {rel}")
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        started = monotonic()
        status("다운로드", offset, size, attempt)
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(12, 35)) as response:
                code = response.status_code
                if code in (500, 502, 503, 504):
                    raise requests.ConnectionError(str(code))
                if code == 206:
                    if response.headers.get("Content-Range") != f"bytes {offset}-{size-1}/{size}":
                        raise ValueError(f"Invalid resume offset for {rel}")
                elif code == 200:
                    offset = 0
                else:
                    raise RuntimeError(f"HF {code} on {rel}, transfer stopped")
                last = started
                with part.open("ab" if offset else "wb") as out:
                    for block in response.iter_content(512 << 10):
                        out.write(block)
                        if out.tell() > size:
                            raise ValueError(f"Invalid length for {rel}")
                        now = monotonic()
                        if now-last >= 2:
                            status("다운로드", out.tell(), size, attempt)
                            last = now
                        if now-started > 180:
                            raise requests.Timeout()
            if part.stat().st_size == size:
                break
            raise requests.ConnectionError("Short read")
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError) as e:
            status(f"다운로드 재시도 대기 {type(e).__name__}", part.stat().st_size if part.exists() else 0,
                   size, attempt)
            if attempt == 3:
                raise RuntimeError(f"Download stalled or incomplete {rel}") from None
            sleep(2**attempt)
    _check(part, rel)
    part.replace(dest)
    return dest


def decode(path, raw, length, status):
    """Same RGB and 90 kHz PTS conversion as v2. Retry only a stalled decoder."""
    log = raw.with_suffix(".log")
    cmd = ["ffmpeg", "-y", "-nostdin", "-nostats", "-xerror", "-copyts", "-threads", "2",
           "-i", str(path), "-map", "0:v:0", "-filter_threads", "1", "-vf",
           "scale=128:96:flags=area,settb=1/90000,showinfo=checksum=0",
           "-vsync", "0", "-pix_fmt", "rgb24", "-f", "rawvideo", str(raw)]
    stride = int(np.prod(SIZE))
    for attempt in (1, 2):
        raw.unlink(missing_ok=True)
        last, tick = -1, monotonic()
        status("AV1 디코딩", 0, length, attempt)
        with log.open("w") as fp, subprocess.Popen(cmd, stderr=fp) as child:
            while child.poll() is None:
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    done = raw.stat().st_size//stride if raw.exists() else 0
                    if done != last:
                        last, tick = done, monotonic()
                        status("AV1 디코딩", done, length, attempt)
                    elif monotonic()-tick > 60:
                        child.kill()
                        child.wait()
                        status("AV1 정체", done, length, attempt)
                        break
            else:
                if child.returncode:
                    raise RuntimeError(f"FFmpeg {path} {log.read_text()[-800:]}")
                break
    else:
        raise TimeoutError(f"AV1 stalled twice on {path}")
    pattern = re.compile(r"n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:")
    pts = []
    with log.open() as fp:
        for line in fp:
            m = pattern.search(line)
            if m:
                if int(m[1]) != len(pts):
                    raise ValueError(f"Frame gap {path}")
                pts.append(int(m[2]))
    if not pts or not np.all(np.diff(pts) > 0) or raw.stat().st_size != len(pts)*stride:
        raise ValueError(f"AV1 decode / timestamps {path}")
    log.unlink()
    return np.array(pts, dtype=float)/90000


class Ahead(Camera):
    """One decoded file ahead per view and another compressed file in flight."""
    def __init__(self, camera, rows, start, fetchers, decoders):
        super().__init__(camera.view, camera.directory, camera.roots)
        self.fetchers, self.decoders = fetchers, decoders
        self.cache = self.directory.parent/"cache"
        self.lengths = rows["lengths"]
        self.order = []
        for pair in rows["sources"][start:]:
            item = pair[self.view]
            if item and (not self.order or self.order[-1] != item[0]):
                self.order.append(item[0])
        self.pos = 0
        self.files = {}
        self.ahead()

    def report(self, stage, rel):
        path = self.directory/f"{self.view}-{stage}-{threading.get_ident()}.json"

        def update(action, done, total, attempt=1):
            publish(path, dict(view=VIEWS[self.view], action=action, rel=rel, done=done,
                               total=int(total), attempt=attempt, at=monotonic(), stage=stage))
        return update

    def fetch(self, rel):
        status = self.report("fetch", rel)
        for root in (ROOT, *self.roots, self.cache):
            path = root/rel
            if path.exists():
                status("캐시 해시 확인", 0, MEDIA[rel][0])
                _check(path, rel)
                break
        else:
            path = download(rel, self.cache/rel, status)
        status("영상 확보", MEDIA[rel][0], MEDIA[rel][0])
        return path

    def unpack(self, rel, future):
        path = future.result()
        raw = self.directory/f"{self.view}-{self.pos%2}.rgb"
        pts = decode(path, raw, self.lengths[rel], self.report("decode", rel))
        self.report("decode", rel)("디코딩 완료", len(pts), len(pts))
        return raw, pts

    def ahead(self):
        if self.pos >= len(self.order):
            return
        for rel in self.order[self.pos:self.pos+2]:
            if rel not in self.files:
                self.files[rel] = self.fetchers.submit(self.fetch, rel)
        rel = self.order[self.pos]
        self.next_file = self.decoders.submit(self.unpack, rel, self.files[rel])

    def open(self, rel, length):
        if rel != self.order[self.pos]:
            raise ValueError("Unexpected video order")
        raw, self.pts = self.next_file.result()
        self.pixels = np.memmap(raw, mode="r", dtype="uint8", shape=(len(self.pts), *SIZE))
        self.active = rel
        self.pos += 1
        path = self.files.pop(rel).result()
        if self.cache in path.parents and rel not in self.order[self.pos:] and (
                shutil.disk_usage(self.cache).free < 14 * 2**30):
            path.unlink()
        self.ahead()


def produce(directory):
    rows = json.loads((directory/"feed.json").read_text())
    for key in ("starts", "sizes", "ep"):
        rows[key] = np.asarray(rows[key])
    rows["stamp"] = np.load(directory/"stamp.npy", mmap_mode="r")
    first = rows["cursor"]
    streams = Streams(rows, directory)
    with ThreadPoolExecutor(2) as fetch, ThreadPoolExecutor(2) as decode_pool:
        streams.cameras = [Ahead(cam, rows, rows["spans"][first][0], fetch, decode_pool)
                           for cam in streams.cameras]
        for number in range(first, len(rows["spans"])):
            while number >= first+2 and not (directory/f"{number-2}.done").exists():
                if os.getppid() != rows["parent"]:
                    return
                sleep(.1)
            publish(directory/"producer.json", dict(block=number, at=monotonic()))
            issues = streams.block(number)
            publish(directory/f"{number}.ready", issues)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    try:
        produce(directory)
    except BaseException:
        publish(directory/"error.json", traceback.format_exc())
        raise
