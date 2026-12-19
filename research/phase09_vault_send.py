"""Kaggle CPU. Stream validated Kaggle inputs directly to private dataset staging."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from time import sleep, monotonic
from urllib.parse import urlparse

import requests
from tqdm import tqdm

from phase09_real_media import MEDIA, acquire
from phase09_vault import INPUT, ROOT, cached, write


def transfer(path, entry, address):
    """One-use PUT only. Do not log cloud session URLs, response bodies or HTTP errors."""
    url = urlparse(address)
    if url.scheme != "https" or url.hostname not in ("www.googleapis.com", "storage.googleapis.com"):
        raise ValueError("Invalid Kaggle upload destination")
    size, wanted = entry
    if path.stat().st_size != size:
        raise ValueError(f"Length mismatch {path}")
    sha = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 << 20), b""):
            sha.update(block)
    if sha.hexdigest() != wanted:
        raise ValueError(f"Hash mismatch {path}")
    offset = 0
    with path.open("rb") as file:
        for attempt in range(5):
            if attempt:
                sleep(2**attempt)
            try:
                if attempt:
                    check = requests.put(address, headers={"Content-Length": "0",
                        "Content-Range": f"bytes */{size}"}, timeout=(15, 60), allow_redirects=False)
                    if check.status_code in (200, 201):
                        return
                    if check.status_code != 308:
                        raise RuntimeError(f"Upload status {check.status_code} for {path.name}")
                    offset = int(check.headers["Range"].split("-")[1])+1 if "Range" in check.headers else 0
                if not 0 <= offset < size:
                    raise ValueError("Unexpected offset")
                file.seek(offset)
                headers = {"Content-Type": "application/octet-stream",
                           "Content-Range": f"bytes {offset}-{size-1}/{size}"}
                result = requests.put(address, headers=headers, data=file,
                                      timeout=(15, 180), allow_redirects=False)
                if result.status_code in (200, 201):
                    return
                if result.status_code not in (308, 500, 502, 503, 504):
                    raise RuntimeError(f"Upload HTTP {result.status_code} for {path.name}")
            except requests.RequestException:
                pass
    raise RuntimeError(f"Upload stalled at {path.name}")


def source_and_send(key, paths, entries, slots):
    if key in paths:
        transfer(paths[key], entries[key], slots[key])
        return
    # Only newly downloaded scratch bytes are released, after a successful resumable PUT.
    scratch = Path("/kaggle/temp/so101_stage")/key
    path = acquire(ROOT, key, scratch)
    transfer(path, entries[key], slots[key])
    if path == scratch:
        scratch.unlink()


def send(cache=False):
    kind = "rgb" if cache else "av1"
    manifest, = INPUT.rglob(f"so101-bench-real-{kind}-4367-writes.json")
    slots = json.loads(manifest.read_text())
    if cache:
        from phase09_vault_codec import combined
        entries, paths = combined(INPUT)
    else:
        paths, entries = cached([1, 2, 3]), MEDIA
        if len(paths) != 155:
            raise ValueError("Unexpected inventory")
    if not set(paths) <= set(entries) or set(slots) != set(entries):
        raise ValueError("Incomplete inputs or upload slots")
    report = dict(sent={}, failures={})
    for old in [*INPUT.rglob("receipt.json"), Path("receipt.json")]:
        if not old.exists():
            continue
        for key, value in json.loads(old.read_text())["sent"].items():
            if key not in entries or list(entries[key]) != value:
                raise ValueError("Bad earlier receipt")
            report["sent"][key] = value
    pending = [k for k in entries if k not in report["sent"]]
    print("Input files", len(paths), "expected", len(entries), "pending", len(pending), flush=True)
    started = monotonic()
    with ThreadPoolExecutor(3) as pool, tqdm(total=sum(x[0] for x in entries.values()),
            unit="B", unit_scale=True, mininterval=3, desc="Kaggle 비공개 저장 준비") as bar:
        bar.update(sum(v[0] for v in report["sent"].values()))
        tasks = {pool.submit(source_and_send, key, paths, entries, slots): key for key in pending}
        for task in as_completed(tasks):
            key = tasks[task]
            if task.cancelled():
                continue
            try:
                task.result()
            except Exception as exc:
                report["failures"][key] = type(exc).__name__
                print("Transfer error", key, type(exc).__name__,
                      str(exc)[:90] if type(exc) is RuntimeError and "http" not in str(exc) else "",
                      flush=True)
                if "rate limit" in str(exc) or "429" in str(exc) or len(report["failures"]) >= 3:
                    for f in tasks:
                        f.cancel()
            else:
                report["sent"][key] = entries[key]
                bar.set_postfix_str(f"{len(report['sent'])}/{len(entries)} · {Path(key).name}", refresh=False)
                bar.update(entries[key][0])
                if len(report["sent"]) % 5 == 0:
                    print("Verified & staged", len(report["sent"]), "/", len(entries),
                          "seconds", round(monotonic()-started), flush=True)
            finally:
                write(Path("receipt.json"), report)
    print("Complete" if len(report["sent"]) == len(entries) else "PARTIAL",
          len(report["sent"]), len(entries), flush=True)
