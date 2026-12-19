"""9r-g. Kaggle CPU-only raw inventory. Never called from the GPU process."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import inspect
import json
import os
from pathlib import Path
import shutil
from time import monotonic

from tqdm import tqdm

from phase09_real_media import ROOT as SAMPLE, MEDIA, REVISION, acquire, groups, verify_inputs

ROOT = Path(os.environ.get("REAL4367_ROOT", SAMPLE))
INPUT = Path("/kaggle/input")
RAW = Path("/kaggle/working/real_media")
LIMIT = 16_000_000_000


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def cached(indices):
    paths = {rel: ROOT/rel for rel in MEDIA if (ROOT/rel).is_file()}
    for number in indices:
        manifest, = INPUT.rglob(f"media_{number:02d}.json")
        info = json.loads(manifest.read_text())
        if info["revision"] != REVISION:
            raise ValueError(manifest)
        for rel, entry in info["files"].items():
            file = manifest.parent/rel
            if tuple(entry) != MEDIA[rel] or file.stat().st_size != entry[0] or rel in paths:
                raise ValueError(f"Unexpected duplicate or incompatible media {file}")
            paths[rel] = file
    return paths


def split(names, parts=3):
    total = sum(MEDIA[k][0] for k in names)
    subsets = [[] for _ in range(parts)]
    size = 0
    for rel in names:
        n = MEDIA[rel][0]
        subsets[(2*size+n)*parts//(2*total)].append(rel)
        size += n
    return subsets


def stage(index):
    verify_inputs(ROOT)
    old = cached([1, 2])
    names = [p for group in groups(ROOT) for p in group if p not in old]
    if len(old) != 84 or len(names) != 206 or set(old).union(names) != set(MEDIA):
        raise ValueError("Unexpected input inventory")
    parts = split(names)
    selected = parts[index-3]
    issue = "videos/observation.images.wrist/chunk-000/file-020.mp4"
    if issue in selected:
        selected.insert(0, selected.pop(selected.index(issue)))
    total = sum(MEDIA[k][0] for k in selected)
    RAW.mkdir(exist_ok=True)
    free = shutil.disk_usage(RAW).free
    print("CPU shard", index, "existing", len(old), "missing", len(names),
          "files", len(selected), "bytes", total, "free", free, flush=True)
    if total > LIMIT or free < total+(512 << 20):
        raise OSError("Output size exceeds shard budget")
    import kagglehub
    print("Dataset upload API", kagglehub.__version__, inspect.signature(kagglehub.dataset_upload) if hasattr(kagglehub,"dataset_upload") else None,
          flush=True)
    receipt = dict(revision=REVISION, shard=index, expected=len(selected), bytes=total,
                   files={}, errors={})
    start = monotonic()
    done = 0
    with ThreadPoolExecutor(2) as pool, tqdm(total=total, unit="B", unit_scale=True,
                                            mininterval=10, desc="SHA-256 verified") as bar:
        tasks = {pool.submit(acquire, ROOT, rel, RAW/rel): rel for rel in selected}
        for future in as_completed(tasks):
            rel = tasks[future]
            try:
                future.result()
            except Exception as exc:
                receipt["errors"][rel] = f"{type(exc).__name__} {str(exc)[:140]}"
                print("Failed", rel, receipt["errors"][rel], flush=True)
                if "rate limit" in str(exc):
                    for f in tasks:
                        f.cancel()
                    break
            else:
                receipt["files"][rel] = MEDIA[rel]
                done += MEDIA[rel][0]
                bar.update(MEDIA[rel][0])
                eta = (monotonic()-start)*(total-done)/done
                print(f"{len(receipt['files'])}/{len(tasks)} {rel} ETA {eta:.0f}s", flush=True)
            finally:
                write(RAW/f"media_{index:02d}.json", receipt)
    if done != total or len(receipt["files"]) != len(selected):
        raise RuntimeError("Incomplete shard, keep verified files and partial downloads")
    print("Complete", index, len(selected), done, "seconds", monotonic()-start, flush=True)
