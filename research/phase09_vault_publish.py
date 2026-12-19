"""Owner workstation: request write-only Kaggle Blob slots, then register private data.
No media passes through this process. Never put the local token file in a notebook.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path, PurePosixPath
import time
from urllib.parse import urlparse

from kaggle import api
from kagglesdk.blobs.types.blob_api_service import ApiStartBlobUploadRequest, ApiBlobType
from kagglesdk.datasets.types.dataset_api_service import (
    ApiCreateDatasetRequest, ApiUploadDirectoryInfo, ApiDatasetNewFile,
)

OWNER = "geekdele"
ORIGINAL = "so101-bench-real-av1-4367"
CACHED = "so101-bench-real-rgb-4367"


def request_slot(rel, size):
    request = ApiStartBlobUploadRequest()
    request.name = PurePosixPath(rel).name
    request.type = ApiBlobType.DATASET
    request.content_length = size
    request.last_modified_epoch_seconds = int(time.time())
    with api.build_kaggle_client() as client:
        reply = client.blobs.blob_api_client.start_blob_upload(request)
    url = urlparse(reply.create_url)
    if url.scheme != "https" or url.hostname not in ("storage.googleapis.com", "www.googleapis.com") or not reply.token:
        raise ValueError(f"Unexpected upload endpoint {url.hostname}")
    return reply.token, reply.create_url


def allocate(folder, name, entries):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    state = folder/"owner.json"
    previous = json.loads(state.read_text()) if state.exists() else {}
    if any(rel not in entries or item["meta"] != entries[rel] for rel, item in previous.items()):
        raise ValueError("Refusing to mix manifests")
    pending = [rel for rel in entries if rel not in previous]
    # Respect service limits. Any error stops further submissions and preserves existing slots.
    with ThreadPoolExecutor(3) as pool:
        for i in range(0, len(pending), 3):
            batch = {pool.submit(request_slot, rel, entries[rel][0]): rel for rel in pending[i:i+3]}
            for task in as_completed(batch):
                rel = batch[task]
                token, url = task.result()
                previous[rel] = dict(meta=entries[rel], token=token, upload=url)
                tmp = state.with_suffix(".new")
                tmp.write_text(json.dumps(previous))
                tmp.replace(state)
            if i % 30 == 0:
                print("Reserved", len(previous), "/", len(entries), flush=True)
    # Private job input contains one-use writes only. No account credential or registration tokens.
    job = folder/"job"
    job.mkdir(mode=0o700, exist_ok=True)
    (job/f"{name}-writes.json").write_text(json.dumps({k: v["upload"] for k,v in previous.items()}))
    (job/"dataset-metadata.json").write_text(json.dumps(dict(
        id=f"{OWNER}/{name}-writes", title=name+"-writes", licenses=[{"name":"other"}])))
    print("Ready", len(previous))


def register(folder, name, receipts):
    records = json.loads((folder/"owner.json").read_text())
    done = {}
    for receipt in receipts:
        for k, meta in json.loads(receipt.read_text())["sent"].items():
            if k in done or records[k]["meta"] != meta:
                raise ValueError(f"Unexpected upload receipt {k}")
            done[k] = meta
    if set(done) != set(records) or not done:
        raise ValueError("Not all files were uploaded")
    directory = ApiUploadDirectoryInfo()
    nodes = {(): directory}
    for rel in sorted(records):
        parts = PurePosixPath(rel).parts
        for i in range(1, len(parts)):
            if parts[:i] not in nodes:
                child = ApiUploadDirectoryInfo()
                child.name = parts[i-1]
                nodes[parts[:i-1]].directories.append(child)
                nodes[parts[:i]] = child
        file = ApiDatasetNewFile()
        file.token = records[rel]["token"]
        nodes[parts[:-1]].files.append(file)
    request = ApiCreateDatasetRequest()
    request.owner_slug, request.slug, request.title = OWNER, name, name
    request.is_private = True
    request.files, request.directories = directory.files, directory.directories
    with api.build_kaggle_client() as client:
        resp = client.datasets.dataset_api_client.create_dataset(request)
    print("private create", resp.status, resp.ref, resp.url)
    if resp.error:
        raise RuntimeError(resp.error[:200])


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path, help="Combined compressed block manifest")
    p.add_argument("--register", type=Path, nargs="+", help="Verified upload receipts")
    args = p.parse_args()
    if args.folder.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Use a private directory outside the repository")
    name = CACHED if args.cache else ORIGINAL
    if args.register:
        register(args.folder, name, args.register)
    else:
        source = args.cache or Path(__file__).with_name("phase09_real_media.json")
        items = json.loads(source.read_text())["files"]
        if not args.cache:
            items = {k:v for k,v in items.items() if k.endswith(".mp4")}
            assert len(items) == 290 and sum(v[0] for v in items.values()) == 59608057019
        allocate(args.folder, name, items)
