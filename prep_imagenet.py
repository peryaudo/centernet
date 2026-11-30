"""Convert the gated HF ImageNet-1k parquet files into a small packed dataset for fast low-res pretraining.

Each image is shrunk so that its short side is `short_side` px (aspect kept, long side capped at 2x),
re-encoded as JPEG q90 and appended to <out>/{train,val}.bin (see packed.py). ~11 GB for short_side=160.

    python prep_imagenet.py --out data/imagenet1k-s160 [--limit-files 1 --limit-rows 2000] [--publish]

Requires HF_TOKEN (or a proxy that injects one) with access to ILSVRC/imagenet-1k.
"""
import argparse
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from packed import PackedWriter, packed_exists

REPO = "ILSVRC/imagenet-1k"
REVISION = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
DATASET_NAME = "imagenet1k-s160"


def shrink(args):
    blob, short_side = args
    try:
        im = Image.open(io.BytesIO(blob))
        w, h = im.size
        s = short_side / min(w, h)
        if s < 1:
            im.draft("RGB", (math.ceil(w * s), math.ceil(h * s)))  # fast JPEG DCT-domain downscale
        im = im.convert("RGB")
        w, h = im.size
        s = short_side / min(w, h)
        nw, nh = max(short_side, round(w * s)), max(short_side, round(h * s))
        if (nw, nh) != (w, h):
            im = im.resize((nw, nh), Image.BICUBIC)
        if max(nw, nh) > 2 * short_side:  # cap extreme aspect ratios (center crop the long side)
            if nw > nh:
                x0 = (nw - 2 * short_side) // 2
                im = im.crop((x0, 0, x0 + 2 * short_side, nh))
            else:
                y0 = (nh - 2 * short_side) // 2
                im = im.crop((0, y0, nw, y0 + 2 * short_side))
        out = io.BytesIO()
        im.save(out, format="JPEG", quality=90)
        return out.getvalue()
    except Exception as e:  # a corrupt image must not kill a multi-hour job
        print(f"warning: skipping undecodable image: {e}", file=sys.stderr)
        return None


def list_files(split):
    from huggingface_hub import HfApi

    prefix = {"train": "data/train-", "val": "data/validation-"}[split]
    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION) if f.startswith(prefix)]
    return sorted(files)


def build(out_dir, short_side=160, limit_files=None, limit_rows=None, workers=None, splits=("val", "train")):
    from huggingface_hub import hf_hub_download

    out_dir = Path(out_dir)
    workers = workers or os.cpu_count()
    tmp = Path(tempfile.mkdtemp(prefix="in1k-", dir=out_dir.parent if out_dir.parent.exists() else None))
    for split in splits:
        if packed_exists(out_dir, split):
            print(f"{split}: already packed", flush=True)
            continue
        files = list_files(split)[: limit_files or None]
        writer = PackedWriter(out_dir, split)
        t0, skipped = time.time(), 0

        def fetch(f):
            return hf_hub_download(REPO, f, repo_type="dataset", revision=REVISION, local_dir=tmp)

        with ThreadPoolExecutor(3) as dl, Pool(workers) as pool:
            futures = [dl.submit(fetch, f) for f in files[:3]]
            for i, f in enumerate(files):
                path = futures[i].result()
                if i + 3 < len(files):
                    futures.append(dl.submit(fetch, files[i + 3]))
                pf = pq.ParquetFile(path)
                n_file = 0
                for batch in pf.iter_batches(batch_size=512, columns=["image", "label"]):
                    rows = batch.to_pylist()
                    if limit_rows:
                        rows = rows[: max(0, limit_rows - n_file)]
                    for r, small in zip(rows, pool.imap(shrink, [(r["image"]["bytes"], short_side) for r in rows], chunksize=16)):
                        if small is None:
                            skipped += 1
                            continue
                        writer.add(small, int(r["label"]))
                    n_file += len(rows)
                    if limit_rows and n_file >= limit_rows:
                        break
                os.remove(path)
                el = time.time() - t0
                print(f"{split}: file {i + 1}/{len(files)} total {len(writer)} images, {len(writer) / el:.0f} img/s, skipped {skipped}", flush=True)
        writer.close()
    return out_dir


def publish(out_dir, short_side):
    from tools import r2

    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or os.environ.get("GIT_SHA", "unknown")
    manifest = {
        "source_prefixes": [f"hf:{REPO}@{REVISION}"],
        "converter_commit": os.environ.get("GIT_SHA", sha),
        "schema": "packed.py format: {train,val}.bin + .idx.npy (int64 offsets) + .meta.pkl (list[int] labels 0-999); "
        f"JPEG q90, short side {short_side}px, long side <= 2x short side",
        "notes": "ImageNet-1k (ILSVRC2012) train/val shrunk for low-resolution ResNet pretraining",
    }
    return r2.publish_dataset(out_dir, DATASET_NAME, manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--short-side", type=int, default=160)
    p.add_argument("--limit-files", type=int)
    p.add_argument("--limit-rows", type=int, help="max rows per parquet file (smoke tests)")
    p.add_argument("--workers", type=int)
    p.add_argument("--publish", action="store_true")
    a = p.parse_args()
    build(a.out, a.short_side, a.limit_files, a.limit_rows, a.workers)
    if a.publish:
        print(json.dumps({"published": publish(a.out, a.short_side)}))
