"""Download AI-generated images, original bytes. Resumable, one process per source.

    python -u download_fakes.py SOURCE
Training sources go to data/fakes/<source>/, exam-only sources to data/exam/<source>/ (never train on those).
"""
import csv
import io
import json
import random
import sys
import tarfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfFileSystem

import download_reals as R

BASE = Path(__file__).resolve().parent
SEED = 20261126
EXAM = ('openfake_reddit_exam', 'wasit_bench')
R.TARGET.update(openfake_core=8000, openfake_civitai=4000, openfake_reddit=2000, mllm=6000, galeria_gpt2=8000,
                galeria_nbp=6000, midjourney_felix=2000, openfake_reddit_exam=900, wasit_bench=2976)
HUB = 'https://huggingface.co/datasets/{}/resolve/main/{}'
IMAGE = ('.png', '.jpg', '.jpeg', '.webp')


def url_of(repo, name):
    return HUB.format(repo, requests.utils.quote(name))


def row_groups(store, prefix, groups_per_file, cap, license_, parallel=8, keep_real=0):
    """OpenFake parquet: read a few random row groups of many files, only the bytes needed."""
    repo = 'ComplexDataLab/OpenFake'
    files = [f for f in R.repo_files(repo) if f.startswith(prefix)]
    rng = random.Random(SEED)
    rng.shuffle(files)
    fs = HfFileSystem()
    per_generator, lock = Counter(), threading.Lock()
    manifest = store.dir/'manifest.jsonl'
    for line in manifest.read_text(encoding='utf-8').splitlines():
        try:
            per_generator[json.loads(line)['generator']] += 1
        except ValueError:
            pass

    def one(name):
        if store.full():
            return
        for attempt in range(3):
            try:
                with fs.open(f'datasets/{repo}/{name}', 'rb', block_size=8 << 20) as handle:
                    pf = pq.ParquetFile(handle, pre_buffer=True)
                    columns = [c for c in ('image', 'label', 'model', 'type') if c in pf.schema_arrow.names]
                    picked = random.Random(name).sample(range(pf.num_row_groups), min(groups_per_file, pf.num_row_groups))
                    for g in picked:
                        if store.full():
                            return
                        for i, row in enumerate(pf.read_row_group(g, columns=columns).to_pylist()):
                            real = str(row['label']).lower() == 'real'
                            if row.get('type') == 'video' or not row['image'] or not row['image'].get('bytes'):
                                continue
                            if f'{name}#{g}#{i}' in store.keys:     # resumed run
                                continue
                            generator = 'real' if real else row['model']
                            with lock:
                                limit = keep_real if real else cap
                                if per_generator[generator] >= limit:
                                    continue
                                per_generator[generator] += 1
                            store.add(f'{name}#{g}#{i}', row['image']['bytes'], generator=generator, license=license_)
                return
            except Exception as error:          # remote reads fail in many shapes; retry the whole file
                store.fail(type(error).__name__)
                time.sleep(20*(attempt+1))

    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(one, files))


def openfake_core(store):
    row_groups(store, 'core/train', 2, 400, 'CC BY-NC 4.0 (OpenFake)')


def openfake_civitai(store):
    row_groups(store, 'supplement/civitai/', 2, 700, 'CC BY-NC 4.0 (OpenFake)')


def openfake_reddit(store):
    row_groups(store, 'supplement/reddit/', 3, 10**6, 'CC BY-NC 4.0 (OpenFake)', parallel=6)


def openfake_reddit_exam(store):          # the paper's in-the-wild test split: fakes and reals
    row_groups(store, 'reddit/', 6, 600, 'CC BY-NC 4.0 (OpenFake)', parallel=5, keep_real=300)


def loose(store, repo, picks, license_, threads=32):
    """picks: list of (file name, generator)."""
    R.from_urls(store, ((name, url_of(repo, name), dict(generator=generator, license=license_))
                        for name, generator in picks), threads)


def mllm(store):
    repo = 'zr-zhang/MLLM-Generated-Image-Detection-Dataset'
    files = [f for f in R.repo_files(repo, '') if f.lower().endswith(IMAGE) and not f.startswith('images/Real/')]
    rng = random.Random(SEED)
    picks = []
    generators = sorted({f.split('/')[1] for f in files})
    for generator in generators:
        group = [f for f in files if f.split('/')[1] == generator]
        picks += [(f, generator) for f in rng.sample(group, store.target//len(generators))]
    rng.shuffle(picks)
    loose(store, repo, picks, 'research only (see dataset card)')


def gallery(store, repo, generator):
    files = [f for f in R.repo_files(repo, '') if f.lower().endswith(IMAGE)]
    random.Random(SEED).shuffle(files)
    loose(store, repo, ((f, generator) for f in files), 'CC BY 4.0 (dataset card)')


def galeria_gpt2(store):
    gallery(store, 'Goku-OpenLab/gpt-image-2-prompts-datasets', 'GPT Image 2.0')


def galeria_nbp(store):
    gallery(store, 'Goku-OpenLab/nano-banana-pro-prompts-datasets', 'nano-banana-pro')


def midjourney_felix(store):
    repo = 'wafflefan/felix-midjourney-archive'
    shards = [f for f in R.repo_files(repo, '.tar')]
    random.Random(SEED).shuffle(shards)
    for shard in shards:
        for attempt in range(6):            # a broken connection restarts the shard; saved members are skipped
            if store.full():
                return
            try:
                with R.session().get(url_of(repo, shard), stream=True, timeout=(15, 120)) as response:
                    response.raise_for_status()
                    with tarfile.open(fileobj=response.raw, mode='r|') as tar:
                        for member in tar:
                            if store.full():
                                return
                            if member.isfile() and member.name.lower().endswith(IMAGE):
                                key = f'{shard}/{member.name}'
                                if key not in store.keys:
                                    store.add(key, tar.extractfile(member).read(), generator='Midjourney',
                                              license='CC0 (dataset card)')
                break
            except Exception as error:
                store.fail(type(error).__name__)
                print(f'{shard}: {type(error).__name__}, retry {attempt+1}', flush=True)
                time.sleep(20*(attempt+1))


def wasit_bench(store):
    """Keeps every row of metadata.csv, including which social copy each file is."""
    repo = 'wasitaigeneratedcom/frontier-image-video-bench-2026-10'
    text = R.get(url_of(repo, 'metadata.csv'), store).decode('utf-8-sig')
    (store.dir/'metadata.csv').write_text(text, encoding='utf-8')
    files = [f for f in R.repo_files(repo, '') if f.startswith(('images/', 'images_social/'))
             and f.lower().endswith(IMAGE)]
    R.from_urls(store, ((f, url_of(repo, f), dict(path=f)) for f in files), 16)


def main():
    name = sys.argv[1]
    assert name in R.TARGET and name not in ('megalith', 'pd12m')
    R.ROOT = BASE/('data/exam' if name in EXAM else 'data/fakes')
    store = R.Store(name)
    print(f'{time.strftime("%H:%M:%S")} {name}: start with {len(store.keys)}/{store.target}', flush=True)
    globals()[name](store)
    store.report()
    print(f'{name}: DONE', flush=True)


if __name__ == '__main__':
    main()
