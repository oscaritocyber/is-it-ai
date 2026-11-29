"""Download full-resolution real images, original bytes (no re-encoding). Resumable.

    python -u download_reals.py SOURCE        # one process per source
Output: data/reals/<source>/*.jpg|png|webp plus data/reals/<source>/manifest.jsonl
"""
import hashlib
import io
import json
import random
import shutil
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi
from PIL import Image

ROOT = Path(__file__).resolve().parent/'data/reals'
HEADERS = {'User-Agent': 'dataset-downloader/1.0'}
MIN_FREE = 25 << 30
MAX_BYTES = 12 << 20
TARGET = dict(megalith=60000, commoncatalog=30000, pd12m=20000, unsplash=8000, wikiart=15000,
              vision_whatsapp=7565, capturas_web=1000)
Image.MAX_IMAGE_PIXELS = 120_000_000
SEED = 20261126


class Store:
    def __init__(self, name):
        self.name, self.target = name, TARGET[name]
        self.dir = ROOT/name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.keys, self.hashes = set(), set()
        manifest = self.dir/'manifest.jsonl'
        if manifest.exists():
            for line in manifest.read_text(encoding='utf-8').splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                self.keys.add(row['key'])
                self.hashes.add(row['sha256'])
        self.manifest = manifest.open('a', encoding='utf-8')
        self.errors = Counter()
        self.started, self.at_start, self.last_report = time.time(), len(self.keys), 0.

    def full(self):
        return len(self.keys) >= self.target

    def add(self, key, data, **meta):
        if self.full() or key in self.keys:
            return
        if shutil.disk_usage(self.dir).free < MIN_FREE:
            raise SystemExit('STOPPED: less than 25 GB free')
        if not 1000 < len(data) <= MAX_BYTES:
            return self.fail('size')
        try:
            with Image.open(io.BytesIO(data)) as image:
                width, height, fmt = image.width, image.height, image.format
                if min(width, height) < 256:
                    return self.fail('too small')
                if fmt not in ('JPEG', 'PNG', 'WEBP', 'MPO'):
                    return self.fail('format')
                image.verify()
        except Exception:
            return self.fail('cannot decode')
        digest = hashlib.sha256(data).hexdigest()
        extension = {'PNG': '.png', 'WEBP': '.webp'}.get(fmt, '.jpg')
        with self.lock:
            if self.full() or digest in self.hashes:
                return
            folder = self.dir/digest[:2]
            folder.mkdir(exist_ok=True)
            (folder/f'{digest}{extension}').write_bytes(data)
            row = dict(key=key, sha256=digest, file=f'{digest[:2]}/{digest}{extension}', width=width, height=height,
                       bytes=len(data), source=self.name, **meta)
            self.manifest.write(json.dumps(row, ensure_ascii=False, default=str)+'\n')
            self.manifest.flush()
            self.keys.add(key)
            self.hashes.add(digest)
            if time.time()-self.last_report > 60:
                self.report()

    def fail(self, reason):
        with self.lock:
            self.errors[reason] += 1

    def report(self):
        self.last_report = time.time()
        rate = (len(self.keys)-self.at_start)/max(1, time.time()-self.started)
        print(f'{time.strftime("%H:%M:%S")} {self.name}: {len(self.keys)}/{self.target} '
              f'({rate:.1f}/s) errors {dict(self.errors)}', flush=True)


local = threading.local()
pause_until = [0.]


def session():
    if not hasattr(local, 's'):
        local.s = requests.Session()
        local.s.headers.update(HEADERS)
    return local.s


def get(url, store, tries=4):
    for attempt in range(tries):
        if (delay := pause_until[0]-time.time()) > 0:
            time.sleep(delay)
        try:
            response = session().get(url, timeout=(15, 90))
        except requests.RequestException as error:
            reason = type(error).__name__
        else:
            if response.status_code == 200:
                return response.content
            reason = f'HTTP {response.status_code}'
            if response.status_code in (429, 503):      # the server asks us to slow down: everyone waits
                retry = response.headers.get('retry-after', '')
                pause_until[0] = time.time()+min(300, int(retry) if retry.isdigit() else 20*(attempt+1))
            elif response.status_code < 500:
                break
        time.sleep(2*(attempt+1))
    store.fail(reason)
    return None


def from_urls(store, items, threads):
    """items: iterable of (key, url, meta)."""
    def one(key, url, meta):
        data = get(url, store)
        if data is not None:
            store.add(key, data, url=url, **meta)

    with ThreadPoolExecutor(threads) as pool:
        pending = set()
        for key, url, meta in items:
            if store.full():
                break
            if key in store.keys:
                continue
            pending.add(pool.submit(one, key, url, meta))
            if len(pending) >= threads*3:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
        for future in pending:
            future.result()


def repo_files(repo, suffix='.parquet'):
    return sorted(f for f in HfApi().list_repo_files(repo, repo_type='dataset') if f.endswith(suffix))


def parquet(store, repo, name):
    """Download a whole parquet file to a temporary folder."""
    temporary = ROOT/'_tmp'/store.name
    temporary.mkdir(parents=True, exist_ok=True)
    path = temporary/hashlib.sha1(name.encode()).hexdigest()
    url = f'https://huggingface.co/datasets/{repo}/resolve/main/{requests.utils.quote(name)}'
    for attempt in range(5):
        try:
            with session().get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                with path.open('wb') as handle:
                    for chunk in response.iter_content(1 << 20):
                        handle.write(chunk)
            return path
        except requests.RequestException as error:
            store.fail('parquet '+type(error).__name__)
            time.sleep(15*(attempt+1))
    return None


def megalith(store):
    def items():
        files = repo_files('madebyollin/megalith-10m')
        rng = random.Random(SEED)
        rng.shuffle(files)
        for name in files:
            path = parquet(store, 'madebyollin/megalith-10m', name)
            table = pq.read_table(path, columns=['url_highres', 'url_source'])
            path.unlink()
            for i in rng.sample(range(table.num_rows), 40000):
                url = table['url_highres'][i].as_py()
                yield url, url, dict(page=table['url_source'][i].as_py(), license='flickr no-known-copyright / PD / CC0')
    from_urls(store, items(), 40)


def pd12m(store):
    def items():
        files = [f for f in repo_files('Spawning/PD12M') if f.startswith('metadata/')]
        rng = random.Random(SEED)
        rng.shuffle(files)
        for name in files:
            path = parquet(store, 'Spawning/PD12M', name)
            table = pq.read_table(path, columns=['id', 'url', 'width', 'height', 'license', 'source', 'mime_type'])
            path.unlink()
            used = Counter()
            order = list(range(table.num_rows))
            rng.shuffle(order)
            for i in order:
                row = {c: table[c][i].as_py() for c in table.column_names}
                if row['mime_type'] not in ('image/jpeg', 'image/png') or not row['width'] or not row['height']:
                    continue
                if min(row['width'], row['height']) < 512 or max(row['width'], row['height']) > 6000:
                    continue
                # specimen photos and museum scans would otherwise dominate
                cap = 2000 if row['source'] == 'Wikimedia Commons' else 300 if row['source'] == 'iNaturalist' else 60
                used[row['source']] += 1
                if used[row['source']] > cap:
                    continue
                yield str(row['id']), row['url'], dict(license=row['license'], origin=row['source'])
    from_urls(store, items(), 128)


def unsplash(store):
    repo = '1aurent/unsplash-lite'

    def items():
        for name in repo_files(repo):
            path = parquet(store, repo, name)
            photos = pq.read_table(path, columns=['photo'])['photo'].to_pylist()
            path.unlink()
            random.Random(SEED).shuffle(photos)
            for photo in photos[:store.target//3+200]:
                yield photo['id'], photo['image_url'], dict(page=photo['url'], license='Unsplash Lite terms')
    from_urls(store, items(), 64)


def embedded(store, repo, files, columns, rows_per_file, handle_row, parallel=3):
    """Parquet files that carry the image bytes: download, extract, delete."""
    def one(name):
        if store.full():
            return
        done_marker = ROOT/'_tmp'/store.name/(hashlib.sha1(name.encode()).hexdigest()+'.done')
        if done_marker.exists():
            return
        path = parquet(store, repo, name)
        if path is None:
            return
        taken = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            for index, row in enumerate(batch.to_pylist()):
                if taken >= rows_per_file or store.full():
                    break
                taken += handle_row(name, taken, row)
            if taken >= rows_per_file or store.full():
                break
        path.unlink()
        done_marker.touch()

    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(one, files))


def commoncatalog(store):
    repo = 'common-canvas/commoncatalog-cc-by'
    info = HfApi().dataset_info(repo, files_metadata=True)
    # mid-sized files spread over every resolution range and aspect ratio
    files = [s.rfilename for s in info.siblings if s.rfilename.endswith('.parquet') and 40e6 < (s.size or 0) < 700e6]
    random.Random(SEED).shuffle(files)
    per_author = Counter()
    seen = Counter()

    def row_to_image(name, taken, row):
        author = row['uid']
        with store.lock:
            seen[name] += 1
            key = f'{name}#{seen[name]}'
            if per_author[author] >= 40:
                return 0
            per_author[author] += 1
        store.add(key, row['jpg'], page=row['pageurl'], license=row['licensename'], license_url=row['licenseurl'],
                  author=row['unickname'], taken=str(row['datetaken']), device=row['capturedevice'])
        return 1

    columns = ['uid', 'unickname', 'datetaken', 'capturedevice', 'pageurl', 'licensename', 'licenseurl', 'jpg']
    embedded(store, repo, files, columns, 400, row_to_image, parallel=4)


def wikiart(store):
    repo = 'huggan/wikiart'
    files = repo_files(repo)
    random.Random(SEED).shuffle(files)

    def row_to_image(name, taken, row):
        store.add(f'{name}#{taken}', row['image']['bytes'], license='unknown (WikiArt)', artist=row['artist'],
                  genre=row['genre'], style=row['style'])
        return 1

    embedded(store, repo, files[:36], ['image', 'artist', 'genre', 'style'], 460, row_to_image, parallel=3)


def vision_whatsapp(store):
    listing = get('https://lesc.dinfo.unifi.it/VISION/VISION_files.txt', store)
    urls = [u.strip().replace('http://', 'https://') for u in listing.decode().splitlines()]
    urls = [u for u in urls if '/natWA/' in u and u.lower().endswith(('.jpg', '.jpeg'))]
    random.Random(SEED).shuffle(urls)
    from_urls(store, ((u, u, dict(device=u.split('/dataset/')[-1].split('/')[0], license='VISION dataset terms'))
                      for u in urls), 4)


def capturas_web(store):
    base = 'https://huggingface.co/datasets/silatus/1k_Website_Screenshots_and_Metadata/resolve/main/'
    from_urls(store, ((f'{i:04d}', f'{base}{i:04d}/screenshot.png', dict(license='see dataset card')) for i in range(1, 1001)), 4)


def main():
    name = sys.argv[1]
    store = Store(name)
    print(f'{time.strftime("%H:%M:%S")} {name}: start with {len(store.keys)}/{store.target}', flush=True)
    globals()[name](store)
    store.report()
    print(f'{name}: DONE', flush=True)


if __name__ == '__main__':
    main()
