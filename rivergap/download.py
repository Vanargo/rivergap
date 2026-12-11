"""Fetch and verify the two CAMELS-US inputs specified in research_protocol.md."""

import argparse
import hashlib
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

BASE_URL = 'https://zenodo.org/records/15529996/files/'
ARCHIVE = 'basin_timeseries_v1p2_metForcing_obsFlow.zip'
REGISTRY = 'camels_name.txt'
EXPECTED_MD5 = {
    ARCHIVE: '8e9a466710e8270b58f01d332a87184f',
    REGISTRY: 'c96491b32c4df55a31bead7ceca7d64b',
}
BLOCK = 1024 * 1024
ARCHIVE_BYTES = 3_406_626_583
SEGMENT = 64 * BLOCK


@contextmanager
def download_lock(directory):
    # The operating system releases the lock even if a download is interrupted.
    lock_path = directory / '.download.lock'
    with lock_path.open('a+b') as handle:
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f'{directory}: another download already owns this directory') from error
        yield


def fingerprint(path):
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(BLOCK):
            md5.update(chunk)
            sha256.update(chunk)
    return {'md5': md5.hexdigest(), 'sha256': sha256.hexdigest(), 'bytes': path.stat().st_size}


def verified_inputs(directory):
    inputs = {}
    for name, expected in EXPECTED_MD5.items():
        actual = fingerprint(directory / name)
        if actual['md5'] != expected:
            raise ValueError(f'{name}: MD5 {actual["md5"]}, expected {expected}')
        inputs[name] = actual
    return inputs


def fetch(path, expected):
    if path.exists():
        if fingerprint(path)['md5'] != expected:
            raise ValueError(f'{path}: existing file failed MD5 verification')
        return

    partial = path.with_suffix(path.suffix + '.part')
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset and fingerprint(partial)['md5'] == expected:
            break
        request = Request(BASE_URL + path.name, headers={'Range': f'bytes={offset}-'} if offset else {})
        try:
            with urlopen(request, timeout=60) as response:
                if response.status == 206:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    if not match or int(match[1]) != offset or int(match[2]) + 1 != int(match[3]):
                        raise ValueError(f'{path.name}: unexpected Content-Range')
                    total = int(match[3])
                elif response.status == 200:
                    offset = 0
                    total = int(response.headers['Content-Length']) if 'Content-Length' in response.headers else None
                else:
                    raise ValueError(f'{path.name}: unexpected HTTP status {response.status}')
                if total is not None and shutil.disk_usage(path.parent).free < total - offset:
                    raise OSError(f'{path.name}: insufficient free disk space')
                print(f'{path.name}: downloading from byte {offset:,}', flush=True)
                with partial.open('ab' if offset else 'wb') as stream:
                    shutil.copyfileobj(response, stream, length=BLOCK)
                if total is not None and partial.stat().st_size != total:
                    raise ConnectionError(f'{path.name}: incomplete download')
            break
        except (URLError, ConnectionError, TimeoutError, IncompleteRead) as error:
            if attempt == 4:
                raise
            print(f'{path.name}: {error}. Retrying.', flush=True)
            time.sleep(2 ** attempt)

    actual = fingerprint(partial)
    if actual['md5'] != expected:
        raise ValueError(f'{partial}: MD5 {actual["md5"]}, expected {expected}')
    partial.replace(path)
    print(f'{path.name}: verified SHA-256 {actual["sha256"]}', flush=True)


def archive_segment(directory, start):
    end = min(start + SEGMENT, ARCHIVE_BYTES) - 1
    target = directory / f'{start:010d}.segment'
    if target.exists() and target.stat().st_size == end - start + 1:
        return target
    temporary = target.with_suffix('.partial')
    for attempt in range(5):
        offset = temporary.stat().st_size if temporary.exists() else 0
        if offset == end - start + 1:
            break
        request = Request(BASE_URL + ARCHIVE + '?download=1', headers={'Range': f'bytes={start + offset}-{end}'})
        try:
            with urlopen(request, timeout=60) as response:
                expected = f'bytes {start + offset}-{end}/{ARCHIVE_BYTES}'
                if response.status != 206 or response.headers.get('Content-Range') != expected:
                    raise ValueError(f'archive range response does not match {expected}')
                with temporary.open('ab' if offset else 'wb') as stream:
                    shutil.copyfileobj(response, stream, length=BLOCK)
            if temporary.stat().st_size != end - start + 1:
                raise ConnectionError(f'archive segment at offset {start} is incomplete')
            break
        except (URLError, ConnectionError, TimeoutError, IncompleteRead) as error:
            if attempt == 4:
                raise
            print(f'Archive offset {start + offset:,}: {error}. Retrying.', flush=True)
            time.sleep(2 ** attempt)
    temporary.replace(target)
    print(f'Archive segment completed: {end + 1:,}/{ARCHIVE_BYTES:,} bytes (offset {start:,})', flush=True)
    return target


def fetch_archive(path):
    if path.exists():
        fetch(path, EXPECTED_MD5[path.name])
        return
    directory = path.parent / '.archive-segments'
    directory.mkdir(exist_ok=True)
    if shutil.disk_usage(path.parent).free < 2 * ARCHIVE_BYTES:
        raise OSError('insufficient disk space for the archive and temporary segments')
    offsets = range(0, ARCHIVE_BYTES, SEGMENT)
    with ThreadPoolExecutor(max_workers=4) as executor:
        segments = list(executor.map(lambda offset: archive_segment(directory, offset), offsets))
    temporary = path.with_suffix('.assembling')
    with temporary.open('wb') as output:
        for segment in segments:
            with segment.open('rb') as source:
                shutil.copyfileobj(source, output, length=BLOCK)
    actual = fingerprint(temporary)
    if actual['md5'] != EXPECTED_MD5[path.name]:
        raise ValueError(f'{temporary}: unexpected MD5 {actual["md5"]}')
    temporary.replace(path)
    for segment in segments:
        segment.unlink()
    directory.rmdir()
    print(f'{path.name}: verified SHA-256 {actual["sha256"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    with download_lock(args.data_dir):
        fetch(args.data_dir / REGISTRY, EXPECTED_MD5[REGISTRY])
        fetch_archive(args.data_dir / ARCHIVE)


if __name__ == '__main__':
    main()
