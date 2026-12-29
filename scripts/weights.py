"""Run on the storage host only. The controller supplies LOCK and DIR."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import time


def digest(size, signature):
    if len(signature) == 64:
        return hashlib.sha256()
    return hashlib.sha1(f'blob {size}\0'.encode(), usedforsecurity=False)


def fetch(entry):
    import requests
    name, (size, signature) = entry
    base = DIR / 'weights'
    target, part = base / name, base / (name + '.part')
    if Path(name).name != name or name in ('', '..', '.') or target.is_symlink() or part.is_symlink():
        raise ValueError(name)
    url = f"https://huggingface.co/{LOCK['model']}/resolve/{LOCK['revision']}/{name}"
    token_file = Path.home() / '.hf_token'
    headers = {'Accept-Encoding': 'identity'}
    if token_file.is_file():
        headers['Authorization'] = 'Bearer ' + token_file.read_text().strip()
    for attempt in range(6):
        h = digest(size, signature)
        previous = target if target.exists() else part
        pos = 0
        if previous.exists():
            with previous.open('rb') as fp:
                for chunk in iter(lambda: fp.read(2**20), b''):
                    h.update(chunk)
                    pos += len(chunk)
                os.posix_fadvise(fp.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if previous == target:
            if pos != size or h.hexdigest() != signature:
                raise ValueError(f'Existing file failed verification: {name}')
            target.chmod(0o644)
            return
        if pos < size:
            if shutil.disk_usage(base).free < 100 * 2**30 + size:
                raise OSError('Insufficient disk space for download and NVMe reserve')
            request = headers.copy()
            if pos:
                request['Range'] = f'bytes={pos}-'
            try:
                with requests.get(url, headers=request, stream=True, timeout=(15, 90)) as r:
                    if r.status_code == 206:
                        if not r.headers.get('Content-Range', '').startswith(f'bytes {pos}-'):
                            raise ValueError('Unexpected offset')
                    elif r.status_code == 200:
                        pos, h = 0, digest(size, signature)
                    else:
                        raise requests.HTTPError(str(r.status_code))
                    with part.open('ab' if pos else 'wb') as fp:
                        for data in r.iter_content(2**20):
                            if fp.tell() + len(data) > size:
                                raise ValueError('Unexpected file size')
                            fp.write(data)
                            h.update(data)
                        fp.flush()
                        os.fdatasync(fp.fileno())
                        os.posix_fadvise(fp.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except requests.RequestException:
                if attempt == 5:
                    raise OSError(f'Fetch failed: {name}. Check model access and network.') from None
                time.sleep(2 ** attempt)
                continue
        if part.stat().st_size == size and h.hexdigest() == signature:
            part.chmod(0o644)
            part.replace(target)
            print('Verified', name, flush=True)
            return
        part.unlink()
    raise ValueError(f'Digest mismatch: {name}')


def download():
    with (DIR / '.download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        marker = DIR / 'verified'
        marker.unlink(missing_ok=True)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(fetch, LOCK['files'].items()))
        marker.write_text(LOCK['revision'] + '\n')
        print('Verified', len(LOCK['files']), 'files', flush=True)
