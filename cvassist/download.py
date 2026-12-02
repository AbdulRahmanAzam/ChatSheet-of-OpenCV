"""Download the model files cvassist needs (once) into the user cache folder."""
from pathlib import Path
import hashlib, shutil, sys, tempfile, urllib.request, zipfile

BASE_URL = 'https://github.com/AbdulRahmanAzam/ChatSheet-of-OpenCV/releases/download/models-v1/'

# name -> (zip file, size in bytes, sha256, file that proves it is installed, what it is for)
MODELS = {
    'nli-deberta-v3-base': ('nli-deberta-v3-base.zip', 196831506,
                            '8d30d327b8d900ae6670063fea6a498ad595dd71448754e7ac5437f630de2ed9',
                            'model_quint8_avx2.onnx', 'MCQ reader'),
    'ms-marco-MiniLM-L-6-v2': ('ms-marco-MiniLM-L-6-v2.zip', 16244121,
                               '377b2395e1c723e3b36746090ad0a266f92115c376f8ef09baba1f242f0b7ce8',
                               'model_quantized.onnx', 'answer re-ranker'),
}


def installed(models_dir: Path, name: str) -> bool:
    return (models_dir / name / MODELS[name][3]).is_file()


def missing(models_dir: Path) -> list:
    return [n for n in MODELS if not installed(models_dir, n)]


def _fetch(url: str, dest: Path, size: int, label: str) -> None:
    req = urllib.request.Request(url, headers={'User-Agent': 'cvassist'})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, 'wb') as f:
        done, last = 0, -1
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            pct = int(done * 100 / size) if size else 0
            if pct != last:
                print(f'\r  {label}: {done / 1e6:6.1f} / {size / 1e6:.1f} MB ({pct}%)', end='', file=sys.stderr, flush=True)
                last = pct
    print(file=sys.stderr)


def download(models_dir: Path, names=None, force: bool = False) -> bool:
    """Download and unpack the given models (default: all missing ones). Returns True if all are present."""
    names = list(names or MODELS)
    todo = [n for n in names if force or not installed(models_dir, n)]
    if not todo:
        return True
    models_dir.mkdir(parents=True, exist_ok=True)
    total = sum(MODELS[n][1] for n in todo) / 1e6
    print(f'Downloading model files ({total:.0f} MB, one time only) into {models_dir}', file=sys.stderr)
    ok = True
    for name in todo:
        zip_name, size, sha, _, label = MODELS[name]
        with tempfile.TemporaryDirectory(dir=models_dir) as tmp:
            zpath = Path(tmp) / zip_name
            try:
                _fetch(BASE_URL + zip_name, zpath, size, label)
            except OSError as e:
                print(f'  {label}: download failed ({e}). Check your internet and run:  cvassist setup', file=sys.stderr)
                ok = False
                continue
            h = hashlib.sha256()
            with open(zpath, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
            if h.hexdigest() != sha:
                print(f'  {label}: file is corrupt (checksum mismatch). Run:  cvassist setup', file=sys.stderr)
                ok = False
                continue
            with zipfile.ZipFile(zpath) as zf:
                for member in zf.namelist():                      # only plain files inside <name>/
                    if not member.startswith(name + '/') or '..' in member:
                        raise RuntimeError(f'unexpected file in {zip_name}: {member}')
                zf.extractall(tmp)
            target = models_dir / name
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(Path(tmp) / name), str(target))
    return ok and not [n for n in names if not installed(models_dir, n)]
