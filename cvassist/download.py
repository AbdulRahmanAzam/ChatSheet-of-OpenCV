"""Download the model files cvassist needs into the user cache folder.

Models are fetched one at a time, smallest first, so a slow connection that cannot finish the big code model
still gets the small ones. Each model is independent: a failed or interrupted download does not affect the
others. Partial downloads are kept as *.part files and resumed on the next attempt.
"""
from pathlib import Path
from typing import NamedTuple
import hashlib, shutil, subprocess, sys, tempfile, time, urllib.error, urllib.request, zipfile

RELEASE_URL = 'https://github.com/AbdulRahmanAzam/ChatSheet-of-OpenCV/releases/download/models-v1/'
QWEN_URL = ('https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/'
            'qwen2.5-coder-1.5b-instruct-q4_k_m.gguf')



class Model(NamedTuple):
    url: str
    size: int            # bytes
    sha256: str
    kind: str            # 'zip' or 'file'
    installed: str       # file that proves the model is installed
    label: str


# name -> Model(url, size in bytes, sha256, kind, file that proves it is installed, label)
#   kind 'zip':  a zip holding <name>/..., unpacked into <models>/<name>/
#   kind 'file': a single file saved as <models>/<name>/<installed>
MODELS = {
    'ms-marco-MiniLM-L-6-v2': Model(
        url=RELEASE_URL + 'ms-marco-MiniLM-L-6-v2.zip', size=16244121,
        sha256='377b2395e1c723e3b36746090ad0a266f92115c376f8ef09baba1f242f0b7ce8',
        kind='zip', installed='model_quantized.onnx', label='answer re-ranker (ask)'),
    'nli-deberta-v3-base': Model(
        url=RELEASE_URL + 'nli-deberta-v3-base.zip', size=196831506,
        sha256='8d30d327b8d900ae6670063fea6a498ad595dd71448754e7ac5437f630de2ed9',
        kind='zip', installed='model_quint8_avx2.onnx', label='MCQ reader (mcq)'),
    'qwen2.5-coder': Model(
        url=QWEN_URL, size=1117320768,
        sha256='cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046',
        kind='file', installed='qwen2.5-coder-1.5b-instruct-q4_k_m.gguf', label='code model (code)'),
}
ORDER = sorted(MODELS, key=lambda n: MODELS[n].size)        # smallest first
RETRIES = 4

# The code command also needs the llama.cpp runtime. PyPI has no Windows wheel for it, so it is installed from
# the project's prebuilt CPU wheel index (no C++ compiler needed). Pinned: the 0.3.38 Windows wheel crashes with
# "illegal instruction" (0xc000001d) on CPUs without newer instruction sets; 0.3.36 is tested.
LLAMA_SPEC = 'llama-cpp-python==0.3.36'
LLAMA_INDEX = 'https://abetlen.github.io/llama-cpp-python/whl/cpu'


def installed(models_dir: Path, name: str) -> bool:
    return (models_dir / name / MODELS[name].installed).is_file()


def missing(models_dir: Path) -> list:
    return [n for n in ORDER if not installed(models_dir, n)]


def _mb(n):
    return f'{n / 1e6:.0f} MB' if n < 1e9 else f'{n / 1e9:.2f} GB'


def _fetch(url: str, part: Path, size: int, label: str) -> None:
    """Download url into part, resuming from what part already holds. Retries with back-off."""
    err: Exception = OSError('no attempt made')
    for attempt in range(1, RETRIES + 1):
        have = part.stat().st_size if part.exists() else 0
        if size and have >= size:
            return
        headers = {'User-Agent': 'cvassist'}
        if have:
            headers['Range'] = f'bytes={have}-'
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if have and r.status != 206:                  # server ignored the range: start again
                    have = 0
                with open(part, 'ab' if have else 'wb') as f:
                    done, last = have, -1
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        pct = int(done * 100 / size) if size else 0
                        if pct != last:
                            print(f'\r  {label}: {done / 1e6:7.1f} / {size / 1e6:.1f} MB ({pct}%)', end='',
                                  file=sys.stderr, flush=True)
                            last = pct
            print(file=sys.stderr)
            if not size or part.stat().st_size >= size:
                return
            raise OSError('connection closed early')
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:                         # range past the end: the file is complete or bad
                return
            err = e
        except OSError as e:
            err = e
        print(f'\n  {label}: interrupted ({err}); kept {part.stat().st_size / 1e6 if part.exists() else 0:.1f} MB'
              + (f', retrying ({attempt}/{RETRIES - 1}) ...' if attempt < RETRIES else ''), file=sys.stderr)
        if attempt < RETRIES:
            time.sleep(min(2 ** attempt, 15))
    raise OSError(err)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download_one(models_dir: Path, name: str, force: bool = False) -> bool:
    """Download, verify and install one model. Returns True if it is installed afterwards. Never raises
    for network problems or Ctrl+C: the partial file is kept for the next attempt."""
    m = MODELS[name]
    if installed(models_dir, name) and not force:
        return True
    models_dir.mkdir(parents=True, exist_ok=True)
    part = models_dir / (name + '.part')
    print(f'Downloading {m.label} ({_mb(m.size)}) ...', file=sys.stderr)
    try:
        _fetch(m.url, part, m.size, m.label)
    except KeyboardInterrupt:
        print(f'\n  {m.label}: stopped. Run  cvassist setup  later to resume.', file=sys.stderr)
        return False
    except OSError as e:
        print(f'  {m.label}: download failed ({e}). Run  cvassist setup  later to resume.', file=sys.stderr)
        return False
    if _sha256(part) != m.sha256:
        part.unlink()
        print(f'  {m.label}: file is corrupt (checksum mismatch), deleted. Run  cvassist setup  again.',
              file=sys.stderr)
        return False
    target = models_dir / name
    if m.kind == 'zip':
        with tempfile.TemporaryDirectory(dir=models_dir) as tmp, zipfile.ZipFile(part) as zf:
            for member in zf.namelist():                      # only plain files inside <name>/
                if not member.startswith(name + '/') or '..' in member:
                    raise RuntimeError(f'unexpected file in {name}.zip: {member}')
            zf.extractall(tmp)
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(Path(tmp) / name), str(target))
        part.unlink()
    else:
        target.mkdir(parents=True, exist_ok=True)
        part.replace(target / m.installed)
    print(f'  {m.label}: installed.', file=sys.stderr)
    return installed(models_dir, name)


def download(models_dir: Path, names=None, force: bool = False) -> bool:
    """Download the given models (default: all), one by one, smallest first. A failure in one does not stop
    the others. Returns True if all requested models are installed."""
    names = [n for n in ORDER if n in (names or MODELS)]
    todo = [n for n in names if force or not installed(models_dir, n)]
    if todo:
        total = sum(MODELS[n].size for n in todo)
        print(f'Model files to download: {", ".join(MODELS[n].label for n in todo)} '
              f'({_mb(total)} in all, one time only) into {models_dir}', file=sys.stderr)
    for n in todo:
        download_one(models_dir, n, force)
    return all(installed(models_dir, n) for n in names)


def llama_installed() -> bool:
    """True if llama-cpp-python imports and its native library starts on this CPU (checked in a child process,
    because a wheel built for newer CPUs fails inside the native code)."""
    code = 'import llama_cpp; llama_cpp.llama_backend_init()'
    try:
        return subprocess.run([sys.executable, '-c', code], capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def install_llama() -> bool:
    """Install the llama.cpp runtime for the code command from prebuilt CPU wheels. Returns True on success."""
    if llama_installed():
        return True
    print(f'Installing the code-model runtime ({LLAMA_SPEC}) ...', file=sys.stderr)
    cmd = [sys.executable, '-m', 'pip', 'install', '--only-binary=llama-cpp-python', LLAMA_SPEC,
           '--extra-index-url', LLAMA_INDEX]
    try:
        ok = subprocess.run(cmd).returncode == 0
    except (OSError, KeyboardInterrupt):
        ok = False
    if not ok:
        print('  Could not install llama-cpp-python (no internet, or no prebuilt wheel for this system). '
              'The code command will not work; everything else does.\n'
              '  Run  cvassist setup  again later, or: pip install llama-cpp-python  (needs a C++ compiler).', file=sys.stderr)
    return ok and llama_installed()
