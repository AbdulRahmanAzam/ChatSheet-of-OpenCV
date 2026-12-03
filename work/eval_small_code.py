"""Run the code of each `ask` answer for small code requests (work/eval/small_code_sweep.txt).

    python work/eval_small_code.py <images_dir> <out_dir>
For every request: ask.answer -> first ```python block -> run headless (MPLBACKEND=Agg, CVASSIST_HEADLESS=1)
with the listed inputs as argv, 120 s limit. Prints route, exit code and the last output line.
"_calib" as input = a folder with the left*.jpg checkerboard images.
"""
from pathlib import Path
import os, re, shutil, subprocess, sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ask  # noqa: E402


def main(argv):
    images, out = Path(argv[0]).resolve(), Path(argv[1]).resolve()
    rows = [l.split('|', 1) for l in (HERE / 'eval' / (sys.argv[3] if len(sys.argv) > 3 else 'small_code_sweep.txt')).read_text(encoding='utf-8').splitlines()
            if l.strip() and not l.startswith('#')]
    calib = out / '_calib'
    calib.mkdir(parents=True, exist_ok=True)
    for f in images.glob('left*.jpg'):
        shutil.copy(f, calib / f.name)
    ok = 0
    for i, (inputs, q) in enumerate(rows, 1):
        q = q.strip()
        kind, rec = ask.route(q)
        text = ask.answer(q)
        m = re.search(r'```python\n(.*?)```', text, re.S)
        d = out / f'{i:02d}'
        d.mkdir(parents=True, exist_ok=True)
        (d / 'answer.md').write_text(text, encoding='utf-8')
        label = f"{kind}:{rec['id']}" if kind else 'general'
        if not m:
            print(f'{i:02d} NOCODE {label:28s} | {q}')
            continue
        (d / 'solution.py').write_text(m.group(1), encoding='utf-8')
        args = []
        for a in inputs.strip().split(','):
            a = a.strip()
            if a == 'none' or not a:
                continue
            args.append(str(calib) if a == '_calib' else str(images / a))
        env = dict(os.environ, MPLBACKEND='Agg', CVASSIST_HEADLESS='1', PYTHONIOENCODING='utf-8')
        try:
            r = subprocess.run([sys.executable, 'solution.py', *args], cwd=d, env=env, capture_output=True, text=True,
                               encoding='utf-8', errors='replace', timeout=120)
            code, tail = r.returncode, (r.stdout.strip().splitlines() or [''])[-1][:70]
            if code:
                tail = (r.stderr.strip().splitlines() or [''])[-1][:110]
        except subprocess.TimeoutExpired:
            code, tail = 'TIMEOUT', ''
        ok += code == 0
        print(f"{i:02d} {'ok ' if code == 0 else 'ERR'} {label:28s} | {q[:55]:55s} | {tail}", flush=True)
    print(f'{ok}/{len(rows)} ran without errors')


if __name__ == '__main__':
    main(sys.argv[1:])
