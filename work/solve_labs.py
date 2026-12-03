"""Solve every lab task from scratch with cvassist, the way a student would, and run the code it gives.

For each task in work/eval/lab_tasks.txt:
  1. `cvassist ask "<task>"`                    -> answer.md
  2. `cvassist plan "<task>" --script solution.py` -> plan.md + solution.py (when the task wants code)
  3. run solution.py on the task's own test image(s) (headless: matplotlib Agg, no windows), 120 s limit
  4. record exit code, printed report, saved files -> report.json

    python work/solve_labs.py <images_dir> <out_dir> [task-id-prefix ...]

Grading (is the answer right?) is done by a person looking at answer.md and the saved images; this script
only makes the runs repeatable.
"""
from pathlib import Path
import json, os, re, subprocess, sys, time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY = sys.executable


def tasks():
    text = (HERE / 'eval' / 'lab_tasks.txt').read_text(encoding='utf-8')
    for m in re.finditer(r'^### (\S+) \| (\S+)\n(.*?)(?=^### |\Z)', text, re.S | re.M):
        yield m.group(1), m.group(2), m.group(3).strip()


def cvassist(args, cwd, timeout=600):
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONPATH=str(ROOT), MPLBACKEND='Agg')
    r = subprocess.run([PY, '-m', 'cvassist', *args], cwd=cwd, env=env, capture_output=True, text=True,
                       encoding='utf-8', errors='replace', timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def run_script(script, inputs, images, cwd):
    args = [str(images / f.replace('video:', '')) for f in inputs.split(',')] if inputs != 'none' else []
    env = dict(os.environ, PYTHONIOENCODING='utf-8', MPLBACKEND='Agg', CVASSIST_HEADLESS='1')
    t = time.time()
    try:
        r = subprocess.run([PY, str(script), *args], cwd=cwd, env=env, capture_output=True, text=True,
                           encoding='utf-8', errors='replace', timeout=120)
        return dict(exit=r.returncode, seconds=round(time.time() - t, 1), stdout=r.stdout[-3000:],
                    stderr=r.stderr[-2000:])
    except subprocess.TimeoutExpired:
        return dict(exit='timeout', seconds=120)


def main(argv):
    images, out = Path(argv[0]).resolve(), Path(argv[1]).resolve()
    only = argv[2:]
    summary = []
    for tid, inputs, text in tasks():
        if only and not any(tid.startswith(p) for p in only):
            continue
        d = out / tid
        d.mkdir(parents=True, exist_ok=True)
        for old in d.iterdir():
            if old.is_file():
                old.unlink()
        rec = dict(id=tid, inputs=inputs)
        code, ans, err = cvassist(['ask', text, '--out', str(d / 'answer.md')], d)
        rec['ask_exit'] = code
        if code:
            rec['ask_error'] = err[-1500:]
        code, _, err = cvassist(['plan', text, '--out', str(d / 'plan.md'), '--script', str(d / 'solution.py')], d)
        rec['plan_exit'] = code
        if code:
            rec['plan_error'] = err[-1500:]
        if (d / 'solution.py').exists():
            rec['run'] = run_script(d / 'solution.py', inputs, images, d)
        rec['files'] = sorted(p.name for p in d.iterdir() if p.suffix in ('.png', '.jpg', '.csv', '.npz', '.yml', '.mp4', '.avi', '.txt'))
        (d / 'report.json').write_text(json.dumps(rec, indent=2), encoding='utf-8')
        run = rec.get('run', {})
        line = f"{tid:9} ask={rec['ask_exit']} plan={rec['plan_exit']} run={run.get('exit', '-')} files={len(rec['files'])}"
        print(line, flush=True)
        summary.append(rec)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1:])
