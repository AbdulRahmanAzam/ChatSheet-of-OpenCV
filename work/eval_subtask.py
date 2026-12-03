"""Measure routing of small single-operation requests (work/eval/subtask_dev.txt or subtask_holdout.txt).

Each line: expected | query. expected = recipe id, lab task id, or 'planner'/'manual' (= no recipe, no lab task).
    python work/eval_subtask.py [file] [--explain]
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ask  # noqa: E402


def main(argv):
    explain = '--explain' in argv
    args = [a for a in argv if not a.startswith('--')]
    path = Path(args[0]) if args else HERE / 'eval' / 'subtask_dev.txt'
    rows = [l.split('|', 1) for l in path.read_text(encoding='utf-8').splitlines() if l.strip() and not l.startswith('#')]
    right = 0
    for exp, q in rows:
        exp, q = exp.strip(), q.strip()
        kind, rec, why = ask.route(q, explain=True)
        got = rec['id'] if rec else 'fallback'
        ok = got.lower() == exp.lower() or (exp in ('planner', 'manual') and got == 'fallback')
        right += ok
        if not ok or explain:
            print(f"{'ok ' if ok else 'BAD'} {exp:18s} got {got:18s} | {q[:70]}  {why if not ok or explain else ''}")
    print(f'{right}/{len(rows)} right ({100 * right / max(len(rows), 1):.0f}%)')


if __name__ == '__main__':
    main(sys.argv[1:])
