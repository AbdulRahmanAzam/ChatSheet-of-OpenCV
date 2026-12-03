"""False follow-ups: standalone questions asked one after another in ONE session must stay 'new'.

    python work/eval_standalone.py            (dev files: concept_dev, subtask_dev, small_code_sweep, plan_dev)

The previous turn is made editable (lab code kept) so the 'code' rule is tested at its most eager. Some of these
questions really do read like follow-ups ("make it grayscale"); those are listed for inspection.
"""
import os, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ['CVASSIST_SESSION'] = str(Path(tempfile.gettempdir()) / 'cvassist_eval_standalone.json')
import session  # noqa: E402

FILES = {'concept_dev.txt': lambda l: l.split('|')[0], 'subtask_dev.txt': lambda l: l.split('|', 1)[1],
         'small_code_sweep.txt': lambda l: l.split('|', 1)[1], 'plan_dev.txt': lambda l: l.split('|', 1)[1]}


def main(argv):
    files = FILES if not argv else {a: FILES.get(a, lambda l: l.split('|')[-1]) for a in argv}
    total = bad = 0
    for name, get in files.items():
        qs = [get(l).strip() for l in (HERE / 'eval' / name).read_text(encoding='utf-8').splitlines()
              if l.strip() and not l.startswith('#') and '|' in l]
        s = session.new()
        prev_q = None
        n_bad = 0
        for q in qs:
            if prev_q:
                typ, resolved, _ = session.resolve(q, s)
                if typ != 'new':
                    n_bad += 1
                    print(f'  [{name}] {typ:5s} {q[:70]!r} -> {resolved[:70]!r}')
            session.add(s, 'ask', q, q, 'lab', '', code='x = 1', subj=None)
            prev_q = q
        total += len(qs) - 1
        bad += n_bad
        print(f'{name}: {n_bad}/{len(qs) - 1} standalone questions taken as follow-ups')
    print(f'\nall: {bad}/{total} false follow-ups ({100 * bad / max(total, 1):.1f}%)')


if __name__ == '__main__':
    main(sys.argv[1:])
