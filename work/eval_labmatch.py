"""Measure the lab-task matcher (labtasks.match).

    python work/eval_labmatch.py            # dev set: task titles / first sentences (must match their own task)
                                            #          + concept_dev and plan_dev questions (must NOT match)
    python work/eval_labmatch.py --holdout  # work/eval/lab_task_paraphrases.txt (frozen; measure only, never tune on it)
    python work/eval_labmatch.py --sweep    # dev set: try threshold combinations

Wrong-task and false-positive answers are the costly errors (a student gets a full script for a task they did
not ask about), so the target is 0 of those; a miss only falls back to the normal ask/plan answer.
"""
from pathlib import Path
import re, sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labtasks  # noqa: E402
import ask  # noqa: E402

EV = HERE / 'eval'


def dev_items():
    items = []
    for r in labtasks.records():
        task = r['task']
        first = re.split(r'(?<=[.!?])\s', task, 1)[0]
        rest = task[len(first):].strip()
        items.append((r['id'], first))                                    # the task's title / first sentence
        if rest:
            items.append((r['id'], rest[:300]))                           # its description without the title
    for line in (EV / 'concept_dev.txt').read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.startswith('#'):
            items.append(('none', line.split('|')[0].strip()))
    return items


def holdout_items():
    out = []
    for line in (EV / 'lab_task_paraphrases.txt').read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.startswith('#') and '|' in line:
            exp, q = line.split('|', 1)
            out.append((exp.strip(), q.strip()))
    return out


def raw(items, scorer):
    """Per item: expected id, query, reference hit, and the ranked (combined, ce, id) candidates."""
    rows = []
    for exp, q in items:
        ref = labtasks._ref(q)
        if ref:
            rows.append((exp, q, ref['id'], []))
            continue
        cands = [(lex, r) for lex, r in labtasks.candidates(q) if lex >= 0.05]
        ranked = []
        if cands:
            ce = scorer(q, [r['title'] + '. ' + r['task'][:700] for _, r in cands])
            ranked = sorted(((float(c) + 2.0 * lex, float(c), lex, r['id']) for (lex, r), c in zip(cands, ce)),
                            key=lambda t: -t[0])
        rows.append((exp, q, None, ranked))
    return rows


def decide(row, ce_min, lex_min, margin):
    exp, q, ref, ranked = row
    if ref:
        return ref
    if ask.is_conceptual(q):                  # same gate as ask.lab_task
        return 'none'
    ranked = [t for t in ranked if t[2] >= lex_min]
    if not ranked:
        return 'none'
    best = ranked[0]
    ok = best[1] >= ce_min and (len(ranked) == 1 or best[0] - ranked[1][0] >= margin)
    return best[3] if ok else 'none'


def score(rows, ce_min, lex_min, margin, show=False):
    right = wrong = fp = miss = 0
    for row in rows:
        got = decide(row, ce_min, lex_min, margin)
        exp = row[0]
        if got == exp:
            right += 1
            continue
        if exp == 'none':
            fp += 1
        elif got == 'none':
            miss += 1
        else:
            wrong += 1
        if show:
            print(f'  expected {exp:8s} got {got:8s} | {row[1][:90]}  {[(round(a, 1), round(b, 1), round(c, 2), d) for a, b, c, d in row[3][:2]]}')
    return right, wrong, fp, miss


def main():
    rr = ask.reranker()
    if rr is None:
        sys.exit('re-ranker model missing: run cvassist setup')
    hold = '--holdout' in sys.argv
    items = holdout_items() if hold else dev_items()
    rows = raw(items, rr.scores)
    if '--sweep' in sys.argv:
        res = []
        for ce in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
            for lx in (0.08, 0.12, 0.16, 0.2):
                for mg in (0.0, 0.5, 1.0, 2.0):
                    r, w, f, m = score(rows, ce, lx, mg)
                    res.append((w + f, m, ce, lx, mg, r))
        for e, m, ce, lx, mg, r in sorted(res)[:15]:
            print(f'CE_MIN {ce:3.1f} LEX_MIN {lx:.2f} MARGIN {mg:3.1f}: right {r} wrong+fp {e} missed {m}')
        return
    r, w, f, m = score(rows, labtasks.CE_MIN, labtasks.LEX_MIN, labtasks.MARGIN, show=True)
    n = len(rows)
    print(f"{'hold-out' if hold else 'dev'}: {n} queries  right {r} ({100 * r / n:.0f}%)  wrong task {w}  "
          f"false positive {f}  missed {m}")


if __name__ == '__main__':
    main()
