"""Score `ask` on the frozen manual hold-out (work/eval/manual_holdout.txt).

A theory answer passes if the expected phrase is in its first 900 characters (the answer line and the manual
excerpt, not anywhere in a long dump). A code request passes if the expected call is in the code it returns.

    python work/eval_manual.py            # score, list failures
    python work/eval_manual.py --file=manual_holdout2.txt   # the second hold-out
    python work/eval_manual.py --min=0.9  # exit 1 below this accuracy (used by build_all.py)
"""
from pathlib import Path
import re, sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ask  # noqa: E402

CODE_Q = re.compile(r'^\s*(write|show|load)\b', re.I)


def cases(name='manual_holdout.txt'):
    for line in (HERE / 'eval' / name).read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.startswith('#'):
            q, _, pat = line.rpartition(' | ')
            yield q.strip(), pat.strip()


def scored_part(q, text):
    if CODE_Q.match(q):
        return '\n'.join(re.findall(r'```python\n(.*?)```', text, re.S))
    body = text.split('\n', 1)[1] if text.startswith('# ') else text
    return body[:900]


def main(argv):
    minimum = next((float(a.split('=', 1)[1]) for a in argv if a.startswith('--min=')), None)
    ok, fails = 0, []
    name = next((a.split('=', 1)[1] for a in argv if a.startswith('--file=')), 'manual_holdout.txt')
    all_cases = list(cases(name))
    for q, pat in all_cases:
        text = ask.answer(q)
        if re.search(pat, scored_part(q, text), re.I):
            ok += 1
        else:
            fails.append((q, pat, scored_part(q, text)[:300].replace('\n', ' ')))
    for q, pat, got in fails:
        print(f'FAIL  {q}\n      want /{pat}/\n      got  {got}\n')
    acc = ok / len(all_cases)
    print(f'{name}: {ok}/{len(all_cases)} = {acc:.1%}')
    if minimum is not None and acc < minimum:
        sys.exit(1)


if __name__ == '__main__':
    main(sys.argv[1:])
