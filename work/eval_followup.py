"""Score follow-up handling on a conversation file (work/eval/followup_dev.txt by default).

    python work/eval_followup.py                 (dev)
    python work/eval_followup.py --holdout       (frozen hold-out: run once)
    python work/eval_followup.py --classify-only (no answers, only the follow-up type)

For each block the "T:" turns are answered with ask (and recorded in a temporary session), then the "F:" follow-up
is classified and, for style/topic/new, answered; it passes if the type is right and the answer contains one of
the expected words.
"""
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ['CVASSIST_SESSION'] = str(Path(tempfile.gettempdir()) / 'cvassist_eval_session.json')
import session  # noqa: E402


def blocks(path):
    out, cur = [], []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.startswith('#'):
            continue
        if not line.strip():
            if cur:
                out.append(cur)
            cur = []
            continue
        cur.append(line)
    if cur:
        out.append(cur)
    return out


def main(argv):
    holdout = '--holdout' in argv
    classify_only = '--classify-only' in argv
    f = HERE / 'eval' / ('followup_holdout.txt' if holdout else 'followup_dev.txt')
    import ask
    ok_type = ok_ans = n = 0
    for b in blocks(f):
        s = session.new()
        for line in b:
            if line.startswith('T:'):
                q = line[2:].strip()
                text = '' if classify_only else ask.answer(q)
                kind, rec = ask.route(q)
                session.add(s, 'ask', q, q, kind or ('theory' if ask.is_conceptual(q) else 'task'), text,
                            subj=(rec['title'] if rec else None))
                if classify_only and (kind in ('lab', 'recipe')):     # editable code without answering
                    s['turns'][-1]['code'] = rec['code'][:2000]
        fq, want, words = [x.strip() for x in b[-1][2:].split('|')]
        typ, resolved, _ = session.resolve(fq, s)
        n += 1
        good_type = typ == want
        good_ans = True
        if not classify_only and typ != 'code' and words != '-':
            text = ask.answer(resolved).lower()
            good_ans = any(w.strip().lower() in text for w in words.split(','))
        ok_type += good_type
        ok_ans += good_type and good_ans
        mark = 'PASS' if good_type and good_ans else 'fail'
        print(f"{mark}  {typ:5s} (want {want:5s}) {fq[:55]:55s} -> {resolved[:80]}"
              + ('' if good_ans else '   [answer lacks: ' + words + ']'))
    print(f'\n{f.name}: type right {ok_type}/{n}, type right and answer on topic {ok_ans}/{n}')


if __name__ == '__main__':
    main(sys.argv[1:])
