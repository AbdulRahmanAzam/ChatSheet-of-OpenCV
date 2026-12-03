"""Recognise a question as one of the course's lab tasks and give its complete, tested solution.

    match(q, scorer)  -> record of records/lab_solutions.jsonl, or None
    answer(rec, q)    -> Markdown answer: what was recognised, approach, written answers, full script

A question matches by an explicit reference ("lab 5 task 7", "L05-T07", "lab 7 q1e") or by its wording:
word overlap picks candidates, the cross-encoder (scorer) decides. Thresholds were set on the exact task
texts and the concept hold-outs (work/eval), and are measured on work/eval/lab_task_paraphrases.txt.
"""
from pathlib import Path
from collections import Counter
import json, math, re, sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cvpaths import KB  # noqa: E402

_RECS = None
STOP = set('a an the of to in on and or for with by from is are be this that it its your you we i my me as at '
           'using use used into then than so do does can will should must each every any some all one two three '
           'image images photo picture task lab write code program script show make'.split())
ID_RE = re.compile(r'\bL\s*0?(\d{1,2})\s*[-_ ]\s*(T|Q)\s*0?(\d{1,2})\s*([a-e])?\b', re.I)
REF_RE = re.compile(r'\blab\s*0?(\d{1,2})\b[\s,:-]*(?:task|t|q|question|part|exercise)\s*0?(\d{1,2})\s*\(?([a-e])?\)?',
                    re.I)
CE_MIN = 2.0       # cross-encoder score the best task text needs (dev: exact texts vs concept questions)
LEX_MIN = 0.12     # and at least this much word overlap (cosine of IDF-weighted words)
MARGIN = 0.5       # the best must beat the second best by this much, else the wording is ambiguous


def records():
    global _RECS
    if _RECS is None:
        path = KB / 'records' / 'lab_solutions.jsonl'
        _RECS = ([json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
                 if path.exists() else [])
    return _RECS


def by_id(tid):
    return next((r for r in records() if r['id'].lower() == tid.lower()), None)


def _ref(q):
    m = ID_RE.search(q)
    if m:
        lab, kind, num, part = int(m.group(1)), m.group(2).upper(), int(m.group(3)), (m.group(4) or '')
    else:
        m = REF_RE.search(q)
        if not m:
            return None
        lab, num, part = int(m.group(1)), int(m.group(2)), (m.group(3) or '')
        kind = None
    for k in ([kind] if kind else ['T', 'Q']):
        tid = f'L{lab:02d}-{k}{num:02d}' if k == 'T' else f'L{lab:02d}-Q{num}{part.lower()}'
        rec = by_id(tid) or (by_id(tid + 'a') if k == 'Q' and not part else None)
        if rec:
            return rec
    return None


def _words(text):
    out = []
    text = text.lower()
    # hyphenated / spaced names written as one word by students: "K-Means" = "kmeans", "R-CNN" = "rcnn"
    text = re.sub(r'\b([a-z])[- ](means|cnn|nn)\b', r'\1\2', text)
    for w in re.findall(r'[a-z0-9]+', text):
        if w in STOP or len(w) < 2:
            continue
        for suf in ('ing', 'es', 's', 'ed'):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                w = w[:-len(suf)]
                break
        out.append(w)
    return out


_IDF = None


def _vec(text):
    global _IDF
    if _IDF is None:
        docs = [set(_words(r['title'] + ' ' + r['task'])) for r in records()]
        df = Counter(w for d in docs for w in d)
        _IDF = {w: math.log((len(docs) + 1) / (c + 0.5)) for w, c in df.items()}
    c = Counter(_words(text))
    v = {w: (1 + math.log(n)) * _IDF.get(w, math.log(len(records()) + 1)) for w, n in c.items()}
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {w: x / norm for w, x in v.items()}


def _cos(a, b):
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def candidates(q, k=5):
    qv = _vec(q)
    scored = sorted(((_cos(qv, _vec(r['title'] + ' ' + r['task'])), r) for r in records()),
                    key=lambda t: -t[0])
    return scored[:k]


def match(q, scorer=None, explain=False):
    """The lab task this question asks for, or None. scorer(question, passages) -> list of floats."""
    if not records():
        return None
    rec = _ref(q)
    if rec:
        return (rec, 'reference') if explain else rec
    cands = [(lex, r) for lex, r in candidates(q) if lex >= LEX_MIN]
    if not cands or scorer is None:
        return (None, 'no candidate') if explain else None
    ce = scorer(q, [r['title'] + '. ' + r['task'][:700] for _, r in cands])
    ranked = sorted(((c + 2.0 * lex, c, r) for (lex, r), c in zip(cands, ce)), key=lambda t: -t[0])
    best = ranked[0]
    ok = best[1] >= CE_MIN and (len(ranked) == 1 or best[0] - ranked[1][0] >= MARGIN)
    if explain:
        return (best[2] if ok else None, [(round(s, 2), round(c, 2), r['id']) for s, c, r in ranked[:3]])
    return best[2] if ok else None


def _doc_sections(doc):
    """Split the docstring into its first line, the Run block (the Run: line plus its indented
    continuation lines: more run forms, pip install lines) and the rest."""
    lines = doc.strip().splitlines()
    title = lines[0].strip() if lines else ''
    rest, run, i = [], [], 1
    while i < len(lines):
        m = re.match(r'^\s*Run:\s*(.*)$', lines[i])
        if m and not run:
            run.append(m.group(1).strip())
            i += 1
            while i < len(lines) and lines[i].startswith(' ') and lines[i].strip():
                run.append(lines[i].strip())
                i += 1
            continue
        rest.append(lines[i])
        i += 1
    return title, run, '\n'.join(rest).strip()


def _md_body(body):
    """Docstring prose -> Markdown: 'Approach:' / 'Answers:' / 'Observations:' become headings."""
    out = []
    for line in body.splitlines():
        m = re.match(r'^\s*(Approach|Answers|Observations|Notes?|Requirements|Install)\s*:\s*(.*)$', line)
        if m:
            out += ['', f'## {m.group(1)}', '']
            if m.group(2).strip():
                out.append(m.group(2).strip())
        else:
            out.append(line)
    return '\n'.join(out).strip()


def answer(rec, q=''):
    title, run, body = _doc_sections(rec['doc'])
    lab = rec['id']
    out = [f"# {title or rec['title']}", '',
           f"**Recognised as lab task {lab}** (Lab {rec['lab']:02d}). This is the complete, tested solution. "
           f"If you meant a different task, add more of its wording, or ask `cvassist lab` for the list.", '',
           '> ' + rec['task'].replace('\n', '\n> '), '']
    if body:
        out += [_md_body(body), '']
    out += ['## Code', '', f"Save as `{rec['file']}` (or: `cvassist lab {lab} --save`)" + (', then run:' if run else '.'), '']
    if run:
        out += ['```', *run, '```', '']
    out += ['```python', rec['code'].rstrip(), '```', '']
    return '\n'.join(out)


def listing():
    out = ['# Lab tasks with complete solutions', '', 'Show one: `cvassist lab L05-T03` (or `cvassist lab 5 3`); '
           'save its script: add `--save`.', '']
    lab = None
    for r in records():
        if r['lab'] != lab:
            lab = r['lab']
            out += ['', f'## Lab {lab:02d}', '']
        out.append(f"- `{r['id']}` {r['title']}")
    return '\n'.join(out) + '\n'
