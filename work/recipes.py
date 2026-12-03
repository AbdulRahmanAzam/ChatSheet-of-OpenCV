"""Focused, tested scripts for single operations ("run YOLOv3 on an image", "calibrate a camera").

Lab tasks (labtasks.py) are whole assignments; a recipe is one step of one. The scripts live in
outputs/cv_knowledge_base/recipes/<id>.py. Docstring layout:
    first line   title
    Asks:        phrases people use for it, separated by ';' (used for matching only)
    Run:         how to run it
    rest         how it works

    match(q, scorer, explain=False) -> (record, score) or None
    answer(rec, q)                  -> Markdown answer with the full script
"""
from pathlib import Path
from collections import Counter
import ast, math, re, sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cvpaths import KB  # noqa: E402
import labtasks  # noqa: E402

CE_MIN = 1.0       # cross-encoder score the best recipe needs
LEX_MIN = 0.15     # word overlap with the title + asks
LEX_STRONG, CE_SOFT = 0.4, -1.0   # strong word overlap lets a weaker cross-encoder score through (paraphrases)
_RECS = None
_IDF = None


def _parse(path):
    code = path.read_text(encoding='utf-8')
    doc = ast.get_docstring(ast.parse(code)) or ''
    lines = doc.splitlines()
    title = lines[0].strip() if lines else path.stem
    asks, run, body = [], '', []
    for line in lines[1:]:
        s = line.strip()
        if s.startswith('Asks:'):
            asks = [a.strip() for a in s[5:].split(';') if a.strip()]
        elif s.startswith('Run:'):
            run = s[4:].strip()
        else:
            body.append(line)
    return {'id': path.stem, 'title': title, 'asks': asks, 'run': run,
            'about': '\n'.join(body).strip(), 'code': code}


def records():
    global _RECS
    if _RECS is None:
        src = KB / 'recipes'
        _RECS = [_parse(p) for p in sorted(src.glob('*.py'))] if src.is_dir() else []
    return _RECS


def by_id(rid):
    return next((r for r in records() if r['id'] == rid), None)


def _text(r):
    return r['title'] + '. ' + '; '.join(r['asks'])


def _vec(text):
    global _IDF
    if _IDF is None:
        docs = [set(labtasks._words(_text(r))) for r in records()]
        df = Counter(w for d in docs for w in d)
        _IDF = {w: math.log((len(docs) + 1) / (c + 0.5)) for w, c in df.items()}
    c = Counter(labtasks._words(text))
    v = {w: (1 + math.log(n)) * _IDF.get(w, 0.0) for w, n in c.items()}      # unknown words carry no weight
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {w: x / norm for w, x in v.items()}


def candidates(q, k=5):
    qv = _vec(q)
    scored = sorted(((sum(x * _vec(_text(r)).get(w, 0.0) for w, x in qv.items()), r) for r in records()),
                    key=lambda t: -t[0])
    return [(lex, r) for lex, r in scored[:k] if lex >= LEX_MIN]


def match(q, scorer=None, explain=False):
    """Best recipe and its combined score (cross-encoder + 2 x word overlap), or None."""
    cands = candidates(q)
    if not cands:
        return (None, 'no candidate') if explain else None
    if scorer is None:
        lex, r = cands[0]
        return ((r, 2 * lex), 'lexical only') if explain else (r, 2 * lex)
    # score against the title and against each ask phrase; keep the best phrase per recipe
    passages, owner = [], []
    for lex, r in cands:
        for p in [r['title']] + r['asks']:
            passages.append(p)
            owner.append((lex, r))
    ce = scorer(q, passages)
    best = {}
    for (lex, r), c in zip(owner, ce):
        if r['id'] not in best or c > best[r['id']][1]:
            best[r['id']] = (lex, c, r)
    ranked = sorted(((c + 2.0 * lex, c, r) for lex, c, r in best.values()), key=lambda t: -t[0])
    top = ranked[0]
    lex_top = next(l for l, r in cands if r['id'] == top[2]['id'])
    ok = top[1] >= CE_MIN or (lex_top >= LEX_STRONG and top[1] >= CE_SOFT)
    res = (top[2], top[0]) if ok else None
    if explain:
        return res, [(round(s, 2), round(c, 2), r['id']) for s, c, r in ranked[:3]]
    return res


def adapt(rec, q):
    """The recipe's code with its defaults set from the question ("keep the blue objects", "k = 6")."""
    code, q = rec['code'], q.lower()
    if rec['id'] == 'hsv_mask':
        m = re.search(r'\b(red|orange|yellow|green|blue)\b', q)
        if m:
            code = code.replace("else 'red').lower()", f"else '{m.group(1)}').lower()")
    elif rec['id'] == 'kmeans':
        m = re.search(r'\bk\s*=\s*(\d+)|\b(\d+)\s*(?:colou?rs|clusters|segments)\b', q)
        if m:
            code = code.replace('else 4\n', f'else {m.group(1) or m.group(2)}\n')
    elif rec['id'] == 'video_frames':
        m = re.search(r'\bevery\s+(\d+)(?:st|nd|rd|th)?\s+frame', q)
        if m:
            code = code.replace('else 10\n', f'else {m.group(1)}\n')
    return code


def answer(rec, q=''):
    code = adapt(rec, q)
    out = [f"# {rec['title']}", '']
    if q.strip():
        out += ['> ' + q.strip().replace('\n', '\n> '), '']
    if rec['about']:
        out += [rec['about'], '']
    out += [f"Save as `{rec['id']}.py` (or: `cvassist recipe {rec['id']} --save`), then run:", '', '```',
            rec['run'] or f"python {rec['id']}.py", '```', '', '```python', code.rstrip(), '```', '']
    return '\n'.join(out)


def listing():
    return '\n'.join(f"{r['id']:20s} {r['title']}" for r in records())
