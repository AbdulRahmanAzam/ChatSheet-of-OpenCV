"""Ask a computer-vision question, get a written answer. Offline, nothing is executed, no image needed.

    python work/ask.py "Why do we blur before Canny edge detection?"
    python work/ask.py "Detect computer screens in a lab using Hough lines and report missing ones"
    python work/ask.py question.txt --out=answer.md        # long question from a file, answer saved to a file
    python work/ask.py "..." --detail                      # task questions: full per-step plan instead of the short form

Two kinds of answer:
  conceptual question (what / why / how does / explain / difference ...)
      -> explanation from the knowledge base, key points from the course manuals with page numbers,
         common mistakes and a short code example
  task question (detect / count / implement / "you are working on ..." ...)
      -> approach, numbered steps with the reason for each, and the complete code (from planner.py)
"""
from pathlib import Path
import ast, re, sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import planner  # noqa: E402
import mcq_answer as M  # noqa: E402

CONCEPT = re.compile(r'^\s*(what|why|how (does|do|is|are|can|would)|explain|define|describe|state|list|mention|'
                     r'what\'s|difference|differentiate|distinguish between|compare (the )?(concept|idea)|when (should|would|do|is)|'
                     r'which|is it|can we|does|do we|name|how (many|much)|who|where)\b', re.I)
TASK = re.compile(r'\b(implement|write (a |the )?(code|program|function|script)|you are (working|tasked|responsible)|'
                  r'your (goal|task)|build a|create a|develop a|apply|detect|count|segment|stitch|recogni[sz]e|'
                  r'isolate|extract|rotate|crop|draw|load|monitor|track|find (all|each|every|the)|enhance|fuse)\b', re.I)

# "how do I ... give me python code" asks for a program, not for theory ("How does Otsu work? with code" stays theory)
CODE_REQUEST = re.compile(r'\b(give|send|show|write) me\b.{0,25}\b(code|program|script)\b|'
                          r'\bhow (do|can) i\b.{0,80}\b(code|program|script|in python|using python)\b', re.I)
ACTION_CLAUSE = re.compile(r'([,;.?]\s*|\band\s+)(show|test|demonstrate|plot|visuali[sz]e|display|draw|compute|calculate|measure)\b'
                           r'(?! (me )?(why|how|what))', re.I)


def is_conceptual(q):
    """Conceptual if it opens like a theory question; a task if it asks for something to be built or done."""
    if ACTION_CLAUSE.search(q):
        return False
    if CONCEPT.search(q) and not (re.search(r'\b(implement|write (a |the )?(code|program|script)|you are working)\b', q, re.I)
                                  or CODE_REQUEST.search(q)):
        return True
    if ACTION_CLAUSE.search(q):          # "... ? show it on an image", "..., test with several values" = a task
        return False
    return not TASK.search(q) and q.strip().endswith('?')


# ---------------------------------------------------------------- conceptual answers
# Same idea, different words: the question says "blur", the manual says "Gaussian smoothing reduces noise".
SYNONYMS = [
    'blur blurring smooth smoothing gaussian denoise noise',
    'threshold thresholding binarize binary mask',
    'edge edges boundary boundaries contour',
    'keypoint keypoints feature features interest point descriptor',
    'match matching correspondence correspondences pair',
    'rotate rotation rotated angle',
    'warp warping transform transformation mapping',
    'segment segmentation partition regions',
    'count counting number how many',
    'float32 float floating type dtype',
    'outlier outliers wrong matches inlier inliers',
    'scale scaling resize size',
    'histogram distribution intensities',
    'color colour hue hsv',
    'gray grayscale grey single channel intensity',
    'lighting light illumination brightness',
]
_SYN = {w: line for line in SYNONYMS for w in line.split()}
REASON = re.compile(r'\b(to (prevent|avoid|reduce|remove|keep|make|get)|because|so that|reduces?|prevents?|removes?|'
                    r'avoids?|otherwise|needs?|requires?|must|purpose|used (to|for))\b', re.I)
TRIVIA = re.compile(r'\b(developed by|invented|proposed by|in (19|20)\d\d)\b', re.I)


def expand(q):
    """Add CV synonyms of the question's words (once each) so paraphrased facts are found."""
    words = re.findall(r'[a-z0-9]+', q.lower())
    extra = {_SYN[w] for w in words if w in _SYN}
    return q + ' ' + ' '.join(extra)


from cvpaths import MODELS as _MODELS  # noqa: E402
RERANKER_DIR = _MODELS / 'ms-marco-MiniLM-L-6-v2'


class Reranker:
    """Question-passage relevance cross-encoder (MiniLM trained on MS MARCO, 8-bit ONNX, ~23 MB, CPU)."""

    def __init__(self, model_dir=RERANKER_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(model_dir / 'tokenizer.json'))
        self.tok.enable_truncation(256)
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(model_dir / 'model_quantized.onnx'), opts, providers=['CPUExecutionProvider'])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def scores(self, question, passages):
        import numpy as np
        enc = self.tok.encode_batch([(question, p) for p in passages])
        feed = {'input_ids': np.array([e.ids for e in enc], np.int64),
                'attention_mask': np.array([e.attention_mask for e in enc], np.int64),
                'token_type_ids': np.array([e.type_ids for e in enc], np.int64)}
        return self.sess.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0][:, 0]


_RERANKER = None
TYPE_WEIGHT = 4.0   # bonus for a fact that matches the question type (why -> reason, difference -> contrast, how -> mechanism)
MECHANISM = re.compile(r'\b(votes?|computes?|compares?|repeats?|assigns?|represents?|maps?|keeps?|splits?|divides?|'
                       r'counts?|accumulat\w*|tries|picks?|by (comparing|computing|voting))\b', re.I)
LEX_WEIGHT = 3.0   # word-match weight next to the cross-encoder score (set on work/eval/concept_dev.txt)


def reranker():
    global _RERANKER
    if _RERANKER is None and RERANKER_DIR.exists():
        _RERANKER = Reranker()
    return _RERANKER


_IDX = {}


def _index(kind):
    if kind not in _IDX:
        if kind == 'topics':
            rows = [(t['id'], ' '.join([t['title'], ' '.join(t['aliases']), t['answer'], t['when_to_use'], t['pitfalls']]))
                    for t in planner.TOPICS.values()]
        else:
            rows = [(f['id'], f['statement'] + ' ' + f['note']) for f in planner.FACTS]
        _IDX[kind] = M.Index(rows)
    return _IDX[kind]


# How the user wants the answer: "in one line", "briefly", "in 5 points", "in detail", "with code", "only code".
STYLE = [
    ('line', re.compile(r'\b(in |answer in )?(one|1|a single|single) (line|sentence)\b|\bone[- ]liner\b', re.I)),
    ('code_only', re.compile(r'\b(only|just) (the )?code\b|\bcode only\b', re.I)),
    ('points', re.compile(r'\bin (\d+|two|three|four|five|six) (points|bullets|bullet points)\b|\bin points\b|\bas (a )?list\b', re.I)),
    ('short', re.compile(r'\b(briefly|in brief|short answer|in short|quick(ly)?|in (two|three|2|3) (lines|sentences))\b', re.I)),
    ('detail', re.compile(r'\b(in detail|detailed|elaborate|explain fully|long answer|step by step)\b', re.I)),
]
WITH_CODE = re.compile(r'\b(with (a |the )?code|code example|show (the )?code|write (the )?code|with (an )?example)\b', re.I)
NUMBERS = {'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6}


def parse_style(q):
    """(style, number of points, wants code, question without the formatting instructions)."""
    style, n, clean = 'normal', 4, q
    for name, pat in STYLE:
        m = pat.search(q)
        if m and style == 'normal':
            style = name
            if name == 'points':
                d = re.search(r'(\d+|two|three|four|five|six) (points|bullets)', m.group(0), re.I)
                n = int(NUMBERS.get(d.group(1).lower(), d.group(1))) if d else 4
        clean = pat.sub('', clean)
    wants_code = bool(WITH_CODE.search(q)) or style == 'code_only'
    clean = WITH_CODE.sub('', clean).strip()
    clean = re.sub(r'[\s,;:-]*\b(answer|explain|tell me|please)\b[\s,.;:!?-]*$', '', clean, flags=re.I)
    clean = re.sub(r'[\s,;:-]+$', '', clean).strip()
    clean = re.sub(r'\?\s*[.?]*$', '?', clean)
    return style, n, wants_code, clean or q


def _words(text):
    return {w for w in M.tokens(text) if '__' not in w}


def similar(a, b, limit=0.5):
    """True if two statements say mostly the same thing (share most of the smaller one's words)."""
    wa, wb = _words(a), _words(b)
    return bool(wa and wb) and len(wa & wb) / min(len(wa), len(wb)) > limit


def retrieve(q, n_facts=8):
    """(topics, ranked distinct facts) for a conceptual question."""
    u = planner.understand(q)
    hinted = set(planner.RECIPES[u['recipe']]['topics']) if u['cues'] else set()
    ti = _index('topics')
    tsim = ti.matrix @ ti.vector(q)
    ranked = sorted(range(len(ti.ids)), key=lambda i: -(tsim[i] + 0.1 * (ti.ids[i] in hinted)))
    topics = [planner.TOPICS[ti.ids[i]] for i in ranked[:2]]
    if tsim[ranked[1]] < 0.6 * tsim[ranked[0]]:
        topics = topics[:1]                                    # second topic only if nearly as relevant
    chosen = {t['id'] for t in topics}
    fi = _index('facts')
    fsim = fi.matrix @ fi.vector(expand(q))
    by_id = {f['id']: f for f in planner.FACTS}
    why = bool(re.match(r'\s*(why|what is the (purpose|reason|role)|what does .* do)', q, re.I))
    trivia_ok = bool(re.search(r'\b(who|when|year|history)\b', q, re.I))

    def fact_score(i):
        f = by_id[fi.ids[i]]
        s = fsim[i] + 0.08 * (f['topic_id'] in chosen | hinted)
        s += 0.06 * (why and bool(REASON.search(f['statement'])))       # "why" wants a reason
        s -= 0.15 * (not trivia_ok and bool(TRIVIA.search(f['statement'])))
        return s
    franked = sorted(range(len(fi.ids)), key=lambda i: -fact_score(i))
    pool = [i for i in franked[:40] if fsim[i] > 0.05]
    rr = reranker()
    if rr and pool:
        # Word search finds candidates; the cross-encoder orders them by how well they answer the question.
        ce = rr.scores(q, [by_id[fi.ids[i]]['statement'] for i in pool])
        # Exact two-word phrases from the question ("ratio test", "distance transform") mark the fact it is about.
        q_pairs = {w for w in M.tokens(q) if '__' in w}
        diff = bool(re.search(r'\b(difference|differ|compare|versus|vs)\b', q, re.I))
        how = bool(re.match(r'\s*(how (does|do|is|are)|explain how)\b', q, re.I))
        bonus = []
        for i in pool:
            st = by_id[fi.ids[i]]['statement']
            b = 1.5 * min(2, len(q_pairs & {w for w in M.tokens(st) if '__' in w}))
            b += LEX_WEIGHT * fsim[i]                                # keep the word-match evidence, not CE alone
            b += TYPE_WEIGHT * (why and bool(REASON.search(st)))              # "why" wants a reason
            b += TYPE_WEIGHT * (diff and bool(re.search(r'\b(while|whereas|versus|unlike)\b|;', st, re.I)))   # a contrast
            b += TYPE_WEIGHT * (how and bool(MECHANISM.search(st)))           # "how does it work" wants the mechanism
            bonus.append(b)
        ce = ce + bonus
        order = sorted(range(len(pool)), key=lambda j: -(ce[j] - 3.0 * (not trivia_ok and bool(TRIVIA.search(by_id[fi.ids[pool[j]]]['statement'])))))
        ranked_facts = [by_id[fi.ids[pool[j]]] for j in order if ce[j] > -6]
    else:
        ranked_facts = [by_id[fi.ids[i]] for i in franked if fsim[i] > 0.12]
    facts = []
    for f in ranked_facts:                                     # drop near-duplicates of better-ranked facts
        if not any(similar(f['statement'], g['statement']) for g in facts):
            facts.append(f)
        if len(facts) == n_facts:
            break
    return topics, facts


# ---------------------------------------------------------------- typed lab manuals (Labs 01-09)
_SECTIONS = None


def sections():
    """Manual sections (records/manual_sections.jsonl, built by build_manuals.py): heading path, text, code."""
    global _SECTIONS
    if _SECTIONS is None:
        import json
        path = planner.KB / 'records' / 'manual_sections.jsonl'
        _SECTIONS = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()] \
            if path.exists() else []
    return _SECTIONS


def _plain(text):
    from build_manuals import clean
    lines = [l for l in text.splitlines() if not re.match(r'\s*(\*?\[(Figure|Output)|\[code block)', l)]
    return clean(' '.join(lines))


def section_ref(s):
    return f"{s['doc']}, § {' > '.join(s['path'][1:]) or s['title']}"


def _section_passage(s, with_code):
    head = f"{s['doc']}: {' > '.join(s['path'][1:]) or s['title']}. "
    body = _plain(s['text'])[:700]
    if with_code and s['code']:
        comments = ' '.join(re.findall(r'#\s*(.+)', '\n'.join(c['code'] for c in s['code'])))[:300]
        calls = ' '.join(sorted(set(re.findall(r'\b([A-Za-z_][\w.]*)\(', '\n'.join(c['code'] for c in s['code'])))))[:300]
        body = (body + ' Code: ' + comments + ' ' + calls).strip()
    return head + body


def find_sections(q, need_code=False, k=3):
    """Best manual sections for a question, [(score, section)], highest first. With need_code only sections that
    hold a code block. Word search (TF-IDF) picks candidates, the cross-encoder orders them."""
    key = 'code_sections' if need_code else 'sections'
    if key not in _IDX:
        rows = [(i, (' '.join(s['path']) + ' ' + s['title'] + ' ') * 2 + _section_passage(s, True))
                for i, s in enumerate(sections()) if s['code'] or not need_code]
        _IDX[key] = M.Index([(str(i), t) for i, t in rows]) if rows else None
    idx = _IDX[key]
    if idx is None:
        return []
    sims = idx.matrix @ idx.vector(expand(q))
    pool = [i for i in sorted(range(len(idx.ids)), key=lambda i: -sims[i])[:12] if sims[i] > 0.02]
    if not pool:
        return []
    secs = [sections()[int(idx.ids[i])] for i in pool]
    rr = reranker()
    if rr:
        ce = rr.scores(q, [_section_passage(s, need_code) for s in secs])
        scored = [(float(ce[j]) + LEX_WEIGHT * float(sims[i]), s) for j, (i, s) in enumerate(zip(pool, secs))]
    else:
        scored = [(10 * float(sims[i]), s) for i, s in zip(pool, secs)]
    scored.sort(key=lambda p: -p[0])
    return scored[:k]


def excerpt(s, limit=900):
    """The section's own words: prose without figure notes and code placeholders, cut at a line boundary."""
    keep = []
    for line in s['text'].splitlines():
        if re.match(r'\s*(\*?\[(Figure|Output)|\[code block)', line) or line.strip() == '---':
            continue
        keep.append(line)
    text = re.sub(r'\n{3,}', '\n\n', '\n'.join(keep)).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    cut = cut[:cut.rfind('\n')] if '\n' in cut[limit // 2:] else cut[:cut.rfind(' ')]
    return cut.rstrip() + f'\n\n… (full section: `cvassist manual "{s["title"]}"`)'


EXTRA_DEPS = {'torch': 'torch torchvision', 'torchvision': 'torchvision', 'ultralytics': 'ultralytics',
              'mediapipe': 'mediapipe', 'tensorflow': 'tensorflow', 'pandas': 'pandas', 'skimage': 'scikit-image',
              'pywt': 'PyWavelets', 'sklearn': 'scikit-learn'}


def manual_code_block(s):
    """All code blocks of a section, verbatim, plus what to pip install that cvassist does not include."""
    out, deps = [], []
    for c in s['code']:
        lang = 'python' if c['lang'] == 'python' else c['lang']
        out += [f'```{lang}', c['code'], '```', '']
        for mod in re.findall(r'^\s*(?:import|from)\s+([A-Za-z_]\w*)', c['code'], re.M):
            if mod in EXTRA_DEPS and EXTRA_DEPS[mod] not in deps:
                deps.append(EXTRA_DEPS[mod])
    if deps:
        out += [f"Needs: `pip install {' '.join(deps)}` (not part of cvassist).", '']
    return out


MANUAL_MIN = 2.0      # cross-encoder + word score a manual section needs before it is shown


def section_markdown(s):
    """A section exactly as written in the manual: heading, text and code blocks in their places."""
    text = s['text']
    for i, c in enumerate(s['code'], 1):
        text = text.replace(f'[code block {i}]', f"```{c['lang']}\n{c['code']}\n```", 1)
    return f"{'#' * min(s['level'], 3)} {s['heading']}\n\n*{section_ref(s)}*\n\n{text}\n"


def manual_lookup(query='', lab=None):
    """cvassist manual: the list of manuals, a whole manual (lab number), or the section that best matches."""
    secs = sections()
    if not secs:
        return 'The typed manuals are not in this knowledge base.\n'
    if lab:
        want = re.compile(rf'\blab\s*0?{re.escape(str(lab))}\b', re.I)
        docs = sorted({s['doc'] for s in secs if want.search(s['doc'])})
        if not docs:
            return f'No manual for lab {lab}. Manuals: ' + ', '.join(sorted({s["doc"] for s in secs})) + '\n'
        files = [planner.KB / next(s['source_file'] for s in secs if s['doc'] == d) for d in docs]
        return '\n\n---\n\n'.join(f.read_text(encoding='utf-8') for f in files)
    if not query.strip():
        out = ['# Lab manuals in the knowledge base', '']
        for doc in sorted({s['doc'] for s in secs}):
            out.append(f'## {doc}')
            out += [f"{'  ' * max(0, min(s['level'], 4) - 2)}- {s['title']}" for s in secs if s['doc'] == doc and s['level'] >= 2]
            out.append('')
        out.append('Show one section:  cvassist manual "camera calibration"     whole manual:  cvassist manual --lab 7')
        return '\n'.join(out) + '\n'
    found = find_sections(query, k=4)
    if not found:
        return 'No matching section. Run  cvassist manual  for the list of sections.\n'
    out = [section_markdown(found[0][1])]
    others = [s for score, s in found[1:] if score > found[0][0] - 6]
    if others:
        out += ['---', 'Also see:'] + [f'- cvassist manual "{s["title"]}"   ({section_ref(s)})' for s in others]
    return '\n'.join(out) + '\n'


PREAMBLE = {
    'image': "image = cv.imread('input.jpg')          # your image\nif image is None:\n    raise FileNotFoundError('input.jpg')",
    'g': 'g = cv.cvtColor(image, cv.COLOR_BGR2GRAY)  # grayscale',
    'gray': 'gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)',
}


def runnable(code):
    """Add the load/grayscale lines a topic snippet assumes, so the snippet runs on its own."""
    import builtins
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    stored = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    stored |= {a.arg for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.Lambda)) for a in n.args.args}
    stored |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    stored |= {a.asname or a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    missing = loaded - stored - set(dir(builtins)) - {'cv', 'np', 'plt', 'math'}
    head = []
    if missing & {'image', 'img', 'g', 'gray'}:
        head.append(PREAMBLE['image'])
        if 'img' in missing:
            head.append('img = image')
    for name in ('g', 'gray'):
        if name in missing:
            head.append(PREAMBLE[name])
    rest = sorted(missing - {'image', 'img', 'g', 'gray'})
    if rest:
        head.append('# define first: ' + ', '.join(rest))
    return '\n'.join(head + ([''] if head else []) + [code.strip()])


def code_block(topic):
    code = (topic.get('setup', '') + '\n' if topic.get('setup') else '') + topic['code']
    return ['```python', 'import cv2 as cv', 'import numpy as np', '', runnable(code), '```']


def conceptual(q):
    style, n_points, wants_code, clean = parse_style(q)
    topics, facts = retrieve(clean)
    cite = lambda f: f"*[{planner.ref_name(f['source_refs'][0])}]*"
    note = lambda f: f" (More precisely: {f['note']})" if f['note'] else ''
    top = facts[0] if facts else None

    if style == 'line':                                       # one sentence, nothing else
        if not top:
            return re.split(r'(?<=[.!?])\s+', topics[0]['answer'])[0] + '\n'
        return f"{top['statement']} {cite(top)}\n"
    if style == 'code_only':
        return '\n'.join(code_block(topics[0])) + '\n' if topics[0].get('code') else 'No code example for this topic.\n'
    if style == 'points':
        lines = [f'# {clean}', ''] + [f"{i}. {f['statement']}{note(f)} {cite(f)}" for i, f in enumerate(facts[:n_points], 1)]
        if wants_code and topics[0].get('code'):
            lines += [''] + code_block(topics[0])
        return '\n'.join(lines) + '\n'

    out = [f'# {clean}', '']
    if top:
        out += [f"**Answer:** {top['statement']}{note(top)} {cite(top)}", '']
    found = find_sections(clean, k=1)
    sec = found[0][1] if found and found[0][0] >= MANUAL_MIN else None
    if sec and style != 'short':
        out += [f'## From the manual: {section_ref(sec)}', '', excerpt(sec), '']
    # The KB topic explanation only when it is about the question (the manual section may be on a lab it lacks).
    rr = reranker()
    if rr and topics:
        t_score = rr.scores(clean, [t['title'] + '. ' + t['answer'] for t in topics])
        topics = [t for t, sc in zip(topics, t_score) if sc > 0 or not sec]
    if style == 'short':
        out += [f"- {f['statement']} {cite(f)}" for f in facts[1:3]]
        if wants_code and sec and sec['code']:
            out += [''] + manual_code_block(sec)
        elif wants_code and topics and topics[0].get('code'):
            out += [''] + code_block(topics[0])
        return '\n'.join(out) + '\n'

    # normal / detail
    for t in (topics if style == 'detail' else topics[:1]):
        out += [f"## Explanation{': ' + t['title'] if style == 'detail' else ''}", '', t['answer'], '']
    rest = facts[1:(8 if style == 'detail' else 4)]
    if rest:
        out += ['## Key points', ''] + [f"- {f['statement']}{note(f)} {cite(f)}" for f in rest] + ['']
    pits = [t['pitfalls'] for t in topics if t.get('pitfalls')]
    if pits:
        shown = pits if style == 'detail' else [' '.join(re.split(r'(?<=[.!?])\s+', pits[0])[:2])]
        out += ['## Common mistakes', ''] + [f'- {p}' for p in shown] + ['']
    show_code = wants_code or style == 'detail' or re.match(r'\s*how (do|to|can|would)', clean, re.I)
    if show_code and sec and sec['code']:
        out += [f"## Code from the manual ({section_ref(sec)})", ''] + manual_code_block(sec)
    elif show_code and topics and topics[0].get('code'):
        out += [f"## Code: {topics[0]['title']}", ''] + code_block(topics[0]) + ['']
    refs = sorted({planner.ref_name(r) for t in topics for r in t['source_refs']} | ({section_ref(sec)} if sec else set()))
    out += ['*Sources: ' + '; '.join(refs) + '*']
    return '\n'.join(out) + '\n'


# ---------------------------------------------------------------- task answers
def manual_code_answer(q, s):
    """A code request the planner has no recipe for, answered with the manual's own code."""
    lead = re.split(r'(?<=[.!?])\s+', _plain(s['text']))
    lead = ' '.join(x for x in lead[:2] if x)
    out = [f"# {s['title']}", '', '> ' + q.strip().replace('\n', '\n> '), '',
           f"**From {section_ref(s)}.** {lead}".rstrip(), '', '## Code (as in the manual)', '']
    out += manual_code_block(s)
    notes = re.findall(r'^\s*\*\((.*)\)\*\s*$', s['text'], re.M)
    if notes:
        out += ['## Notes', ''] + [f'- {n}' for n in notes] + ['']
    return '\n'.join(out)


def task_answer(q, detail=False):
    u = planner.understand(q)
    found = find_sections(q, need_code=True, k=1)
    best = found[0] if found and found[0][0] >= MANUAL_MIN else None
    # The planner only guessed, or fell back to its generic "basic operations" recipe while the manual has a
    # close match: answer with the manual's code.
    only_io = u['recipe'] == 'basics' and set(u['cues']) <= {'load', 'read', 'show', 'display', 'save'}
    if best and (u['via'] != 'cue words' or only_io):
        return manual_code_answer(q, best[1])
    p = planner.build(q)
    if detail:
        return planner.to_markdown(p)
    steps = planner.all_steps(p)
    out = [f'# {p["title"]}', '', '> ' + q.strip().replace('\n', '\n> '), '', '## Approach', '',
           f"Goal: {p['goal']}. Input: {planner.describe_kind(p['kind'])}. Method: {p['title']}.", '']
    limits = planner.RECIPES[p['recipe']].get('limits') or ' '.join(planner.pitfalls(p['topics'])[0])
    out += ['## Steps', '']
    for i, (title, why, *_rest) in enumerate(steps, 1):
        first = re.split(r'(?<=[.!?])\s+', why.strip())[0]
        out.append(f'{i}. **{title}.** {first}')
    out += ['', '## Code', '', '```python', planner.to_script(p).rstrip(), '```', '']
    if limits:
        out += ['## Limitations', '', limits, '']
    if best and best[0] >= MANUAL_MIN + 3:                 # a close match in the manual: show its code as well
        out += [f'## The manual\'s version ({section_ref(best[1])})', ''] + manual_code_block(best[1])
    return '\n'.join(out)


def lab_task(q):
    """The course lab task this question is (record), or None. Uses the re-ranker when it is downloaded."""
    import labtasks
    if is_conceptual(q) and not labtasks._ref(q):     # "how does Otsu choose ..." is theory, not lab task 5.3
        return None
    rr = reranker()
    return labtasks.match(q, rr.scores if rr else None)


RECIPE_EDGE = 0.0     # a recipe wins over a matched lab task when its score is at least this much higher


def route(q, explain=False):
    """('lab', record) for a whole lab task, ('recipe', record) for a single operation, or (None, None).

    An explicit reference ("lab 5 task 7") always means the lab task. Otherwise the best lab task and the
    best recipe compete on the same score (cross-encoder + 2 x word overlap): "detect objects with YOLOv3"
    is the YOLOv3 recipe, the full Lab 09 task text (three detectors compared) is the lab task.
    """
    import labtasks, recipes
    ref = labtasks._ref(q)
    if ref:
        return ('lab', ref, 'reference') if explain else ('lab', ref)
    if is_conceptual(q):
        return (None, None, 'conceptual') if explain else (None, None)
    rr = reranker()
    scorer = rr.scores if rr else None
    lab, info = labtasks.match(q, scorer, explain=True)
    lab_score = info[0][0] if lab is not None and isinstance(info, list) else None
    rec = recipes.match(q, scorer)
    why = {'lab': info, 'recipe': rec and (rec[0]['id'], round(float(rec[1]), 2))}
    if rec and (lab_score is None or rec[1] >= lab_score + RECIPE_EDGE):
        out = ('recipe', rec[0])
        if lab_score is not None and rec[1] - lab_score < CLOSE:
            why['also'] = ('lab', lab)
    elif lab is not None:
        out = ('lab', lab)
        if rec and lab_score - rec[1] < CLOSE:
            why['also'] = ('recipe', rec[0])
    else:
        out = (None, None)
    return out + (why,) if explain else out


CLOSE = 1.5           # the runner-up is mentioned when it scored within this much of the winner


def answer(q, detail=False):
    kind, rec, why = route(q, explain=True)
    also = why.get('also') if isinstance(why, dict) else None
    if kind == 'lab':
        import labtasks
        text = labtasks.answer(rec, q)
        if also:
            text += (f"\n> Only one step of it? The focused script \"{also[1]['title']}\": "
                     f"`cvassist recipe {also[1]['id']}`\n")
        return text
    if kind == 'recipe':
        import recipes
        text = recipes.answer(rec, q)
        if also:
            text += (f"\n> The full lab task this belongs to, {also[1]['id']} ({also[1]['title']}): "
                     f"`cvassist lab {also[1]['id']}`\n")
        return text
    return conceptual(q) if is_conceptual(q) else task_answer(q, detail)


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    opts = dict(a[2:].split('=', 1) if '=' in a else (a[2:], True) for a in argv if a.startswith('--'))
    q = Path(args[0]).read_text(encoding='utf-8') if args and Path(args[0]).is_file() else ' '.join(args)
    text = answer(q, detail=bool(opts.get('detail')))
    if 'out' in opts:
        Path(opts['out']).write_text(text, encoding='utf-8')
        print('answer ->', opts['out'])
    else:
        print(text)


if __name__ == '__main__':
    main(sys.argv[1:])
