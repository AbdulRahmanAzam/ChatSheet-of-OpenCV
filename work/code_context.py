"""Retrieval for the code generator: the course's tested recipe code and short OpenCV usage notes for a question.

    python work/code_context.py "Write solve(img) that counts the red objects"     (prints what is retrieved)

1. Recipe code: the 56 tested recipe scripts (outputs/cv_knowledge_base/recipes) are ranked like `cvassist ask`
   ranks them (cross-encoder + IDF word overlap); the best one's OpenCV logic (no file reading, printing or plotting) becomes an example.
2. Usage notes: records/code_notes.jsonl (written by build_code_notes.py) holds general rules with trigger words
   and function names; notes are ranked by how many triggers the question and the retrieved code contain.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cvpaths import KB  # noqa: E402
import recipes  # noqa: E402

RECIPE_LEX_MIN = 0.3     # without the cross-encoder: word overlap the best recipe needs before its code is shown
RECIPE_SCORE_MIN = -3.0  # with it: combined score (cross-encoder + 2 x overlap) needed; ask's own bar is stricter
MAX_RECIPE_LINES = 35
MAX_NOTES = 6
_NOTES = None
SKIP = ('import ', 'from ', 'sys.', 'path =', 'args =', 'print(', 'plt.', 'fig', 'ax.', 'axes', 'cv2.imwrite', 'cv.imwrite',
        'cv2.imshow', 'cv.imshow', 'cv2.waitKey', 'cv2.destroy', 'if img is None', "print('Error", 'sys.exit', 'for ax')


def notes():
    global _NOTES
    if _NOTES is None:
        p = KB / 'records' / 'code_notes.jsonl'
        _NOTES = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()] if p.is_file() else []
    return _NOTES


def _words(text):
    return set(re.findall(r'[a-z0-9][a-z0-9-]*', text.lower()))


def _task_text(question):
    """The question without the requested signature ("Write solve(img) that ..."): 'solve', 'img' are not topics."""
    return re.sub(r'\b(?:write|implement|define|create)\s+\w+\([^)]*\)', ' ', question, flags=re.I)


def pick_notes(question, code='', k=MAX_NOTES):
    """Notes whose trigger words are in the question or whose function names are in the question or the code."""
    question = _task_text(question)
    qw = _words(question)
    qw |= {w[:-1] for w in qw if w.endswith('s')}                     # plural -> singular
    scored = []
    for i, n in enumerate(notes()):
        s = sum(1.0 for w in n['words'] if w in qw)
        s += sum(2.0 for f in n['funcs'] if re.search(r'\b' + re.escape(f) + r'\b', question))
        s += sum(0.5 for f in n['funcs'] if re.search(r'\b' + re.escape(f) + r'\(', code))
        if s >= 1.0:
            scored.append((s, -i, n))
    return [n for _, _, n in sorted(scored, key=lambda t: (-t[0], -t[1]))[:k]]


def _logic(code):
    """The OpenCV lines of a recipe script: no docstring, argument parsing, file I/O, printing or plotting."""
    body = re.sub(r'^\s*(?:"""|\'\'\').*?(?:"""|\'\'\')', '', code, count=1, flags=re.S)
    out = []
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith('#') or s.startswith(SKIP) or 'imread' in s or 'sys.argv' in s:
            continue
        out.append(line.rstrip())
    return '\n'.join(out[:MAX_RECIPE_LINES])


def pick_recipe(question):
    """(recipe record, score, logic code) of the best tested recipe, or None.

    Ranked like `cvassist ask` ranks recipes (cross-encoder + 2 x IDF word overlap), but with a looser bar: the
    code is only an example for the code model, not the answer. Without the cross-encoder model, word overlap
    alone must reach RECIPE_LEX_MIN."""
    q = _task_text(question)
    cands = recipes.candidates(q)
    if not cands:
        return None
    try:
        import ask
        rr = ask.reranker()
    except Exception:
        rr = None
    if rr is None:
        lex, r = cands[0]
        return (r, lex, _logic(r['code'])) if lex >= RECIPE_LEX_MIN else None
    _, ranked = recipes.match(q, rr.scores, explain=True)
    score, _, rid = ranked[0]
    if score < RECIPE_SCORE_MIN:
        return None
    r = recipes.by_id(rid)
    return r, float(score), _logic(r['code'])


def example(question):
    """(text, code) of the tested recipe example for the prompt, or ('', '')."""
    rec = pick_recipe(question)
    if not rec:
        return '', ''
    r, _, logic = rec
    return (f"Tested course example ({r['title']}; it uses `import cv2`, adapt names to `cv`):\n"
            f"```python\n{logic}\n```\n"), logic


def rules(question, code='', existing=False):
    """Checklist of the matching usage rules. The prompt puts it AFTER the task: a small model follows the text
    it read last, and otherwise copies the reference code even where it contradicts the task.
    existing=True (changing code that already works): only rules about functions the code uses or the request
    names, so a word like "coin" does not pull in a different method (HoughCircles into a watershed script)."""
    ns = pick_notes(question, code)
    if existing:
        ns = [n for n in ns if not n['funcs']
              or any(re.search(r'\b' + re.escape(f) + r'\b', code + '\n' + question) for f in n['funcs'])]
    return ('Rules to check your code against (they override the reference code):\n'
            + '\n'.join('- ' + n['note'] for n in ns) + '\n') if ns else ''


def context(question, code=''):
    """Example and rules as one block (for printing)."""
    text, logic = example(question)
    return text + rules(question, code + '\n' + logic)


if __name__ == '__main__':
    print(context(' '.join(sys.argv[1:])))
