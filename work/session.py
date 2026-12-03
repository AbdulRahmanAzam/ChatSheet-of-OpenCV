"""Conversation memory for cvassist: follow-up questions use the previous questions and answers of this session.

A session is a small JSON file in the user cache folder (session.json next to the models). It lasts until
`cvassist new` (or --new) starts a fresh one, or until it has been idle for CVASSIST_SESSION_IDLE minutes
(default 120). Every ask / code / lab / recipe command adds a turn: the question, how it was understood, and the
code in the answer.

A new question is classified against the previous turn:
  style  "in one line", "more detail", "give me the code for it"  -> the previous question again, new format
  code   "make it also print the area", "it gives an error: ..."   -> change the previous code (code model)
  topic  "how does it choose the threshold?", "and its parameters?" -> the question rewritten about the previous subject
  new    anything that stands on its own                            -> answered without the session

    python work/session.py "how does it choose the threshold?"    (prints how it would be understood)
"""
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cvpaths  # noqa: E402

IDLE_MIN = float(os.environ.get('CVASSIST_SESSION_IDLE', '120'))
MAX_TURNS = 30
MAX_CODE = 12000          # characters of code kept per turn
EDITABLE = {'lab', 'recipe', 'task', 'code'}     # answers whose code a follow-up may change


def path():
    return Path(os.environ['CVASSIST_SESSION']) if os.environ.get('CVASSIST_SESSION') else cvpaths.user_cache() / 'session.json'


def _fresh():
    return {'id': uuid.uuid4().hex[:8], 'started': time.time(), 'updated': time.time(), 'turns': []}


def load():
    """The current session; a new one when there is none or it has been idle too long."""
    p = path()
    try:
        s = json.loads(p.read_text(encoding='utf-8'))
        if time.time() - s.get('updated', 0) > IDLE_MIN * 60:
            return _fresh()
        return s
    except Exception:
        return _fresh()


def save(s):
    p = path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        s['updated'] = time.time()
        s['turns'] = s['turns'][-MAX_TURNS:]
        p.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding='utf-8')
    except OSError:
        pass                                  # read-only home: memory is lost, answers still work


def new():
    s = _fresh()
    save(s)
    return s


def last_code(text):
    """The last ```python block of an answer, or ''."""
    blocks = re.findall(r'```python\s*\n(.*?)```', text or '', re.S)
    return blocks[-1].strip() if blocks else ''


def subject(question):
    """The thing a question is about: 'What is Otsu thresholding?' -> 'Otsu thresholding'."""
    s = re.sub(r'\b(in (one|1) line|briefly|in detail|in \d+ points|with code|only code|please)\b', '', question, flags=re.I)
    s = re.sub(r'^\s*(what|which|who)\s+(is|are|was|were|does|do)\s+(an?\s+|the\s+)?', '', s, flags=re.I)
    s = re.sub(r'^\s*(explain|describe|define|tell me about|what about|how about)\s+(an?\s+|the\s+)?', '', s, flags=re.I)
    s = re.sub(r'^\s*(how|why)\s+(does|do|is|are|can|did)\s+(we\s+|you\s+|i\s+)?', '', s, flags=re.I)
    s = re.sub(r'^\s*(what is|what are)\s+(the\s+)?(purpose|difference|role|use)\s+(of|between)\s+(an?\s+|the\s+)?', '', s, flags=re.I)
    s = re.sub(r'^(run|write code (to|for)|write|implement|detect|count)\s+', '', s.strip(), flags=re.I)
    s = re.sub(r'[\s?.!,;:]+$', '', s)
    s = re.sub(r'\s+(do|does|work|works|mean|means|used for|use for)$', '', s, flags=re.I)   # "What does RANSAC do?"
    return s.strip() or question.strip()


def add(s, cmd, question, resolved, kind, answer_text='', code=None, subj=None):
    """Record one turn."""
    code = last_code(answer_text) if code is None else code
    s['turns'].append({'t': time.time(), 'cmd': cmd, 'q': question, 'resolved': resolved, 'kind': kind,
                       'subject': subj or subject(resolved), 'code': code[:MAX_CODE],
                       'answer': (answer_text or '')[:600]})
    save(s)


def previous(s):
    return s['turns'][-1] if s['turns'] else None


def editable(s):
    """The latest turn whose code a follow-up can change, or None."""
    for t in reversed(s['turns'][-6:]):
        if t['kind'] in EDITABLE and t['code']:
            return t
    return None


# ---------------------------------------------------------------- follow-up classification
LEAD = r'^\s*(?:(?:ok(?:ay)?|good|great|thanks|nice|cool|now|also|and|then|so|but|please|pls|can you|could you|' \
       r'would you|i want you to|i want to|let\'?s)[\s,]+)*'
CHANGE = re.compile(LEAD + r'(make|change|modify|update|add|remove|delete|use|replace|switch|fix|convert|return|'
                    r'rewrite|improve|optimi[sz]e|handle|save|draw|print|increase|decrease|reduce|raise|lower|set|'
                    r'rename|turn|resize|crop|only|instead|let it|plot|display|output|apply|skip|keep|put|move|'
                    r'count|detect|show (only|the (result|output|boxes|lines|count|area))|do not|don\'?t)\b', re.I)
ERROR = re.compile(r"(\b(an|the|this|that|same|getting|got|get|gives?|giving|throws?|shows?|raises?) error\b|"
                   r"\berror\s*:|\berror (message|says)|\b(TypeError|ValueError|IndexError|NameError|AttributeError|"
                   r"KeyError|cv2\.error)\b|\b(exception|traceback|doesn'?t work|does not work|not working|"
                   r"crash(es|ed)?|fails?|failed|returns? (none|false|nothing|empty|0|zero)|wrong (result|output|answer)|"
                   r"nothing (is )?(detected|found|shown))\b)", re.I)
# a request that brings its own input is a new task, not a change: "resize an image to half its size and save it"
NEW_OBJECT = re.compile(r"\b(an?|two|some|several) (\w+ )?(image|images|picture|photo|video|frame|frames|folder|"
                        r"dataset|camera|webcam|file)\b|\byou are\b", re.I)
CODE_REF = re.compile(r'\b(the|this|your|that|above|previous|same) (code|script|program|function|solution)\b', re.I)
STYLE_WORDS = re.compile(r'\b(in (one|1|two|three|four|five|2|3|4|5|\d+) (line|lines|sentence|sentences|points|bullets|'
                         r'bullet points)|in points|as (a )?list|briefly|in brief|short(er)?|in short|simpler|simply|'
                         r'in detail|detailed|more (detail|details)|elaborate|explain (it |that |this )?(again|more|better|'
                         r'fully)|again|with (a |the )?code|code example|show (me )?(the )?code|give (me )?(the )?code|'
                         r'only (the )?code|just (the )?code|code only|with (an )?example|an example|example|more|'
                         r'step by step|summar(y|ize|ise)|long answer|explain|explanation|please|pls|it|that|this|for|'
                         r'of|me|the|a|an|in|and|now|ok|okay|can you|could you|give|show|tell|write|its)\b', re.I)
STOP = set('a an the of to in on and or for with by from is are be was were this that it its your you we i my me as at '
           'how what why when which who where do does did can could should would will there here then than so '
           'about into over under more most some any all no not just only also very much many each other such use '
           'used using get make way good value need needed compute calculate one two three'.split())
CODE_ASK = re.compile(r'^\s*(?:ok\s+)?(give|show|write|send)( me)?( the| some| a)? (python )?(code|example|script)'
                      r'( for (it|this|that))?\s*[.?!]*\s*$', re.I)


def content_words(q):
    return [w for w in re.findall(r"[a-z][a-z0-9'-]+", q.lower()) if w not in STOP and len(w) > 2]


def classify(q, s):
    """('style'|'code'|'topic'|'new', previous turn or None).

    Wrongly treating a new question as a follow-up is worse than missing a follow-up (the user can always say
    "change it ..." or "how does it ..."), so a follow-up needs a clear sign: an error report, a reference to
    "the code", a pronoun pointing back, or a short question that names no subject of its own."""
    prev = previous(s)
    if prev is None:
        return 'new', None
    try:
        import labtasks
        if labtasks._ref(q):                    # "lab 7 q3" names its own task
            return 'new', None
    except Exception:
        pass
    if CODE_ASK.match(q) or not STYLE_WORDS.sub(' ', q).strip(' ?.!,;:-'):
        return 'style', prev
    ed = editable(s)
    back = BACK.search(q)                       # a word that points back to the previous answer
    task = TASK_START.match(q) and not MARKER.match(q)
    if back and task and len(content_words(q[:back.start()])) >= 2:
        back = None                             # "detect sift keypoints and draw them": "them" = the keypoints
    short = len(content_words(q)) <= 3
    own_input = NEW_OBJECT.search(q)
    if ed and not own_input and (ERROR.search(q) or CODE_REF.search(q) or STRONG_CHANGE.match(q)
                                 or (CHANGE.match(q) and (back or MARKER.match(q)) and len(content_words(q)) <= 6)):
        return 'code', ed
    if ed and ERROR.search(q):                  # "it gives an error with my image": still about the code
        return 'code', ed
    if task:                                    # "detect circles with HoughCircles": a new task
        return 'new', None
    if back and short:
        return 'topic', prev
    if len(content_words(q)) <= 1 and not DEFINITION.match(q):     # "how do I choose k?" (k of what?)
        return 'topic', prev
    return 'new', None


# "What is a homography?", "What does CLAHE do?" name their own subject even with one content word
DEFINITION = re.compile(r'^\s*(what\s+(is|are)|what\s+(does|do)\s+\S+\s+(do|mean|stand for)|explain|define|describe|'
                        r'tell me about)\b', re.I)
# words that point back to the previous answer ("it", "its", "them", "the same", "the extrinsic ones", "... then?")
BACK = re.compile(r"\b(it|its|it's|itself|this|that|these|those|they|them|their|the same|the above|the former|"
                  r"the latter|ones|an? [a-z-]+ one|instead)\b|\bthen\s*[?.!]*\s*$|"
                  r"^\s*(and|also|but|so|what about|how about|what if|and why|why not)\b", re.I)
# a follow-up opener: "now ...", "also ...", "ok, ...", "then ..."
MARKER = re.compile(r'^\s*(ok(ay)?|good|great|thanks|nice|now|also|and|then|so|but|please|pls|can you|could you|'
                    r'would you|i want you to)\b', re.I)
# verbs that almost only ever mean "change what you just gave me"
STRONG_CHANGE = re.compile(LEAD + r'(change|modify|update|fix|rename|tweak|adjust|increase|decrease|edit|refactor|'
                           r'rewrite)\b', re.I)
# an instruction that starts a task of its own ("detect ...", "find contours and draw them")
TASK_START = re.compile(r'^\s*(find|draw|detect|apply|convert|compute|calculate|count|plot|rotate|resize|crop|load|'
                        r'read|show|display|segment|track|estimate|match|calibrate|threshold|blur|run|write|implement|'
                        r'build|create|use|add|remove|fuse|recover|monitor|extract|perform|generate|classify|recognize|'
                        r'recognise|identify|measure|stitch|train|label|separate|enhance|sharpen|denoise|keep|'
                        r'save|print|you are|you have|given|an? |the )\b', re.I)


def _base_question(prev):
    """The previous question without its own format words (so a new format can replace them)."""
    q = prev['resolved']
    q = STYLE_PHRASE.sub('', q)
    return re.sub(r'\s+', ' ', q).strip(' ,;')


STYLE_PHRASE = re.compile(r'\b(in (one|1|two|three|four|five|2|3|4|5|\d+) (line|lines|sentence|sentences|points|bullets|'
                          r'bullet points)|in points|briefly|in brief|in short|in detail|detailed|with code|'
                          r'only code|just code|code only)\b', re.I)
PRONOUN = re.compile(r"\b(it|this|that|them|they|these|those)\b(?!\s+(is|are)\s+(a|an|the)\b)", re.I)
POSSESSIVE = re.compile(r"\b(its|their)\b", re.I)


def resolve(q, s):
    """(type, standalone question, previous turn). The standalone question is what gets answered."""
    kind, prev = classify(q, s)
    if kind == 'new':
        return kind, q, None
    if kind == 'code':
        return kind, q, prev
    if kind == 'style':
        fmt = q
        if CODE_ASK.match(q):
            fmt = 'with code'
        elif re.search(r'\b(more (detail|details)|elaborate|explain (it |that |this )?(more|fully|better)|more)\b', q, re.I):
            fmt = 'in detail'
        elif re.search(r'\b(simpler|simply|shorter|short)\b', q, re.I) and not STYLE_PHRASE.search(q):
            fmt = 'briefly'
        else:
            fmt = ' '.join(m.group(0) for m in STYLE_PHRASE.finditer(q)) or ('in detail' if 'again' in q.lower() else q)
        return kind, f"{_base_question(prev)} {fmt}".strip(), prev
    # topic: put the previous subject where the pronoun is, or add it as context
    subj = prev['subject']
    body = re.sub(r'^\s*(and|also|but|so|ok(ay)?|now|then)[\s,]+', '', q, flags=re.I)
    if POSSESSIVE.search(body):
        out = POSSESSIVE.sub(lambda m: f"{subj}'s" if m.group(1).lower() == 'its' else f"{subj}'s", body, count=1)
    elif PRONOUN.search(body):
        out = PRONOUN.sub(subj, body, count=1)
    else:
        m = re.match(r'^\s*(what|how) about\s+(.*?)[?.!]*\s*$', body, re.I)
        if m:                                   # no backslashes inside f-strings: Python 3.10/3.11 reject them
            thing = re.sub(r'\s+instead$', '', m.group(2), flags=re.I)
            out = f'{thing} instead, for {subj}?'
        else:
            rest = re.sub(r'\s+(then|instead)$', '', body.rstrip('?.! '), flags=re.I)
            out = f'{rest}, for {subj}?'
    return kind, out, prev


if __name__ == '__main__':
    s = load()
    print(resolve(' '.join(sys.argv[1:]), s)[:2])
