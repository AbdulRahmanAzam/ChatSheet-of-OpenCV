"""Answer with conversation memory: ask / code / lab / recipe through the session (work/session.py).

The CLI calls these instead of the plain answer functions. A follow-up is rewritten into a standalone question
(or, for a code change, sent to the code model with the previous code), answered, and recorded.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import session  # noqa: E402

FRESH_HINT = '`cvassist new` starts a fresh conversation'


def _note(kind, resolved, prev):
    if kind == 'style':
        return f'> Follow-up: same question as before, new format: "{resolved}" ({FRESH_HINT}).\n\n'
    if kind == 'topic':
        return f'> Follow-up about "{prev["subject"]}": understood as "{resolved}" ({FRESH_HINT}).\n\n'
    return ''


def _kind_of(q, ask):
    k, rec = ask.route(q)
    if k:
        return k, rec
    return ('theory' if ask.is_conceptual(q) else 'task'), None


def code_model_ready(ensure=None):
    """True if the code model can run; `ensure` (from the CLI) downloads/installs it when missing."""
    if ensure is not None:
        return ensure()
    try:
        import llama_cpp  # noqa: F401
        import codegen
        return any((codegen.MODELS).glob('*.gguf'))
    except Exception:
        return False


def change_code(q, s, prev, ensure=None):
    """Follow-up that changes the previous code: the code model rewrites it; the result is recorded."""
    if not code_model_ready(ensure):
        return ('Changing the previous code needs the code model. Run  cvassist setup  (1.1 GB, one time), then '
                'ask again. The previous code is still in this conversation.\n')
    import codegen
    earlier = [t['q'] for t in s['turns'] if t['t'] > prev['t'] and t['kind'] == 'code']
    origin = prev.get('origin_q') or prev['q']
    r = codegen.revise(prev['code'], q, question=origin, earlier=earlier)
    status = (f"Checked: {r['checked']}" if r['ok']
              else 'NOT verified: the last check failed with: ' + r['log'][-1].splitlines()[-1][:200])
    out = [f'# Changed code: {q.strip()}', '',
           f'> Follow-up to "{prev["q"][:80]}": the code model changed that code ({FRESH_HINT}).', '',
           f"**What changed:** {r['summary'] or str(len(r['changed'])) + ' lines'}  ", f'**{status}**', '',
           '```python', r['code'].rstrip(), '```', '']
    if r['changed']:
        out += ['<details><summary>Changed lines</summary>', '', '```diff'] + r['changed'][:60] + ['```', '</details>', '']
    out += ['*Experimental: the code model is small. Run the code and check the result.*', '']
    text = '\n'.join(out)
    session.add(s, 'code', q, q, 'code', text, code=r['code'], subj=prev['subject'])
    s['turns'][-1]['origin_q'] = origin
    session.save(s)
    return text


def ask(q, detail=False, use_context=True, ensure_code=None):
    import ask as A
    s = session.load()
    kind, resolved, prev = session.resolve(q, s) if use_context else ('new', q, None)
    if kind == 'code':
        return change_code(q, s, prev, ensure_code)
    text = A.answer(resolved, detail=detail)
    k, rec = _kind_of(resolved, A)
    code = rec['code'] if rec and k in ('lab', 'recipe') else None
    # a follow-up keeps the conversation's subject ("Otsu thresholding"), not its own rewritten question
    subj = rec['title'] if rec else (prev['subject'] if prev is not None and kind in ('topic', 'style') else None)
    session.add(s, 'ask', q, resolved, k, text, code=code, subj=subj)
    return _note(kind, resolved, prev) + text


def code(q, use_context=True, ensure_code=None, out=None):
    """cvassist code: a change request about the previous code is a revision, anything else new code."""
    import codegen
    s = session.load()
    if use_context:
        kind, _, prev = session.resolve(q, s)
        ed = session.editable(s)
        has_signature = codegen.wanted_function(q)[0] is not None
        if ed and (kind == 'code' or (not has_signature and kind in ('topic', 'style'))):
            return change_code(q, s, ed, ensure_code)
    r = codegen.generate(q)
    header = (f"# {'Checked' if r['ok'] else 'NOT verified, showing the tested planner script instead'}: "
              f"{r['source']}, {r['attempts']} attempt(s), {r['seconds']} s\n")
    session.add(s, 'code', q, q, 'code', '', code=r['code'], subj=session.subject(q))
    s['turns'][-1]['origin_q'] = q
    session.save(s)
    return header + r['code'] + '\n'


def record(cmd, q, rec, text):
    """lab / recipe commands: remember the task and its script so a follow-up can change it."""
    s = session.load()
    session.add(s, cmd, q, q, cmd, text, code=rec['code'], subj=rec['title'])


def history():
    s = session.load()
    if not s['turns']:
        return 'This conversation is empty. Ask something with  cvassist ask "..."\n'
    lines = [f"Conversation {s['id']} ({len(s['turns'])} turns; ends after {session.IDLE_MIN:.0f} min idle or with  cvassist new):", '']
    for i, t in enumerate(s['turns'], 1):
        extra = '' if t['resolved'] == t['q'] else f'  -> "{t["resolved"][:70]}"'
        lines.append(f"{i:2d}. [{t['cmd']}/{t['kind']}] {t['q'][:80]}{extra}" + ('  (code kept)' if t['code'] and t['kind'] in session.EDITABLE else ''))
    return '\n'.join(lines) + '\n'


CHAT_HELP = """Chat mode: ask anything; follow-ups use the earlier questions and answers.
  /code <question>   write new code with the code model       /new       start a fresh conversation
  /history           show this conversation                    /exit      quit (Ctrl+C also works)
"""


def chat(ensure_code=None):
    print(CHAT_HELP)
    while True:
        try:
            q = input('you> ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            continue
        if q in ('/exit', '/quit', 'exit', 'quit'):
            return
        if q == '/new':
            session.new()
            print('Fresh conversation started.\n')
            continue
        if q == '/history':
            print(history())
            continue
        try:
            if q.startswith('/code '):
                print(code(q[6:], ensure_code=ensure_code))
            else:
                print(ask(q, ensure_code=ensure_code))
        except KeyboardInterrupt:
            print('\n(stopped)\n')
