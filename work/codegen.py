"""Custom code for a computer-vision question: plan -> write -> check -> repair. Offline.

    python work/codegen.py "Write solve(img) that counts the coins and returns the largest radius"
    python work/codegen.py question.txt --out=answer.py

1. Plan: planner.py picks the method; its tested step code and the KB's API facts become reference context.
   code_context.py adds the best-matching tested recipe code, and after the task a checklist of the matching
   OpenCV usage rules (records/code_notes.jsonl).
2. Write: a small local code model (Qwen2.5-Coder, 4-bit GGUF via llama.cpp) writes code for this exact question.
3. Check: the code must parse, import only cv2/numpy/matplotlib/math, use only cv2/numpy names that exist in the
   installed libraries, define the requested function, and run without error on a generic synthetic input.
4. Repair: on failure the exact error goes back to the model (up to 3 rounds). If it still fails, the tested
   planner script is returned instead, clearly marked.
"""
from pathlib import Path
import ast, json, re, subprocess, sys, tempfile, textwrap, time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import planner  # noqa: E402
import code_context  # noqa: E402

from cvpaths import MODELS as _MODELS  # noqa: E402
MODELS = _MODELS / 'qwen2.5-coder'
DEFAULT_MODEL = next((m for m in ('qwen2.5-coder-1.5b-instruct-q4_k_m.gguf', 'qwen2.5-coder-0.5b-instruct-q4_k_m.gguf')
                      if (MODELS / m).exists()), 'qwen2.5-coder-1.5b-instruct-q4_k_m.gguf')   # 1.5B: 11/20, 0.5B: 3/20
ALLOWED_IMPORTS = {'cv2', 'numpy', 'matplotlib', 'matplotlib.pyplot', 'math'}
SYSTEM = ('You are an expert OpenCV programmer. Write correct, simple Python using only OpenCV 4, numpy and math. '
          'Begin the code with exactly:\nimport cv2 as cv\nimport numpy as np\n'
          'Images are BGR numpy arrays. Reply with one ```python code block containing the imports and the requested '
          'function. Do not read files, do not show windows, do not add example usage.')

# Standard imports that are added automatically when the code uses the name but forgot the import.
AUTO_IMPORTS = {'cv': 'import cv2 as cv', 'cv2': 'import cv2', 'np': 'import numpy as np', 'math': 'import math'}


def auto_fix(code):
    """Mechanical fixes a compiler-style tool would make: add missing standard imports."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    used = {n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    bound = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            bound |= {a.asname or a.name.split('.')[0] for a in n.names}
    missing = [AUTO_IMPORTS[name] for name in AUTO_IMPORTS if name in used and name not in bound]
    return '\n'.join(missing + [code]) if missing else code

_LLM = {}


def llm(model=DEFAULT_MODEL, n_ctx=4096):
    """4096 tokens for new code (the measured setting); revise() asks for 8192 only when a long script must fit."""
    key = (model, n_ctx)
    if key not in _LLM:
        from llama_cpp import Llama
        _LLM.clear()                                  # one copy in memory at a time
        _LLM[key] = Llama(model_path=str(MODELS / model), n_ctx=n_ctx, n_threads=None, verbose=False, seed=0)
    return _LLM[key]


# ---------------------------------------------------------------- 1. context from the plan and the KB
def context(question, max_steps=8):
    """Tested step code for the planned method + exact API facts for the OpenCV functions involved."""
    try:
        p = planner.build(question)
    except Exception:
        return extra_context(question), None
    code = []
    for sid in p['steps'][:max_steps]:
        s = planner.STEPS[sid]
        # Keep only the OpenCV logic: the planner's display/report bookkeeping would be copied blindly.
        body = '\n'.join(l for l in s['code'].splitlines() if not l.lstrip().startswith(('stages[', 'report[', 'state[')))
        for name, (value, _) in p['params'].items():           # inline settings: no undefined constants to copy
            body = re.sub(r'\b' + name + r'\b', planner.fmt_value(value), body)
        # A step that still reads the planner's report/state (e.g. "draw the outline if report['found']") is
        # display code built on variables the model never sees: it copies them and crashes. Leave it out.
        if body.strip() and not re.search(r'\b(?:report|stages|state)\[', body):
            code.append(f"# {s['title']}\n{body}")
    params = ''
    funcs = set(re.findall(r'cv\.([A-Za-z]\w+)\(', '\n'.join(code)))
    funcs |= set(re.findall(r'cv2?\.([A-Za-z]\w+)', question))
    api = [f['statement'] for f in planner.FACTS
           if f['source_refs'][0].startswith('opencv_docs') and any(re.search(r'\b' + fn + r'\(', f['statement']) for fn in funcs)]
    ctx = (f"Method chosen by the course planner: {p['title']}.\n"
           f"Tested reference code from the course (img is a BGR image, cv is cv2). Adapt it to the task and "
           f"leave out parts the task does not need:\n```python\n"
           + '\n\n'.join(code) + '\n```\n')
    if api:
        ctx += 'OpenCV API notes:\n' + '\n'.join('- ' + a for a in api[:8]) + '\n'
    return ctx + extra_context(question), p


def extra_context(question):
    """Retrieved tested recipe code; empty when retrieval fails (never blocks generation)."""
    try:
        return code_context.example(question)[0]
    except Exception:
        return ''


def checklist(question, ctx):
    """Usage rules matching the question and the reference code, shown after the task."""
    try:
        return code_context.rules(question, ctx)
    except Exception:
        return ''


def prompt(question, ctx, rules=''):
    return (ctx + '\n' if ctx else '') + f'Task:\n{question.strip()}\n' + ('\n' + rules if rules else '')


def extract_code(text):
    m = re.findall(r'```(?:python)?\s*\n(.*?)```', text, re.S)
    return (max(m, key=len) if m else text).strip()


# ---------------------------------------------------------------- 3. checks
def wanted_function(question):
    m = re.search(r'\b([a-z_]\w*)\(([^)]*)\)', question)
    if not m:
        return None, []
    return m.group(1), [a.strip() for a in m.group(2).split(',') if a.strip()]


IMAGE_ARG = re.compile(r'img|image|gray|grey|frame|before|after|ref|scene', re.I)


def uint8_subtraction(tree, args):
    """True if the code takes abs() of a difference of two images (cv2 results or image arguments).
    uint8 subtraction wraps around before abs() sees it, so the result is wrong; float data is not flagged."""
    images = {a for a in args if IMAGE_ARG.search(a)}
    for n in ast.walk(tree):                                   # names assigned straight from a cv.* call
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) \
                and isinstance(n.value.func.value, ast.Name) and n.value.func.value.id in ('cv', 'cv2'):
            images |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, 'attr', getattr(n.func, 'id', '')) in ('abs', 'absolute') \
                and n.args and isinstance(n.args[0], ast.BinOp) and isinstance(n.args[0].op, ast.Sub):
            a, b = n.args[0].left, n.args[0].right
            if isinstance(a, ast.Name) and isinstance(b, ast.Name) and a.id in images and b.id in images:
                return True
    return False


def static_check(code, fname, args, allowed=None):
    """Problems found without running the code (empty list = fine). allowed: importable modules
    (default ALLOWED_IMPORTS; revise() also allows what the code being changed already imported)."""
    allowed = ALLOWED_IMPORTS if allowed is None else allowed
    import cv2, numpy
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f'SyntaxError: {e.msg} at line {e.lineno}']
    problems, aliases = [], {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in allowed and a.name.split('.')[0] not in allowed:
                    problems.append(f'import {a.name} is not allowed; use only cv2, numpy, math')
                aliases[a.asname or a.name] = a.name
        elif isinstance(node, ast.ImportFrom):
            if (node.module or '') not in allowed and (node.module or '').split('.')[0] not in allowed:
                problems.append(f'from {node.module} import ... is not allowed; use only cv2, numpy, math')
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            mod = aliases.get(node.value.id)
            lib = {'cv2': cv2, 'numpy': numpy}.get(mod)
            if lib is not None and not hasattr(lib, node.attr):
                problems.append(f'{node.value.id}.{node.attr} does not exist in {mod} {getattr(lib, "__version__", "")}')
    if fname:
        defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        if fname not in defs:
            problems.append(f'the function {fname}({", ".join(args)}) is not defined')
        elif len(defs[fname].args.args) != len(args):
            problems.append(f'{fname} must take exactly {len(args)} argument(s): {", ".join(args)}')
    if uint8_subtraction(tree, args):
        problems.append('np.abs(a - b) on uint8 images is wrong: the subtraction wraps around (10 - 20 = 246) '
                        'before abs. Use cv.absdiff(a, b), or a.astype(np.int16) - b.astype(np.int16).')
    return problems


# Generic inputs by argument name: they test that the code runs, they are NOT the graded test inputs.
PROBE = textwrap.dedent('''
    import sys, json, numpy as np, cv2
    rng = np.random.default_rng(0)
    def picture(h=240, w=320):
        img = np.full((h, w, 3), 90, np.uint8)
        cv2.circle(img, (80, 80), 30, (220, 220, 220), -1)
        cv2.rectangle(img, (150, 60), (260, 180), (40, 200, 230), -1)
        cv2.line(img, (20, 220), (300, 220), (255, 255, 255), 3)
        return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    def value(name):
        n = name.lower()
        if n in ('signal', 'data', 'values', 'readings', 'x'):
            return np.sin(np.linspace(0, 20, 500)) + rng.normal(0, .1, 500)
        if 'corner' in n or 'point' in n or 'pts' in n:
            return [[40, 30], [280, 40], [290, 200], [30, 210]]
        if n in ('images', 'imgs', 'frames'):
            return [picture(), picture()]
        if n in ('k',):
            return 3
        return picture()
    ns = {}
    exec(compile(open(sys.argv[1], encoding='utf-8').read(), 'answer.py', 'exec'), ns)
    fn, args = sys.argv[2], json.loads(sys.argv[3])
    result = ns[fn](*[value(a) for a in args])
    if result is None:
        raise ValueError(fn + ' returned None; it must return the requested result')
    print('RAN OK', type(result).__name__)
''')


def run_check(code, fname, args, timeout=60):
    """Run the function once on generic synthetic input in a separate process; return error text or ''."""
    if not fname:
        return ''
    with tempfile.TemporaryDirectory() as d:
        Path(d, 'answer.py').write_text(code, encoding='utf-8')
        Path(d, 'probe.py').write_text(PROBE, encoding='utf-8')
        try:
            r = subprocess.run([sys.executable, 'probe.py', 'answer.py', fname, json.dumps(args)], cwd=d,
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return f'the function did not finish within {timeout} s (infinite loop?)'
    if r.returncode == 0:
        return ''
    lines = [l for l in r.stderr.strip().splitlines() if l.strip() and 'Warning' not in l]
    where = [l.strip() for l in lines if 'answer.py' in l]
    return (where[-1] + '\n' if where else '') + (lines[-1] if lines else 'unknown error')


# ---------------------------------------------------------------- 2 + 4. write and repair
def generate(question, model=DEFAULT_MODEL, use_context=True, repair=3, max_tokens=900):
    """Returns dict(code, ok, attempts, log, source, seconds)."""
    t0 = time.time()
    fname, args = wanted_function(question)
    ctx, plan = context(question) if use_context else ('', None)
    rules = checklist(question, ctx) if use_context else ''
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt(question, ctx, rules)}]
    log, code = [], ''
    for attempt in range(1 + repair):
        out = llm(model).create_chat_completion(messages=messages, temperature=0.0 if attempt == 0 else 0.3,
                                                max_tokens=max_tokens, seed=attempt)
        reply = out['choices'][0]['message']['content']
        code = auto_fix(extract_code(reply))
        problems = static_check(code, fname, args)
        error = '\n'.join(problems) if problems else run_check(code, fname, args)
        log.append(error or 'passed')
        if not error:
            return dict(code=code, ok=True, attempts=attempt + 1, log=log, source='generated',
                        seconds=round(time.time() - t0, 1))
        if attempt < repair:
            messages += [{'role': 'assistant', 'content': f'```python\n{code}\n```'},
                         {'role': 'user', 'content': f'That code fails:\n{error}\nFix it. Reply with the full corrected code.'}]
    fallback = planner.to_script(plan) if plan else code
    return dict(code=fallback if plan else code, ok=False, attempts=1 + repair, log=log,
                source='planner fallback' if plan else 'generated (unverified)', seconds=round(time.time() - t0, 1),
                last_generated=code)


# ---------------------------------------------------------------- follow-up: change existing code
REVISE_SYSTEM = ('You are an expert OpenCV programmer. You change existing Python code exactly as the user asks and keep '
                 'everything else as it is (same imports, same function names and arguments, same style). Reply with '
                 'ONE ```python code block containing the full updated code, then one short line saying what changed.')


def _imports(tree):
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {a.name for a in n.names} | {a.name.split('.')[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            names |= {n.module, n.module.split('.')[0]}
    return names


def _target(code, question=''):
    """(function name, argument names) to probe after a change: the function the original question asked for,
    else the only top-level function of a short solution. (None, []) for a whole script (checked statically only)."""
    fname, args = wanted_function(question) if question else (None, [])
    try:
        defs = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)]
    except SyntaxError:
        return None, []
    if fname and any(d.name == fname for d in defs):
        return fname, args
    reads_files = re.search(r'sys\.argv|imread\(|VideoCapture\(', code)
    if len(defs) == 1 and not reads_files:
        return defs[0].name, [a.arg for a in defs[0].args.args]
    return None, []


def repair_message(error, code):
    """The error, plus the usage rules for the functions on the failing line (the model tends to resend the same
    code when it only sees the error)."""
    msg = 'That code fails:\n' + error + '\n'
    m = re.search(r'line (\d+)', error)
    lines = code.splitlines()
    if m and 0 < int(m.group(1)) <= len(lines):
        line = lines[int(m.group(1)) - 1]
        # the failing line and the lines that made its variables (e.g. the HoughLinesP call before the unpacking)
        names = set(re.findall(r'[A-Za-z_]\w*', line))
        near = [l for l in lines[:int(m.group(1))] if any(re.match(r'\s*' + re.escape(n) + r'\s*=', l) for n in names)]
        try:
            src = '\n'.join(near + [line])
            hints = code_context.pick_notes(src, src, k=3)
        except Exception:
            hints = []
        msg += 'The failing line: `' + line.strip() + '`\n'
        if hints:
            msg += 'Relevant rules:\n' + '\n'.join('- ' + h['note'] for h in hints) + '\n'
    return msg + 'Fix it. Reply with the full corrected code.'


def revise(code, request, question='', earlier=(), model=DEFAULT_MODEL, repair=3):
    """Change `code` as `request` asks (a follow-up such as "also return the area" or an error message).
    Returns dict(code, ok, attempts, log, seconds, summary, changed, checked)."""
    t0 = time.time()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        tree = ast.parse('')
    allowed = ALLOWED_IMPORTS | _imports(tree)
    fname, args = _target(code, question)
    # a whole script (reads an image path) is run on a synthetic image, but only if the original runs that way
    script_run = fname is None and run_script(code) == ''
    try:
        rules = code_context.rules(request, code, existing=True)
    except Exception:
        rules = ''
    hist = ''.join(f'- {e}\n' for e in list(earlier)[-4:])
    user = (f'Current code:\n```python\n{code}\n```\n\n' + (f'Earlier requests in this conversation:\n{hist}\n' if hist else '')
            + f'Change request:\n{request.strip()}\n' + ('\n' + rules if rules else ''))
    messages = [{'role': 'system', 'content': REVISE_SYSTEM}, {'role': 'user', 'content': user}]
    m = llm(model)
    n_code = len(m.tokenize(code.encode('utf-8')))
    max_tokens = min(4000, int(n_code * 1.4) + 400)
    if 2 * n_code + 1500 > 4096:                      # long lab script: prompt + full rewrite need more room
        m = llm(model, 8192)
    log, new, reply = [], code, ''
    for attempt in range(1 + repair):
        out = m.create_chat_completion(messages=messages, temperature=0.0 if attempt == 0 else 0.3,
                                       max_tokens=max_tokens, seed=attempt)
        reply = out['choices'][0]['message']['content']
        new = auto_fix(extract_code(reply))
        problems = static_check(new, fname, args, allowed)
        if not problems and new.strip() == code.strip():
            problems = ['the code is unchanged; make the requested change']
        if not problems and re.search(r'=\s*\.\.\.|\(\s*\.\.\.\s*\)|,\s*\.\.\.\s*[,)]', new):
            problems = ['the code contains "..." placeholders; write real values']
        if problems:
            error = '\n'.join(problems)
        elif fname:
            error = run_check(new, fname, args)
        else:
            error = run_script(new) if script_run else ''
        log.append(error or 'passed')
        if not error:
            break
        if attempt < repair:
            messages += [{'role': 'assistant', 'content': f'```python\n{new}\n```'},
                         {'role': 'user', 'content': repair_message(error, new)}]
    import difflib
    diff = [l for l in difflib.unified_diff(code.splitlines(), new.splitlines(), lineterm='', n=0)
            if l[:1] in '+-' and not l.startswith(('+++', '---'))]
    tail = reply.split('```')[-1].strip().splitlines()
    checked = ('ran on a synthetic input' if fname else
               'the script ran on a synthetic test image' if script_run else
               'syntax and OpenCV names only (the script needs your own files to run)')
    return dict(code=new, ok=log[-1] == 'passed', attempts=len(log), log=log, seconds=round(time.time() - t0, 1),
                summary=tail[0][:200] if tail else '', changed=diff, checked=checked)


def run_script(code, timeout=90):
    """Run a whole script as `python answer.py test.png` on a synthetic image (no windows: MPLBACKEND=Agg,
    imshow/waitKey disabled). Returns error text, or '' when it exits normally."""
    import os
    with tempfile.TemporaryDirectory() as d:
        Path(d, 'answer.py').write_text(code, encoding='utf-8')
        Path(d, 'make.py').write_text(PROBE.split('ns = {}')[0] + '\ncv2.imwrite("test.png", picture(480, 640))\n',
                                      encoding='utf-8')
        Path(d, 'sitecustomize.py').write_text('import cv2\ncv2.imshow = lambda *a, **k: None\n'
                                               'cv2.waitKey = lambda *a, **k: -1\n', encoding='utf-8')
        env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=d)
        try:
            subprocess.run([sys.executable, 'make.py'], cwd=d, capture_output=True, timeout=60)
            r = subprocess.run([sys.executable, 'answer.py', 'test.png'], cwd=d, capture_output=True, text=True,
                               timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            return f'the script did not finish within {timeout} s'
    if r.returncode == 0:
        return ''
    lines = [l for l in r.stderr.strip().splitlines() if l.strip() and 'Warning' not in l]
    where = [l.strip() for l in lines if 'answer.py' in l]
    return (where[-1] + '\n' if where else '') + (lines[-1] if lines else f'exit code {r.returncode}')


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    opts = dict(a[2:].split('=', 1) if '=' in a else (a[2:], True) for a in argv if a.startswith('--'))
    q = Path(args[0]).read_text(encoding='utf-8') if args and Path(args[0]).is_file() else ' '.join(args)
    r = generate(q, model=opts.get('model', DEFAULT_MODEL))
    header = (f"# {'Checked' if r['ok'] else 'NOT verified, showing the tested planner script instead'}: "
              f"{r['source']}, {r['attempts']} attempt(s), {r['seconds']} s\n")
    text = header + r['code'] + '\n'
    if 'out' in opts:
        Path(opts['out']).write_text(text, encoding='utf-8'); print('code ->', opts['out'])
    else:
        print(text)


if __name__ == '__main__':
    main(sys.argv[1:])
