"""cvassist: offline OpenCV study assistant. One entry point for every command.

    python cvassist.py help                 # what you can do, with examples
    python cvassist.py <command> --help     # details of one command
"""
from pathlib import Path
import argparse, os, re, sys

PKG = Path(__file__).resolve().parent
WORK = PKG / 'work' if (PKG / 'work').is_dir() else PKG.parent / 'work'   # pip install / repo checkout
sys.path.insert(0, str(WORK))
import cvpaths  # noqa: E402
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

HELP = r"""
cvassist - offline OpenCV / computer-vision study assistant (no internet, no big AI model)

COMMANDS
  ask      Answer a theory question, or plan + write code for a task          (main command)
  mcq      Answer multiple-choice questions: type them, paste them, or give a file
  plan     Full step-by-step plan for a task (every step: why, settings, code, warnings, manual facts)
  search   Look up topics in the knowledge base
  lab      The course lab tasks: list them, or one task with its complete tested solution (--save)
  recipe   Focused tested scripts for one operation: yolov3, ssd, retinanet, pose, calibrate ... (--save)
  manual   Read the lab manuals (Labs 01, 03-09) word for word: one section, a whole lab, or the contents
  code     EXPERIMENTAL: write new code for a custom "write solve(img) that ..." question
  chat     Interactive mode: ask question after question; follow-ups use the earlier answers
  new      Start a fresh conversation (forget the earlier questions and answers)
  history  Show the questions of the current conversation
  setup    Download the model files once (also happens on first use), smallest first:
             answer re-ranker 16 MB, MCQ reader 197 MB, code model 1.1 GB
           A download that fails or is stopped (Ctrl+C) is resumed next time; the others still work.
  check    Check that this machine has everything installed
  help     Show this help

EXAMPLES
  cvassist ask "Why do we blur before Canny edge detection?"
  cvassist ask "Why do we blur before Canny edge detection? answer in one line"
  cvassist ask "Explain watershed segmentation in 3 points"
  cvassist ask "How does Otsu thresholding work? with code"
  cvassist ask "Detect lane markings on the road using Hough lines" --out answer.md
  cvassist mcq "Why blur before Canny? A) more contrast B) reduce noise C) grayscale D) thicker edges"
  cvassist mcq                      (then paste one or many MCQs, press Enter twice)
  cvassist mcq mcqs.txt             (answers printed; add --out answers.md for a sheet file)
  cvassist plan "Count the coins using Hough circles" --out plan.md --script solution.py
  cvassist search "ratio test"
  cvassist ask "What replaces selective search in Faster R-CNN?"
  cvassist ask "Write code to calibrate a camera using checkerboard images"
  cvassist ask "run yolov3 on an image"      (single operations get a focused tested script)
  cvassist recipe                             (list of focused scripts; cvassist recipe ssd --save)
  cvassist lab 9                              (tasks of Lab 09; cvassist lab L09-T02 --save)
  cvassist manual "camera calibration"        (the manual's own section, with its code)
  cvassist manual --lab 9                     (the whole Lab 09 manual)
  cvassist manual                             (contents of every manual)
  cvassist check

FOLLOW-UP QUESTIONS (the conversation is remembered until  cvassist new  or 2 hours idle)
  cvassist ask "What is Otsu thresholding?"
  cvassist ask "how does it choose the threshold?"        (about Otsu: "it" = the previous subject)
  cvassist ask "in one line"                              (the previous question again, new format)
  cvassist lab L05-T07   then   cvassist ask "also print the area of every coin"   (changes that code)
  cvassist ask "it gives an error: ..."                   (fixes the previous code)
  Code changes use the code model (cvassist setup). Add --new to start fresh, --no-context to ignore the past.

HOW TO PHRASE AN ASK QUESTION
  Theory question  -> starts with what / why / how / explain / define / difference ...
  Task question    -> detect / count / segment / implement / "You are working on ..." ...
  Add to the question to control the answer:
     "in one line"   one sentence          "briefly"      answer + 2 points
     "in 3 points"   numbered list          "in detail"    everything
     "with code"     add runnable code      "only code"    just the code

MCQ FORMAT (when pasting or in a file; one blank line between questions)
  1. Why is the image blurred before applying Canny?
  A) To increase contrast
  B) To reduce noise that would create false edges
  C) To convert it to grayscale
  D) To make edges thicker
  Correct Answer: B          <- optional; if given, the sheet is marked right/wrong

Run  cvassist <command> --help  for the options of one command.
(If the cvassist command is not found, use:  python -m cvassist <command> ...)
"""


def ensure_models(names, required=True):
    """Download missing model files on first use."""
    from cvassist import download
    if all(download.installed(cvpaths.MODELS, n) for n in names):
        return True
    ok = download.download(cvpaths.MODELS, names)
    if not ok and required:
        sys.exit('The model files are missing. Connect to the internet and run:  cvassist setup')
    return ok


SETUP_MARK = '.first-setup-done'


def full_setup(force=False):
    """Every model, one by one, smallest first, plus the code-model runtime. A failure in one part never stops
    the others. Returns True if everything is installed."""
    from cvassist import download
    small = [n for n in download.ORDER if n != 'qwen2.5-coder']
    download.download(cvpaths.MODELS, small, force=force)
    runtime = download.install_llama()
    download.download(cvpaths.MODELS, ['qwen2.5-coder'], force=force)
    cvpaths.MODELS.mkdir(parents=True, exist_ok=True)
    (cvpaths.MODELS / SETUP_MARK).touch()
    left = download.missing(cvpaths.MODELS)
    print('\nSetup summary (' + str(cvpaths.MODELS) + '):', file=sys.stderr)
    for n in download.ORDER:
        print(f'  {download.MODELS[n].label:26s} {"OK" if n not in left else "NOT YET - run  cvassist setup  to resume"}',
              file=sys.stderr)
    print(f'  {"code runtime (llama.cpp)":26s} {"OK" if runtime else "NOT INSTALLED - code command unavailable"}',
          file=sys.stderr)
    return not left and runtime


def first_run():
    """On the very first command after pip install, fetch everything once (pip itself cannot download models)."""
    if not (cvpaths.MODELS / SETUP_MARK).exists():
        fix_path()
        print('First run: downloading the model files (one time). Press Ctrl+C to skip the current download; '
              'it resumes next time with  cvassist setup.\n', file=sys.stderr)
        full_setup()
        print(file=sys.stderr)


def fix_path():
    """Put the cvassist command on PATH (pip cannot do it during install)."""
    try:
        from cvassist import pathfix
        msg = pathfix.ensure_on_path()
    except Exception as e:
        msg = f'(could not check PATH: {e})'
    if msg:
        print('
' + msg + '
', file=sys.stderr)


def cmd_setup(a):
    fix_path()
    ok = full_setup(force=a.force)
    fix_path()
    if not ok:
        sys.exit(1)


def ensure_code_model():
    """Download the code model and install its runtime when missing. True when `code` can run."""
    from cvassist import download
    qwen = cvpaths.MODELS / 'qwen2.5-coder'
    if not (qwen.exists() and any(qwen.glob('*.gguf'))):
        download.download(cvpaths.MODELS, ['qwen2.5-coder'])
    if not (qwen.exists() and any(qwen.glob('*.gguf'))):
        print('The code model is not downloaded yet. Run  cvassist setup  (it resumes where it stopped).', file=sys.stderr)
        return False
    if not download.install_llama():
        print('The code model needs llama-cpp-python, which could not be installed on this system.', file=sys.stderr)
        return False
    return True


def emit(text, out, label='answer'):
    if out:
        Path(out).write_text(text, encoding='utf-8')
        print(f'{label} ->', out)
    else:
        print(text)


def start_fresh(a):
    if getattr(a, 'new', False):
        import session
        session.new()


def cmd_ask(a):
    ensure_models(['ms-marco-MiniLM-L-6-v2'], required=False)
    import converse
    start_fresh(a)
    q = Path(a.question).read_text(encoding='utf-8') if Path(a.question).is_file() else a.question
    emit(converse.ask(q, detail=a.detail, use_context=not a.no_context, ensure_code=ensure_code_model), a.out)


def cmd_new(a):
    import session
    session.new()
    print('Fresh conversation started: the next question will not use the earlier ones.')


def cmd_history(a):
    import converse
    print(converse.history())


def cmd_chat(a):
    ensure_models(['ms-marco-MiniLM-L-6-v2'], required=False)
    import converse
    start_fresh(a)
    converse.chat(ensure_code=ensure_code_model)


def read_pasted():
    """Read pasted MCQs from the terminal until an empty line follows a complete question (or Ctrl+Z / Ctrl+D)."""
    print('Paste or type the MCQ(s): question line, then options A) B) C) D) (a "Correct Answer: X" line is optional).\n'
          'Press Enter on an empty line twice to get the answers.\n', file=sys.stderr)
    lines, blanks = [], 0
    while True:
        try:
            line = input()
        except EOFError:
            break
        blanks = blanks + 1 if not line.strip() else 0
        if blanks >= 2 and any(l.strip() for l in lines):
            break
        lines.append(line)
    return '\n'.join(lines)


def cmd_mcq(a):
    import quiz
    source = ' '.join(a.text) if a.text else ''
    if source and Path(source).is_file():                       # a file of questions
        if a.out:
            ensure_models(['nli-deberta-v3-base'])
            quiz.main([source, '--out=' + a.out] + (['--model=' + a.model] if a.model else []))
            return
        items = quiz.load(source)
    else:                                                       # typed inline, or pasted
        text = quiz.split_inline(source) if source else read_pasted()
        items = quiz.parse_text(text)
    if not items:
        sys.exit('No question with options found. Format:  Question?  A) ...  B) ...  C) ...  D) ...  (see: cvassist help)')
    ensure_models(['nli-deberta-v3-base'])
    print('Loading the answer model ...', file=sys.stderr)
    quiz.answer_terminal(items)


def cmd_plan(a):
    ensure_models(['ms-marco-MiniLM-L-6-v2'], required=False)
    import ask
    q = Path(a.task).read_text(encoding='utf-8') if Path(a.task).is_file() else a.task
    kind, rec = ask.route(q)
    if kind:                                  # a course lab task or a focused recipe: complete, tested script
        text = ask.answer(q)
        if a.out:
            Path(a.out).write_text(text, encoding='utf-8')
            print('plan ->', a.out)
        else:
            print(text)
        if a.script:
            import recipes
            Path(a.script).write_text(recipes.adapt(rec, q) if kind == 'recipe' else rec['code'], encoding='utf-8')
            print('script ->', a.script)
        return
    import planner
    argv = [a.task] + (['--out=' + a.out] if a.out else []) + (['--script=' + a.script] if a.script else [])
    planner.main(argv)


def cmd_lab(a):
    import labtasks
    words = ' '.join(a.which).strip()
    if not words:
        print(labtasks.listing())
        return
    if re.fullmatch(r'\d{1,2}', words):                 # "cvassist lab 5": every task of that lab
        recs = [r for r in labtasks.records() if r['lab'] == int(words)]
        if not recs:
            sys.exit(f'No lab {words}. Run  cvassist lab  for the list.')
        print('\n'.join(f"- `{r['id']}` {r['title']}" for r in recs))
        return
    q = words if re.search(r'[a-z]', words, re.I) else 'lab ' + words.replace(' ', ' task ', 1)
    rec = labtasks._ref(q) or labtasks._ref('lab ' + words)
    if rec is None:
        ensure_models(['ms-marco-MiniLM-L-6-v2'], required=False)
        import ask
        rec = ask.lab_task(words)
    if rec is None:
        sys.exit('No lab task matches. Run  cvassist lab  for the list (ids like L05-T03, or "5 3").')
    text = labtasks.answer(rec, words)
    import converse
    converse.record('lab', words, rec, text)
    if a.out:
        Path(a.out).write_text(text, encoding='utf-8')
        print('answer ->', a.out)
    else:
        print(text)
    if a.save:
        Path(rec['file']).write_text(rec['code'], encoding='utf-8')
        print('script ->', rec['file'], file=sys.stderr)


def cmd_recipe(a):
    import recipes
    words = ' '.join(a.which).strip()
    if not words:
        print(recipes.listing())
        return
    rec = recipes.by_id(words.lower().replace(' ', '_').replace('-', '_'))
    if rec is None:
        ensure_models(['ms-marco-MiniLM-L-6-v2'], required=False)
        import ask
        rr = ask.reranker()
        found = recipes.match(words, rr.scores if rr else None)
        rec = found[0] if found else None
    if rec is None:
        sys.exit('No recipe matches. Run  cvassist recipe  for the list.')
    text = recipes.answer(rec, '' if recipes.by_id(words) else words)
    import converse
    converse.record('recipe', words, rec, text)
    if a.out:
        Path(a.out).write_text(text, encoding='utf-8')
        print('answer ->', a.out)
    else:
        print(text)
    if a.save:
        Path(rec['id'] + '.py').write_text(recipes.adapt(rec, words), encoding='utf-8')
        print('script ->', rec['id'] + '.py', file=sys.stderr)


def cmd_search(a):
    sys.path.insert(0, str(cvpaths.KB))
    import search
    results = search.search(a.query, limit=a.limit)
    if not results:
        print('Nothing found. Try other words, or use: cvassist ask "your question"')
    for r in results:
        rec = r['record']
        text = (rec.get('answer') or rec.get('statement') or rec.get('text') or rec.get('summary') or '')[:300]
        print(f"- [{r['kind']}] {r['title']}" + ('' if text.strip() == str(r['title']).strip() else f'\n  {text}') + '\n')


def cmd_manual(a):
    ensure_models(['ms-marco-MiniLM-L-6-v2'], required=False)
    import ask
    text = ask.manual_lookup(' '.join(a.query), lab=a.lab)
    if a.out:
        Path(a.out).write_text(text, encoding='utf-8')
        print('manual text ->', a.out)
    else:
        print(text)


def cmd_code(a):
    if not ensure_code_model():
        sys.exit(1)
    if a.model:                                   # benchmarking another model file: no conversation memory
        import codegen
        codegen.main([a.question] + (['--out=' + a.out] if a.out else []) + ['--model=' + a.model])
        return
    import converse
    start_fresh(a)
    q = Path(a.question).read_text(encoding='utf-8') if Path(a.question).is_file() else a.question
    emit(converse.code(q, use_context=not a.no_context), a.out, 'code')


def cmd_check(a):
    ok = True
    print(f'Python {sys.version.split()[0]}', 'OK' if sys.version_info >= (3, 10) else 'TOO OLD (need 3.10+)')
    for mod, need in [('numpy', ''), ('cv2', '4.x (not 5.x)'), ('matplotlib', ''), ('onnxruntime', ''), ('tokenizers', '')]:
        try:
            m = __import__(mod)
            v = getattr(m, '__version__', '?')
            bad = mod == 'cv2' and not v.startswith('4.')
            print(f'  {mod:12s} {v:10s} {"WRONG VERSION, need " + need if bad else "OK"}')
            ok &= not bad
        except Exception as e:
            print(f'  {mod:12s} MISSING  -> pip install --upgrade cvassist'); ok = False
    for name, path, needed_for in [
        ('knowledge base', cvpaths.KB / 'records' / 'facts.jsonl', 'everything'),
        ('MCQ reader', cvpaths.MODELS / 'nli-deberta-v3-base' / 'model_quint8_avx2.onnx', 'mcq'),
        ('answer re-ranker', cvpaths.MODELS / 'ms-marco-MiniLM-L-6-v2' / 'model_quantized.onnx', 'ask (better answers)'),
    ]:
        print(f'  {name:18s} {"OK" if path.exists() else "MISSING (" + str(path) + ")  -> cvassist setup"}   needed for: {needed_for}')
        ok &= path.exists()
    from cvassist import download
    code_dir = cvpaths.MODELS / 'qwen2.5-coder'
    gguf = list(code_dir.glob('*.gguf')) if code_dir.exists() else []
    print(f'  {"code model":18s} {"OK" if gguf else "MISSING  -> cvassist setup"}   needed for: code')
    print(f'  {"code runtime":18s} {"OK" if download.llama_installed() else "MISSING  -> cvassist setup"}   needed for: code')
    if ok:
        import ask
        print('\nTest answer:', ask.answer('What is HOG? in one line').strip()[:150])
    print('\nAll set.' if ok else '\nFix the items above, then run  cvassist check  again.')


def main(argv=None):
    p = argparse.ArgumentParser(prog='cvassist', add_help=False,
                                description='Offline OpenCV study assistant. Run "cvassist help" for examples.')
    sub = p.add_subparsers(dest='command')

    s = sub.add_parser('ask', help='answer a theory question or plan + code a task',
                       description='Theory question -> written answer from the course knowledge base. '
                                   'Task -> approach, steps and complete code. Add "in one line", "briefly", '
                                   '"in 3 points", "in detail", "with code" or "only code" to the question.')
    s.add_argument('question', help='the question in quotes, or a .txt file containing it')
    s.add_argument('--out', help='save the answer to this file (e.g. answer.md) instead of printing it')
    s.add_argument('--detail', action='store_true', help='tasks: full plan with settings, warnings and manual facts per step')
    s.add_argument('--new', action='store_true', help='start a fresh conversation first (forget earlier questions)')
    s.add_argument('--no-context', action='store_true', help='answer this question on its own, ignoring earlier ones')
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser('mcq', help='answer multiple-choice questions (typed, pasted or from a file)',
                       description='Three ways: (1) type it inline: cvassist mcq "Question? A) .. B) .. C) .. D) .."  '
                                   '(2) run "cvassist mcq" alone and paste one or many questions, then press Enter twice  '
                                   '(3) give a .txt file. Answers are printed with the fact they rely on. A "Correct '
                                   'Answer: X" line is hidden from the engine and only used to mark it right/wrong.')
    s.add_argument('text', nargs='*', help='the question with its options in quotes, or a .txt file; leave empty to paste')
    s.add_argument('--out', help='with a file: save a markdown answer sheet instead of printing')
    s.add_argument('--model', help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_mcq)

    s = sub.add_parser('plan', help='full step-by-step plan for a task',
                       description='Detailed plan: method, every step with reason, settings, code, warnings and manual '
                                   'pages, plus the full script.')
    s.add_argument('task', help='the task in quotes, or a .txt file containing it')
    s.add_argument('--out', help='save the plan (markdown) to this file')
    s.add_argument('--script', help='also save the runnable Python script to this file')
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser('lab', help='the course lab tasks: list them, or show one with its complete tested solution',
                       description='No words: the list of all lab tasks. A lab number: its tasks. An id ("L05-T03", '
                                   '"5 3", "7 q1e") or the task wording: approach, written answers and full script.')
    s.add_argument('which', nargs='*', help='e.g. L05-T03, "5 3", "lab 7 q2", or words of the task')
    s.add_argument('--save', action='store_true', help='also save the solution script in the current folder')
    s.add_argument('--out', help='save the answer (markdown) to this file')
    s.set_defaults(fn=cmd_lab)

    s = sub.add_parser('recipe', help='focused tested scripts for single operations (YOLOv3, SSD, calibration, ...)',
                       description='No words: the list of recipes. An id ("yolov3") or words ("run ssd on an image"): '
                                   'the script with how it works and how to run it.')
    s.add_argument('which', nargs='*', help='e.g. yolov3, calibrate, or words describing the operation')
    s.add_argument('--save', action='store_true', help='also save the script in the current folder')
    s.add_argument('--out', help='save the answer (markdown) to this file')
    s.set_defaults(fn=cmd_recipe)

    s = sub.add_parser('search', help='look up topics in the knowledge base')
    s.add_argument('query')
    s.add_argument('--limit', type=int, default=5)
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser('manual', help='read the lab manuals: a section, a whole lab, or the list of sections',
                       description='Prints the manual text exactly as written (with its code). No words: list of all '
                                   'sections. Words: the best-matching section. --lab N: the whole manual of lab N.')
    s.add_argument('query', nargs='*', help='what to look up, e.g. "camera calibration" or "faster r-cnn"')
    s.add_argument('--lab', help='print the whole manual of this lab number (1, 3-9)')
    s.add_argument('--out', help='save to this file instead of printing')
    s.set_defaults(fn=cmd_manual)

    s = sub.add_parser('code', help='EXPERIMENTAL: new code for a custom question (needs the optional code model)',
                       description='Writes code for a question like: Write solve(img) that ... returns ... . The code is '
                                   'checked and repaired; if it still fails, the tested planner script is shown instead. '
                                   'About 70%% of new custom tasks come out fully correct: always test the code. A '
                                   'follow-up like "also return the area" changes the previous code.')
    s.add_argument('question')
    s.add_argument('--out', help='save the code to this file')
    s.add_argument('--new', action='store_true', help='start a fresh conversation first')
    s.add_argument('--no-context', action='store_true', help='write new code, ignoring the earlier conversation')
    s.add_argument('--model', help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_code)

    s = sub.add_parser('chat', help='interactive mode: question after question, follow-ups remembered',
                       description='Type questions one after another. Follow-ups ("how does it work?", "in one line", '
                                   '"also print the area") use the earlier questions and answers. /code <question> '
                                   'writes new code, /new starts fresh, /history lists the conversation, /exit quits.')
    s.add_argument('--new', action='store_true', help='start a fresh conversation first')
    s.set_defaults(fn=cmd_chat)

    s = sub.add_parser('new', help='start a fresh conversation (forget earlier questions and answers)')
    s.set_defaults(fn=cmd_new)

    s = sub.add_parser('history', help='show the questions of the current conversation')
    s.set_defaults(fn=cmd_history)

    s = sub.add_parser('setup', help='download the model files (once)')
    s.add_argument('--force', action='store_true', help='download again even if present')
    s.set_defaults(fn=cmd_setup)

    s = sub.add_parser('check', help='check that this machine has everything installed')
    s.set_defaults(fn=cmd_check)
    sub.add_parser('help', help='show help with examples')

    args = p.parse_args(argv)
    if args.command in (None, 'help'):
        print(HELP)
        return
    if args.command not in ('setup', 'check', 'new', 'history'):
        first_run()
    args.fn(args)


if __name__ == '__main__':
    main()
