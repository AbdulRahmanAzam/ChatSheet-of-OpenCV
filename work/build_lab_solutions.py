"""Collect the lab-task solution scripts into the knowledge base.

Reads the task statements (work/eval/lab_tasks.txt) and one solution script per task
(outputs/cv_knowledge_base/lab_solutions/<ID>.py, conventions in CONVENTIONS.md there) and writes
records/lab_solutions.jsonl: id, lab, title, task text, test inputs, docstring, code.

Fails (exit 1) if a script is missing, does not compile, or has no docstring.

    python work/build_lab_solutions.py
"""
from pathlib import Path
import ast, json, re, sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cvpaths import KB  # noqa: E402

SRC = KB / 'lab_solutions'
TASKS = HERE / 'eval' / 'lab_tasks.txt'


def tasks():
    text = TASKS.read_text(encoding='utf-8')
    for m in re.finditer(r'^### (\S+) \| (\S+)\n(.*?)(?=^### |\Z)', text, re.S | re.M):
        yield m.group(1), m.group(2), m.group(3).strip()


def title_of(task_text, doc):
    first = doc.strip().splitlines()[0].strip() if doc.strip() else ''
    if first:
        return first.rstrip('.')
    head = re.split(r'(?<=[.!?])\s', task_text, 1)[0]
    return head.rstrip('.')


def main():
    rows, problems = [], []
    for tid, inputs, text in tasks():
        path = SRC / (tid.replace('-', '_') + '.py')
        if not path.exists():
            problems.append(f'{tid}: missing {path.name}')
            continue
        code = path.read_text(encoding='utf-8')
        try:
            doc = ast.get_docstring(ast.parse(code)) or ''
        except SyntaxError as e:
            problems.append(f'{tid}: does not compile ({e})')
            continue
        if not doc:
            problems.append(f'{tid}: no docstring')
        lab = int(tid[1:3])
        rows.append(dict(id=tid, lab=lab, file=path.name, title=title_of(text, doc), task=text,
                         test_inputs=inputs, doc=doc, code=code))
    out = KB / 'records' / 'lab_solutions.jsonl'
    out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    print(json.dumps({'lab_solutions': len(rows), 'problems': problems}))
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
