"""Grade codegen.revise on the code-change tasks in work/eval/revise_tasks.py.

    python work/eval_revise.py             (dev, tasks 1-4)
    python work/eval_revise.py --holdout   (frozen tasks 5-8: run once)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'eval'))
import codegen  # noqa: E402
import revise_tasks as R  # noqa: E402


def grade(code, task):
    ns = {}
    try:
        exec(compile(code, 'answer.py', 'exec'), ns)
        r = ns['solve'](*task['make']())
        return 'PASS' if task['check'](r) else 'WRONG ANSWER: ' + repr(r)[:120]
    except Exception as e:
        return f'ERROR: {type(e).__name__}: {str(e)[:120]}'


def main(argv):
    tasks = R.HOLDOUT if '--holdout' in argv else R.DEV
    ok = 0
    for t in tasks:
        r = codegen.revise(t['base'], t['request'], question='Write solve(img) that ...')
        v = grade(r['code'], t)
        ok += v == 'PASS'
        print(f"{t['id']:18s} {'PASS' if v == 'PASS' else 'fail'} attempts={r['attempts']} {r['seconds']}s "
              f"changed={len(r['changed'])} lines  {'' if v == 'PASS' else v}", flush=True)
    print(f"\n{'hold-out' if '--holdout' in argv else 'dev'}: {ok}/{len(tasks)} revisions correct")


if __name__ == '__main__':
    main(sys.argv[1:])
