"""Import the typed lab manuals (Markdown) into the knowledge base.

The course manuals are image-only PDFs; each page was typed out by hand into a .md file (Labs 01, 03-09 and the
Lab 03 notebook). This script:

1. copies the .md files into outputs/cv_knowledge_base/manuals/ (shipped with the package), when a source
   folder is given or found;
2. splits every manual into sections (heading path, prose, code blocks) -> records/manual_sections.jsonl;
3. exposes facts(): one atomic statement per bullet, sentence and table row, used by build_content.py.

    python work/build_manuals.py [path/to/manuals]     # default source: $CVASSIST_MANUALS_SRC, else the course folder
"""
from pathlib import Path
import json, os, re, shutil, sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cvpaths import KB  # noqa: E402

DEST = KB / 'manuals'
DEFAULT_SRC = Path.home() / 'VS Code' / 'PROJECTS' / '01 Academic Projects' / 'Computer Vision' / 'manuals'
SKIP_TITLES = re.compile(r'^(contents|table of contents)$', re.I)


def copy_sources(src: Path) -> int:
    files = sorted(p for p in src.glob('*.md') if p.name.lower() != 'readme.md')
    if not files:
        return 0
    DEST.mkdir(parents=True, exist_ok=True)
    for p in files:
        shutil.copyfile(p, DEST / p.name)
    if (src / 'README.md').exists():
        shutil.copyfile(src / 'README.md', DEST / 'README.md')
    return len(files)


def doc_name(path: Path) -> str:
    return path.stem                                     # 'Lab 07 Manual', 'Lab 03 Geometric Transformation Notebook'


def strip_number(title: str) -> str:
    return re.sub(r'^\d+(\.\d+)*\.?\s+', '', title).strip()


def sections(path: Path) -> list:
    """Split one manual into sections. Headings inside code fences are code comments, not headings."""
    doc = doc_name(path)
    out, stack, cur = [], [], None
    fence, code_lang, code_buf, indent = None, '', [], 0

    def new(title, level):
        nonlocal cur, stack
        stack = [s for s in stack if s[0] < level] + [(level, title)]
        cur = dict(doc=doc, title=title, level=level, path=[t for _, t in stack], prose=[], code=[])
        out.append(cur)

    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.rstrip()
        stripped = line.lstrip()
        m = re.match(r'^(`{3,})(\w*)', stripped)
        if fence is None and m:
            fence, code_lang, code_buf = m.group(1), m.group(2) or 'text', []
            indent = len(line) - len(stripped)
            continue
        if fence is not None:
            if stripped.startswith(fence) and stripped.strip('`') == '':
                if cur is None:
                    new(doc, 1)
                code = '\n'.join(l[indent:] if l[:indent].strip() == '' else l for l in code_buf).strip('\n')
                if code_lang == 'text' and 0 < len(code.splitlines()) <= 3:
                    cur['prose'] += [f'`{l.strip()}`' for l in code.splitlines()]    # a format line, not code
                else:
                    cur['code'].append(dict(lang=code_lang, code=code))
                    cur['prose'].append(f'[code block {len(cur["code"])}]')
                fence = None
            else:
                code_buf.append(line)
            continue
        h = re.match(r'^(#{1,6})\s+(.*)$', line)
        if h:
            new(h.group(2).strip(), len(h.group(1)))
            continue
        if cur is None:
            new(doc, 1)
        cur['prose'].append(line)

    records = []
    for n, s in enumerate(out, 1):
        text = '\n'.join(s['prose']).strip()
        text = re.sub(r'\n{3,}', '\n\n', text)
        if SKIP_TITLES.match(strip_number(s['title'])) or (not s['code'] and len(re.sub(r'\W', '', text)) < 20):
            continue
        slug = re.sub(r'[^a-z0-9]+', '_', doc.lower()).strip('_')
        records.append(dict(id=f'{slug}#{n:03d}', doc=doc, title=strip_number(s['title']), heading=s['title'],
                            path=[strip_number(t) for t in s['path']], level=s['level'], text=text, code=s['code'],
                            source_file=f'manuals/{path.name}', scope='core'))
    return records


def all_sections() -> list:
    out = []
    for p in sorted(DEST.glob('*.md')):
        if p.name.lower() != 'readme.md':
            out += sections(p)
    return out


# ---------------------------------------------------------------- atomic facts
def clean(text: str) -> str:
    """Markdown/LaTeX to plain words: keep the content, drop the markup."""
    t = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)                 # links
    t = re.sub(r'<(https?://[^>]+)>', r'\1', t)
    t = t.replace('**', '').replace('__', '')
    t = re.sub(r'(?<!\w)\*(?!\s)([^*]+?)\*(?!\w)', r'\1', t)          # *italic*
    t = t.replace('`', '')
    t = re.sub(r'\\begin\{[bp]?matrix\}(.*?)\\end\{[bp]?matrix\}',                  # matrix -> [[a, b], [c, d]]
               lambda m: '[[' + '], ['.join(', '.join(c.strip() for c in row.split('&'))
                                             for row in re.split(r'\\\\', m.group(1))) + ']]', t)
    t = re.sub(r'\\(mathbf|mathrm|text|hat|tilde)\{([^}]*)\}', r'\2', t)
    t = re.sub(r'\\(lambda|epsilon|theta|sigma|mu|alpha|beta|rho|nabla|min|max|sum|cdot|times|lVert|rVert|mid|left|right|sqrt)',
               lambda m: {'lambda': 'λ', 'epsilon': 'ε', 'theta': 'θ', 'sigma': 'σ', 'mu': 'μ', 'alpha': 'α',
                          'beta': 'β', 'rho': 'ρ', 'nabla': '∇', 'cdot': '·', 'times': '×', 'mid': '|',
                          'sqrt': 'sqrt'}.get(m.group(1), ' ' if m.group(1) in ('left', 'right') else m.group(1)), t)
    t = t.replace('$', '')
    return re.sub(r'\s+', ' ', t).strip()


# Figure/output descriptions, and whole-line italic captions that restate a figure ("*Input Image -> ... *").
FIGURE = re.compile(r'^\s*\*?\[(Figure|Output)\b|^\s*\*[^*(\[\s][^*]*\*\s*$', re.I)
GENERIC = re.compile(r'^(explanation|working mechanism|description|definition|summary|example|explanation|steps|'
                     r'key steps.*|mathematical (foundation|core)|parameters.*)$', re.I)
NOTE = re.compile(r'^\s*\*\((.*)\)\*\s*$')


def statements(sec: dict) -> list:
    """(statement, kind) pairs from one section's prose: bullets, numbered steps, sentences and table rows."""
    title = sec['title']
    if GENERIC.match(title) and len(sec['path']) >= 2:          # 'Working Mechanism' -> 'HOG - Working Mechanism'
        title = f"{sec['path'][-2]} - {title}"
    out, header, para = [], None, []

    def flush():
        if para:
            text = ' '.join(clean(x) + (':' if x.rstrip().endswith(':') else '') for x in para)
            for s in re.split(r'(?<=[.!?])\s+(?=[A-Z(])', text):
                if len(s.split()) >= 4:
                    out.append((s, 'sentence'))
            para.clear()

    for line in sec['text'].splitlines():
        s = line.strip()
        if not s or s.startswith('[code block') or s == '---':
            flush(); header = None if not s.startswith('|') else header
            continue
        if s.startswith('$$') or re.fullmatch(r'`[^`]+`', s):     # a formula / format line belongs to the line before
            flush()
            formula = clean(s)
            lead_in = out and re.search(r'(:|\b(as|is|by|are|follows|given|be))\W*$', out[-1][0].rstrip(), re.I)
            if out and (lead_in or len(out[-1][0].split()) <= 8):
                out[-1] = (out[-1][0].rstrip(' :.') + ': ' + formula, out[-1][1])
            else:
                out.append((formula, 'formula'))
            continue
        if FIGURE.match(s) or NOTE.match(s) or s.startswith('>'):
            flush()
            continue
        if s.startswith('|'):
            flush()
            cells = [clean(c) for c in s.strip('|').split('|')]
            if all(re.fullmatch(r':?-{2,}:?', c.replace(' ', '')) for c in cells if c):
                continue
            if header is None:
                header = cells
                continue
            pairs = [f'{h}: {c}' for h, c in zip(header, cells) if c and c != '–' and h]
            if pairs:
                out.append(('; '.join(pairs), 'table_row'))
            continue
        header = None
        b = re.match(r'^([-*•]|\d+[.)]|[a-z][.)])\s+(.*)$', s)
        if b:
            flush()
            item = clean(b.group(2))
            if len(item.split()) >= 2:
                out.append((item, 'bullet'))
            continue
        para.append(s)
    flush()

    facts = []
    for st, kind in out:
        st = st.rstrip(':').strip()
        if not st or len(st) < 12 or len(re.findall(r'\b[A-Za-z]{3,}\b', st)) < 3:   # skip bare formulas
            continue
        # Short or context-free statements get the section title, so "Uses VGG16 backbone" says what uses it.
        low = st.lower()
        title_words = {w for w in re.findall(r'[a-z0-9]+', title.lower()) if len(w) > 2}
        if kind in ('bullet', 'table_row') or not (title_words & set(re.findall(r'[a-z0-9]+', low))):
            if not low.startswith(title.lower()):
                st = f'{title}: {st}'
        facts.append(st if st.endswith(('.', '?', '!', ')')) or kind == 'table_row' else st + '.')
    return facts


def ref(sec: dict) -> str:
    return f"md:{sec['doc']}|{' > '.join(sec['path'][1:]) or sec['title']}"


def facts() -> list:
    """(source ref, topic id, statement, note) tuples, like facts_manuals.FACTS."""
    seen, out = set(), []
    for sec in all_sections():
        comments = [c.strip() for b in sec['code'] if b['lang'] == 'python'
                    for c in re.findall(r'#\s*(.+)', b['code']) if len(c.split()) >= 5]
        for st in statements(sec) + [f"{sec['title']} (code comment): {c}" for c in comments]:
            key = re.sub(r'\W+', ' ', st.lower())
            if key not in seen:
                seen.add(key)
                out.append((ref(sec), 'manual', st, ''))
    return out


def main(argv):
    src = Path(argv[0]) if argv else Path(os.environ.get('CVASSIST_MANUALS_SRC', DEFAULT_SRC))
    copied = copy_sources(src) if src.is_dir() else 0
    secs = all_sections()
    if not secs:
        sys.exit(f'no manuals in {DEST} (give the folder with the typed .md manuals)')
    (KB / 'records' / 'manual_sections.jsonl').write_text(
        ''.join(json.dumps(s, ensure_ascii=False) + '\n' for s in secs), encoding='utf-8')
    docs = sorted({s['doc'] for s in secs})
    n_code = sum(len(s['code']) for s in secs)
    bad = []
    import ast
    for s in secs:
        for i, c in enumerate(s['code'], 1):
            if c['lang'] == 'python':
                src_code = '\n'.join(l for l in c['code'].splitlines() if not l.lstrip().startswith(('%', '!')))
                try:
                    ast.parse(src_code)
                except SyntaxError as e:
                    bad.append(f"{s['id']} block {i}: {e.msg} line {e.lineno}")
    print(json.dumps({'copied': copied, 'manuals': len(docs), 'sections': len(secs), 'code_blocks': n_code,
                      'facts': len(facts()), 'python_blocks_not_parsing': bad}))
    if bad:
        sys.exit(1)


if __name__ == '__main__':
    main(sys.argv[1:])
