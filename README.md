# ChatSheet of OpenCV (cvassist)

Offline OpenCV / computer-vision study assistant. Answers theory questions, plans and writes code for
lab-style tasks, and answers MCQs from a knowledge base built from the lab manuals (Labs 01 and 03-09), with page
or section refs. `cvassist manual` prints any manual section word for word, with its code.

## Install

Requires Python 3.10 or newer.

```bash
pip install cvassist
cvassist setup        # downloads the model files once; also happens on the first command
cvassist check
```

If Windows says `cvassist` is "not recognized", pip put the command in a folder that is not on PATH (common with
user installs, the Microsoft Store Python and uv Pythons). Run this once instead:

```bash
python -m cvassist setup
```

It adds that folder to your user PATH and downloads the models; open a new terminal and `cvassist` works.
(`python -m cvassist <command>` always works too. `uv tool install cvassist` or `pipx install cvassist` also put the
command on PATH.)

pip cannot download models during install, so the first `cvassist` command (or `cvassist setup`) fetches them,
one by one, smallest first:

| Model | Size | Used by |
|---|---|---|
| answer re-ranker (MiniLM) | 16 MB | `ask` |
| MCQ reader (DeBERTa-v3-base) | 197 MB | `mcq` |
| code model (Qwen2.5-Coder 1.5B, Q4_K_M) | 1.1 GB | `code` |

It also installs the `llama-cpp-python` runtime for `code` from prebuilt CPU wheels (no compiler needed).
Each download is independent: if the big code model fails on a slow connection, or you press Ctrl+C, the small
ones still work, and `cvassist setup` resumes it from where it stopped. Every file is checked by SHA-256.

The knowledge base ships inside the package. The two small models come from this repo's
[GitHub release](https://github.com/AbdulRahmanAzam/ChatSheet-of-OpenCV/releases/tag/models-v1), the code model
from [Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF). They go
into a per-user cache folder (`%LOCALAPPDATA%\cvassist` on Windows, `~/.cache/cvassist` on Linux, `~/Library/Caches/cvassist` on
macOS). Set `CVASSIST_HOME` to use another folder.


### From GitHub

Install the latest code straight from GitHub (no PyPI needed):

```bash
pip install "git+https://github.com/AbdulRahmanAzam/ChatSheet-of-OpenCV.git"
```

Or clone it to read and change the code:

```bash
git clone https://github.com/AbdulRahmanAzam/ChatSheet-of-OpenCV.git
cd ChatSheet-of-OpenCV
pip install -e .
```

The ZIP from GitHub's "Code > Download ZIP" button works the same way: unzip it, then `pip install .` in that folder.

## Use

```bash
cvassist help
cvassist ask "Why do we blur before Canny?"
cvassist mcq "Question? A) .. B) .. C) .. D) .."
cvassist plan "Count coins using Hough circles" --out plan.md --script solution.py
cvassist search "ratio test"
cvassist lab                      # every lab task (Labs 01-09); cvassist lab L09-T02 --save = tested solution
cvassist recipe                   # focused tested scripts: yolov3, ssd, retinanet, pose, calibrate, ...
cvassist ask "run yolov3 on an image"   # picks the lab task or focused script by itself
```

Follow-up questions use the earlier ones, until `cvassist new` (or 2 hours idle):

```bash
cvassist ask "What is Otsu thresholding?"
cvassist ask "how does it choose the threshold?"   # "it" = Otsu thresholding
cvassist lab L05-T07
cvassist ask "also print the area of every coin"   # changes that script (code model)
cvassist chat                                      # interactive: question after question
```



Full guide: [HOW_TO_USE.md](HOW_TO_USE.md).
