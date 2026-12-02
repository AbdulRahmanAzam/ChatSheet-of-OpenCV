# ChatSheet of OpenCV (cvassist)

Offline OpenCV / computer-vision study assistant. Answers theory questions, plans and writes code for
lab-style tasks, and answers MCQs from a knowledge base built from lab manuals (Labs 01-06), with page refs.

## Install

Requires Python 3.10 or newer.

```bash
pip install cvassist
cvassist setup        # downloads the model files once (about 213 MB); also happens on first use
cvassist check
```

If the `cvassist` command is not found, use `python -m cvassist <command>` instead.

The knowledge base ships inside the package. The model files are downloaded from this repo's
[GitHub release](https://github.com/AbdulRahmanAzam/ChatSheet-of-OpenCV/releases/tag/models-v1) into a per-user
cache folder (`%LOCALAPPDATA%\cvassist` on Windows, `~/.cache/cvassist` on Linux, `~/Library/Caches/cvassist` on
macOS). Set `CVASSIST_HOME` to use another folder.

Optional (experimental `code` command): `pip install "cvassist[code]"`, then download
`qwen2.5-coder-0.5b-instruct-q4_k_m.gguf` from
[Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF) into
`<cache folder>/models/qwen2.5-coder/`.

### From source

```bash
git clone https://github.com/AbdulRahmanAzam/ChatSheet-of-OpenCV.git
cd ChatSheet-of-OpenCV
pip install -e .
```

## Use

```bash
cvassist help
cvassist ask "Why do we blur before Canny?"
cvassist mcq "Question? A) .. B) .. C) .. D) .."
cvassist plan "Count coins using Hough circles" --out plan.md --script solution.py
cvassist search "ratio test"
```



Full guide: [HOW_TO_USE.md](HOW_TO_USE.md).
