# cvassist: how to use it

Offline OpenCV / computer-vision study assistant. No internet needed after setup, no large AI model.
It answers theory questions, plans and writes code for lab-style tasks, and answers MCQs, all from a
knowledge base built from the course lab manuals (Labs 01-06), with page references.

## First thing to run

Open a terminal **in this folder** and run:

```text
cvassist help
```

It lists every command with examples. For the options of one command: `cvassist ask --help`.

> In **PowerShell** type `.\cvassist` instead of `cvassist` (PowerShell does not run files from the current
> folder by name). In **cmd** plain `cvassist` works. Anywhere: `python -m cvassist help`.

## Setup on a new computer (once)

1. Install **Python 3.10, 3.11 or 3.12** (tick "Add Python to PATH" on Windows).
2. Copy this whole folder, **including `models/` and `outputs/`**.
3. In a terminal in this folder:

   ```text
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt        (Windows)
   .venv/bin/python -m pip install -r requirements.txt                (macOS / Linux)
   ```

4. Check everything: `cvassist check` (on macOS / Linux: `.venv/bin/python -m cvassist check`).
   Every line should say OK; it ends with "All set."

Needed in `models/`: `nli-deberta-v3-base` (MCQs, 0.24 GB) and `ms-marco-MiniLM-L-6-v2` (better answers, 23 MB).
OpenCV must be version 4.x (`check` warns if it is not).

## The commands

| Command | Use it for | Example |
|---|---|---|
| `ask` | Theory questions **and** tasks (main command) | `cvassist ask "Why do we blur before Canny?"` |
| `mcq` | Multiple-choice questions: typed, pasted or in a file | `cvassist mcq "Question? A) .. B) .. C) .. D) .."` |
| `plan` | Long, detailed plan for a task + script file | `cvassist plan "Count coins using Hough circles" --out plan.md --script solution.py` |
| `search` | Quick lookup in the knowledge base | `cvassist search "ratio test"` |
| `lab` | The course lab tasks (Labs 01-09, 55 tasks): list, or one task with approach, written answers and its complete tested script | `cvassist lab`, `cvassist lab 9`, `cvassist lab L05-T07 --save`, `cvassist lab 7 q1e` |
| `recipe` | Focused tested script for one operation (YOLOv3, SSD, RetinaNet, Faster R-CNN, pose, calibration, undistort, SfM, COLMAP, HSV mask, Hough, SIFT/ORB, LBP/HOG/GLCM, k-means, siamese, ...) | `cvassist recipe`, `cvassist recipe retinanet --save` |
| `manual` | The lab manual text word for word (Labs 01, 03-09): one section, a whole lab, or the contents | `cvassist manual "camera calibration"`, `cvassist manual --lab 8`, `cvassist manual` |
| `code` | EXPERIMENTAL new code for a custom question | `cvassist code "Write solve(img) that returns the number of coins"` |
| `chat` | Interactive mode: question after question, follow-ups remembered (`/code`, `/new`, `/history`, `/exit`) | `cvassist chat` |
| `new` / `history` | Start a fresh conversation / list the current one | `cvassist new`, `cvassist history` |
| `check` | Is this machine set up correctly? | `cvassist check` |

`ask` and `plan` recognise a lab task ("lab 5 task 7", or its wording) and single operations ("run SSD on an image")
by themselves and answer with the tested script.

Add `--out file.md` to `ask`, `mcq`, `plan`, `lab` or `recipe` to save the answer to a file (open it in VS Code and press
Ctrl+Shift+V to read it formatted).

## Follow-up questions (conversation memory)

`ask`, `code`, `lab`, `recipe` and `chat` remember the conversation, so you can refer back to the previous answer:

```bash
cvassist ask "What is Otsu thresholding?"
cvassist ask "how does it choose the threshold?"     # "it" = Otsu thresholding
cvassist ask "in one line"                            # the previous question again, in a new format
cvassist lab L05-T07
cvassist ask "also print the area of every coin"      # the code model changes the lab script
cvassist ask "it gives an error: ..."                 # fixes the previous code
cvassist new                                          # forget everything and start fresh
```

- The conversation lasts until `cvassist new` (or `--new` on a command), or until it has been idle for 2 hours
  (set `CVASSIST_SESSION_IDLE` to another number of minutes). It is stored in `session.json` in the cvassist cache
  folder; `cvassist history` lists it.
- Every follow-up answer starts with a line showing how it was understood, e.g.
  `Follow-up about "Otsu thresholding": understood as "how does Otsu thresholding choose the threshold?"`.
- A question that stands on its own is answered on its own: a follow-up needs a sign such as "it", "its", "them",
  "also", "now", "instead", "in one line", or an error message. Add `--no-context` to ignore the conversation.
- Code changes use the code model (`cvassist setup`). The changed code is run on a synthetic input (a short function)
  or a synthetic test image (a whole lab script) before it is shown; a change to a long lab script takes 1-3 minutes.

## Writing `ask` questions

**Theory question** (starts with what / why / how / explain / define / difference): you get the answer, an
explanation, key points with manual pages, common mistakes, and code for "how to" questions.

**Task** (detect / count / segment / implement / "You are working on ..."): you get the approach, numbered steps
with the reason for each, the complete runnable code, and its limitations. Numbers in the task become settings
(K=4, 25x25, 45 degrees, yellow, 12 screens). A long task can be put in a .txt file: `cvassist ask task.txt`.

Control the answer by adding words to the question:

| Add | You get |
|---|---|
| `in one line` | one sentence |
| `briefly` | the answer + 2 points |
| `in 3 points` (any number) | a numbered list |
| `in detail` | everything |
| `with code` | a runnable code example added |
| `only code` | just the code |

Examples:

```text
cvassist ask "What is the difference between affine and perspective transformation? in one line"
cvassist ask "Explain watershed segmentation in 3 points"
cvassist ask "How does Otsu thresholding work? with code"
cvassist ask "You are working on an autonomous vehicle project; detect lane markings using Hough lines" --out lanes.md
```

## MCQs: three ways

1. **Type one inline:** `cvassist mcq "Why is the image blurred before Canny? A) more contrast B) reduce noise C) grayscale D) thicker edges"`
2. **Paste many:** run `cvassist mcq` alone, paste the questions, press Enter on an empty line twice.
3. **From a file:** `cvassist mcq mcqs.txt` prints the answers; add `--out answers.md` for an answer-sheet file.

Each answer shows the chosen option and the knowledge-base fact it relied on (with manual page).

## MCQ format (pasting or file)

Plain text, a blank line between questions. "Correct Answer" lines are optional: if present they are hidden
from the engine and only used to mark the answer sheet right or wrong.

```text
1. Why is the image blurred before applying Canny?
A) To increase contrast
B) To reduce noise that would create false edges
C) To convert it to grayscale
D) To make edges thicker
Correct Answer: B
```

## How good is it (measured)

| Part | Result |
|---|---|
| `ask` theory, first sentence correct | 18/20 on new questions (20/20 after fixing the 2 gaps found) |
| `ask` / `plan` tasks, right method chosen | 115/115 task wordings; generated code checked on 20 synthetic tests |
| `mcq` | about 95% on the course question sets (Labs 01-06); Labs 07-09: 25/30 on a frozen hold-out (9/30 before the Lab 07-09 facts were added); with the optional large reader `models/nli-deberta-v3-large-wanli` (used automatically when present, 0.62 GB, about 3x slower) 27/30, and about 97% on the course sets; about 60-70% on new hard conceptual questions |
| `ask` theory questions on Labs 07-09 (calibration, R-CNN, YOLO/SSD/RetinaNet, pose, few-shot) | 29/30 |
| `ask` on the typed manuals (Labs 01, 03-09) | 73/76 on the first hold-out (partly used for tuning), 48/50 on the second (43/50 when first scored) |
| lab tasks recognised from a student's rewording | 67/70 on a hold-out written before the matcher (0 wrong task; the other 3 get a correct answer: the affine-solve recipe, the k-means recipe with a pointer to L05-T09, and a theory answer) |
| single-operation requests ("run SSD", "calibrate a camera") | 33/34 on a frozen hold-out (34/34 after a general fix for "how do I ... give me code" questions) (was about 12/41 before the recipes); the code of 40 small requests across all manuals runs without errors |
| lab solution scripts | all 55 run without errors on test inputs (Labs 08-09 need `pip install torch torchvision ultralytics`); 56 recipe scripts tested the same way; small code requests: 40/40 + 15/15 run without errors, 11 later requests on the newest recipes 7/11 routed right before the strong-overlap rule, 10/11 after (COLMAP recipe falls back to pycolmap when the colmap program is missing; selective search has its own NumPy version when OpenCV contrib lacks it) |
| follow-up questions | type recognised: 20/20 on the dev conversations, 18/20 on a frozen hold-out (19/20 when first scored, before the rules were made stricter); 0/305 standalone questions from the other test files wrongly treated as follow-ups when asked one after another (34% before the stricter rules) |
| follow-up code changes | 4/4 dev, 3/4 frozen hold-out (code model changes the previous function and the result is checked) |
| `code` (experimental) | 13/18 (72%) fully correct on a frozen hold-out of new tasks (10/18 before the 0.3.1 retrieval: tested recipe code as an example plus a checklist of OpenCV usage rules after the task); 15/20 on the first task set (11/20 before; that set was used while building the retrieval): always test the code |

Answers come only from the knowledge base. A fact marked *CV fundamentals, not from the manual* is standard
textbook knowledge; everything else cites the lab manual page.

## The experimental `code` command

`cvassist setup` (or the first command after install) downloads its model (Qwen2.5-Coder 1.5B, 1.1 GB) last, after
the small models, and installs `llama-cpp-python` from prebuilt CPU wheels. If that download fails or you stop it
with Ctrl+C, everything else still works; run `cvassist setup` again and it resumes. `cvassist code ...` also
downloads the model itself if it is missing.
