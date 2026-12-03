# Lab solution scripts: conventions

One complete, standalone solution script per lab task, named after the task id in `work/eval/lab_tasks.txt`
(`L05-T03` -> `L05_T03.py`). `cvassist ask` prints these to students as the answer to a lab task, so each script
must be something a student can hand in after reading it.

## Must

1. **Standalone.** Imports only: `cv2`, `numpy`, `matplotlib`, the standard library; `pandas` only where the task
   names it. Deep-learning tasks (Labs 08-09) may import `torch`, `torchvision`, `ultralytics` or `mediapipe`,
   but inside a `try:` that prints the exact `pip install ...` line and exits with code 2 when missing.
   No imports from this repository. No internet access at run time, except DL weights the library downloads itself.
2. **Do exactly what the sheet asks**, with the sheet's numbers (25x25 kernel, 45 degrees, scale 0.8, K = 2, 4, 6,
   three thresholds, two seeds, four distance thresholds...). Where the sheet says "manually build a matrix", build
   it with NumPy (sin/cos), do not call `cv2.getRotationMatrix2D` for it. Use the method the sheet names.
3. **Inputs from the command line** with a sensible default name, e.g.
   `path = sys.argv[1] if len(sys.argv) > 1 else 'document.jpg'`. Multi-image tasks take several paths.
   Video tasks: `source = sys.argv[1] if len(sys.argv) > 1 else 0` (0 = webcam). Always check `img is None` /
   `cap.isOpened()` and print a clear error + `sys.exit(1)`.
4. **Works on any reasonable image**, not one particular photo: derive positions (centre, seeds, corners,
   ROIs) from the image size or from detection, never hard-coded pixel positions that only fit one picture.
   Where the sheet asks the student to "pick"/"select" points, pick them automatically (from detection or from
   the image size) and say in a comment how a student would pick them by hand.
5. **Show and save.** One matplotlib figure with all the required panels side by side (titles, `axis('off')`),
   saved with `plt.savefig('<ID>_result.png', dpi=120, bbox_inches='tight')` in the current folder, then
   `plt.show()`. Convert BGR to RGB before `imshow`; grayscale with `cmap='gray'`.
6. **Print the numbers the sheet asks to record** (thresholds, counts, tables, matrices, FPS...) as a readable
   table on stdout.
7. **Written answers.** The module docstring has, in this order: the task title line; `Run: python L05_T03.py
   <image>`; `Approach:` short numbered steps; `Answers:` the sheet's required questions answered in 2-4 sentences
   each (general reasons; the script prints the image-specific numbers). Task text without questions: give
   `Observations:` instead (what to look for in the output).
8. **Video / webcam tasks** run headless when the environment variable `CVASSIST_HEADLESS=1` is set or when
   reading a file: process at most `MAX_FRAMES = 150` frames, no `cv2.imshow`, write the processed video
   (`<ID>_output.mp4`, `mp4v`) and save one side-by-side snapshot as `<ID>_result.png`. Otherwise show the live
   window and quit on `q`. Always release the capture and writer.
9. Finish in under 60 s on a laptop CPU for an 800x600 image (DL tasks: per-frame inference time is fine).
10. Readable code: short functions, comments that explain *why*, constants in CAPS at the top with a comment on
    how to tune each.

## Check before you finish

Run every script you wrote on the test images listed for its task (`work/eval/lab_tasks.txt`, folder given in
the request) from a scratch folder with `MPLBACKEND=Agg CVASSIST_HEADLESS=1`, using the repo venv:
`.venv/Scripts/python.exe`. It must exit 0, save `<ID>_result.png`, and the image must show the right thing.
