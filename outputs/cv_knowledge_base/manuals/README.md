# CV Lab Manuals (AI-4002, Fall 2026) – Markdown versions

The PDFs were downloaded from the CV Lab | BAI-7A Classroom ("Lab Manuals" topic). They are scanned images with no text layer, so each page was read and typed out by hand into the matching `.md` file.

| Lab | Topic | Markdown | Original PDF |
|---|---|---|---|
| 01 | Introduction to CV, basic image operations | [Lab 01 Manual.md](Lab%2001%20Manual.md) | Lab 01 Manual.pdf (24 pp) |
| 02 | *Not posted.* The exam still covers photometric/point transformations: log, gamma, piecewise, histogram | – | – |
| 03 | Geometric transformations (theory) | [Lab 03 Manual.md](Lab%2003%20Manual.md) | Lab 03 Manual.pdf (20 pp) |
| 03 | Geometric transformations (code notebook) | [Lab 03 Geometric Transformation Notebook.md](Lab%2003%20Geometric%20Transformation%20Notebook.md) | Lab 03 Geometric Transformation Notebook.pdf (11 pp) |
| 04 | Feature extraction, filtering & convolution, edge detection | [Lab 04 Manual.md](Lab%2004%20Manual.md) | Lab 04 Manual.pdf (23 pp) |
| 05 | Image segmentation | [Lab 05 Manual.md](Lab%2005%20Manual.md) | Lab 05 Manual.pdf (16 pp) |
| 06 | Wavelets, boundary detection, Hough, SIFT | [Lab 06 Manual.md](Lab%2006%20Manual.md) | Lab 06 Manual.pdf (24 pp) |
| 07 | Transformations, camera calibration, perspective, COLMAP | [Lab 07 Manual.md](Lab%2007%20Manual.md) | Lab 07 Manual.pdf (11 pp) |
| 08 | R-CNN, Fast R-CNN, Faster R-CNN | [Lab 08 Manual.md](Lab%2008%20Manual.md) | Lab 08 Manual.pdf (17 pp) |
| 09 | YOLO, SSD, RetinaNet, ZSL/OSL/FSL, pose estimation | [Lab 09 Manual.md](Lab%2009%20Manual.md) | Lab 09 Manual.pdf (13 pp) |

How to read these files:

- Text, tables, formulas (LaTeX) and code are copied as they appear in the PDFs. Code lines that the PDF wrapped are joined back together, so every Python block parses.
- Diagrams and output images are described in *[Figure: …]* / *[Output: …]* notes.
- Notes in *(italics in brackets)* are mine. They flag mistakes or outdated APIs in the original, such as `cv2.filter2D` having no `strides` argument (Lab 04) and the YOLO "zero-shot" example (Lab 09).
