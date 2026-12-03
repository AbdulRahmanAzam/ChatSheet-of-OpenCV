"""Template matching with cv2.matchTemplate

Asks: template matching with matchTemplate; find a small template image inside a bigger image; locate a patch in an image
Run: python template_match.py <template> <image>      (one image only: a patch from its centre is the template)

How it works: cv2.matchTemplate slides the template over the image and scores every position;
TM_CCOEFF_NORMED gives -1..1, best match = maximum (for TM_SQDIFF the minimum). cv2.minMaxLoc finds it.
Plain template matching does not handle rotation or scale change: use SIFT/ORB features plus a homography
for that.
"""
import sys
import cv2

args = sys.argv[1:] or ['image.jpg']
if len(args) == 1:
    img = cv2.imread(args[0])
    if img is None:
        print(f'Error: could not load {args[0]}')
        sys.exit(1)
    h, w = img.shape[:2]
    tpl = img[h // 3:h // 3 + h // 5, w // 3:w // 3 + w // 5].copy()
else:
    tpl, img = cv2.imread(args[0]), cv2.imread(args[1])
    if tpl is None or img is None:
        print('Error: could not load the template or the image')
        sys.exit(1)
    if tpl.shape[0] > img.shape[0] or tpl.shape[1] > img.shape[1]:
        tpl, img = img, tpl                                      # template must be the smaller one
res = cv2.matchTemplate(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY),
                        cv2.TM_CCOEFF_NORMED)
_, score, _, (x, y) = cv2.minMaxLoc(res)
th, tw = tpl.shape[:2]
print(f'best match at ({x}, {y}) size {tw}x{th}, score {score:.3f} (1 = perfect)')
if score < 0.5:
    print('Low score: the object is probably rotated, scaled or seen in perspective; use sift_match (features + homography)')
out = img.copy()
cv2.rectangle(out, (x, y), (x + tw, y + th), (0, 0, 255), 2)
cv2.imwrite('template_match.jpg', out)
