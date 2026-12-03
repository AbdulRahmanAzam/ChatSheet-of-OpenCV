"""ORB feature matching between two images (Hamming distance)

Asks: match orb features between two images; orb matching hamming distance; orb keypoints bfmatcher crosscheck
Run: python orb_match.py <image1> <image2>

How it works: ORB = FAST corners + rotated BRIEF binary descriptors (32 bytes): fast and free. Binary
descriptors are compared with the Hamming distance (count of differing bits), so the matcher must use
cv2.NORM_HAMMING; crossCheck=True keeps only mutual best matches. Sort by distance, best first.
"""
import sys
import cv2

p1 = sys.argv[1] if len(sys.argv) > 1 else 'a.jpg'
p2 = sys.argv[2] if len(sys.argv) > 2 else 'b.jpg'
a, b = cv2.imread(p1, cv2.IMREAD_GRAYSCALE), cv2.imread(p2, cv2.IMREAD_GRAYSCALE)
if a is None or b is None:
    print('Error: could not load both images')
    sys.exit(1)
orb = cv2.ORB_create(nfeatures=1000)
ka, da = orb.detectAndCompute(a, None)
kb, db = orb.detectAndCompute(b, None)
matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db), key=lambda m: m.distance)
print(f'keypoints {len(ka)} / {len(kb)}, cross-checked matches {len(matches)}, best distances {[int(m.distance) for m in matches[:5]]}')
cv2.imwrite('orb_matches.jpg', cv2.drawMatches(a, ka, b, kb, matches[:50], None, flags=2))
