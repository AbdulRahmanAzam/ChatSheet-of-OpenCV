"""Lab 07 Q4: Build a 3D Model from Images Using COLMAP

Run: python L07_Q4.py <folder of overlapping photos, or 2+ image paths>

Approach:
A. With COLMAP installed (`colmap` on PATH; download from https://colmap.github.io): the script runs the
   COLMAP pipeline from the manual, step by step, so every stage is visible:
     colmap feature_extractor   --database_path db.db --image_path images      (SIFT features)
     colmap exhaustive_matcher  --database_path db.db                          (matching + geometric verification)
     colmap mapper              --database_path db.db --image_path images --output_path sparse
                                (camera poses + sparse point cloud: incremental SfM, bundle adjustment)
     colmap image_undistorter / patch_match_stereo / stereo_fusion             (dense point cloud fused.ply)
     colmap poisson_mesher      --input_path dense/fused.ply --output_path dense/meshed-poisson.ply  (mesh)
   (or in one go: colmap automatic_reconstructor --workspace_path . --image_path images; the GUI does the
   same with Reconstruction > Automatic reconstruction). Dense steps need a CUDA GPU.
B. Without the colmap program but with pycolmap (pip install pycolmap), the same sparse pipeline runs
   through the Python bindings (3+ photos).
C. Otherwise the same stages are shown with OpenCV on the first two images (two-view SfM):
   SIFT features -> ratio-test matching -> geometric verification with the essential matrix (RANSAC)
   -> camera pose (cv2.recoverPose) -> triangulation (cv2.triangulatePoints) -> point cloud (PLY) and a
   mesh from a Delaunay triangulation of the points (PLY). Focal length assumed 1.2 x image width.
   Open the .ply files in MeshLab or CloudCompare.

Observations:
- More images from well-spread viewpoints give more points and fewer holes; textureless or shiny
  surfaces give no features and stay empty. Two views only give a sparse, up-to-scale reconstruction.
"""
import glob
import os
import shutil
import subprocess
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

RATIO = 0.75


def run_colmap(image_dir, work='colmap_ws'):
    os.makedirs(os.path.join(work, 'sparse'), exist_ok=True)
    db = os.path.join(work, 'database.db')
    steps = [['feature_extractor', '--database_path', db, '--image_path', image_dir],
             ['exhaustive_matcher', '--database_path', db],
             ['mapper', '--database_path', db, '--image_path', image_dir, '--output_path', os.path.join(work, 'sparse')],
             ['model_converter', '--input_path', os.path.join(work, 'sparse', '0'), '--output_path',
              os.path.join(work, 'sparse_points.ply'), '--output_type', 'PLY']]
    for s in steps:
        print('colmap', ' '.join(s[:1]), '...')
        subprocess.run(['colmap'] + s, check=True)
    print(f'Sparse point cloud: {work}/sparse_points.ply. Dense + mesh (needs CUDA):\n'
          f'  colmap image_undistorter --image_path {image_dir} --input_path {work}/sparse/0 --output_path {work}/dense\n'
          f'  colmap patch_match_stereo --workspace_path {work}/dense\n'
          f'  colmap stereo_fusion --workspace_path {work}/dense --output_path {work}/dense/fused.ply\n'
          f'  colmap poisson_mesher --input_path {work}/dense/fused.ply --output_path {work}/dense/meshed-poisson.ply')


def run_pycolmap(image_dir, work='colmap_ws'):
    """The same sparse COLMAP pipeline through its Python bindings (pip install pycolmap). False if it fails."""
    os.makedirs(os.path.join(work, 'sparse'), exist_ok=True)
    db = os.path.join(work, 'database.db')
    if os.path.exists(db):
        os.remove(db)
    print('pycolmap: feature_extractor ...'); pycolmap.extract_features(db, image_dir)
    print('pycolmap: exhaustive_matcher ...'); pycolmap.match_exhaustive(db)
    print('pycolmap: mapper ...')
    maps = pycolmap.incremental_mapping(db, image_dir, os.path.join(work, 'sparse'))
    if not maps:
        print('pycolmap made no model (photos need more overlap / camera movement): falling back to two views')
        return False
    rec = max(maps.values(), key=lambda r: r.num_points3D())
    rec.export_PLY(os.path.join(work, 'sparse_points.ply'))
    print(f'{rec.num_reg_images()} cameras registered, {rec.num_points3D()} 3D points -> {work}/sparse_points.ply')
    return True


def write_ply(path, pts, colors, faces=None):
    with open(path, 'w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n'
                'property uchar red\nproperty uchar green\nproperty uchar blue\n')
        if faces is not None:
            f.write(f'element face {len(faces)}\nproperty list uchar int vertex_indices\n')
        f.write('end_header\n')
        for p, c in zip(pts, colors):
            f.write(f'{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {int(c[2])} {int(c[1])} {int(c[0])}\n')
        for tri in ([] if faces is None else faces):
            f.write(f'3 {tri[0]} {tri[1]} {tri[2]}\n')


def two_view_sfm(p1, p2):
    a, b = cv2.imread(p1), cv2.imread(p2)
    for p, im in ((p1, a), (p2, b)):
        if im is None:
            print(f'Error: could not load {p}')
            sys.exit(1)
    h, w = a.shape[:2]
    K = np.array([[1.2 * w, 0, w / 2], [0, 1.2 * w, h / 2], [0, 0, 1]])
    sift = cv2.SIFT_create(4000)
    ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < RATIO * n.distance]
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    print(f'1. Features: {len(ka)} / {len(kb)} SIFT keypoints\n2. Matching: {len(good)} ratio-test matches')
    E, mask = cv2.findEssentialMat(pa, pb, K, cv2.RANSAC, 0.999, 1.0)
    inl = mask.ravel() == 1
    print(f'3. Geometric verification (essential matrix, RANSAC): {inl.sum()} inliers')
    _, R, t, pose_mask = cv2.recoverPose(E, pa[inl], pb[inl], K)
    print(f'4. Camera pose of view 2: rotation {np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])):.1f} deg, '
          f'translation direction {t.ravel().round(3)}')
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, t])
    X = cv2.triangulatePoints(P1, P2, pa[inl].T, pb[inl].T)
    X = (X[:3] / X[3]).T
    # keep points in front of the camera and drop far outliers (bad matches triangulate to huge depths)
    lo, hi = np.percentile(X, 5, axis=0), np.percentile(X, 95, axis=0)
    span = hi - lo
    keep = (X[:, 2] > 0) & ((X >= lo - 0.5 * span) & (X <= hi + 0.5 * span)).all(1)
    X, uv = X[keep], pa[inl][keep]
    colors = a[uv[:, 1].astype(int).clip(0, h - 1), uv[:, 0].astype(int).clip(0, w - 1)]
    print(f'5. Triangulation: {len(X)} 3D points in front of both cameras')
    write_ply('point_cloud.ply', X, colors)
    sub = cv2.Subdiv2D((0, 0, w, h))
    index = {}
    for i, (u, v) in enumerate(uv):
        index[(float(u), float(v))] = i
        sub.insert((float(u), float(v)))
    faces = []
    for t6 in sub.getTriangleList():
        ids = [index.get((float(t6[k]), float(t6[k + 1]))) for k in (0, 2, 4)]
        if None not in ids:
            faces.append(ids)
    write_ply('mesh.ply', X, colors, faces)
    print(f'6. Saved point_cloud.ply ({len(X)} points) and mesh.ply ({len(faces)} triangles, Delaunay on view 1)')
    vis = cv2.drawMatches(a, ka, b, kb, [m for m, k in zip(good, inl) if k][:80], None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    fig = plt.figure(figsize=(18, 7))
    ax = fig.add_subplot(1, 2, 1)
    ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); ax.set_title('Verified matches (first 80)'); ax.axis('off')
    ax = fig.add_subplot(1, 2, 2, projection='3d')
    ax.scatter(X[:, 0], X[:, 2], -X[:, 1], c=colors[:, ::-1] / 255.0, s=2)
    for C, name in ((np.zeros(3), 'cam 1'), ((-R.T @ t).ravel(), 'cam 2')):
        ax.scatter(C[0], C[2], -C[1], c='red', s=60, marker='^'); ax.text(C[0], C[2], -C[1], name)
    lo, hi = np.percentile(X, 10, axis=0), np.percentile(X, 90, axis=0)   # zoom on the bulk of the cloud
    pad = 0.3 * (hi - lo)
    ax.set_xlim(min(lo[0] - pad[0], 0), max(hi[0] + pad[0], 0)); ax.set_ylim(0, hi[2] + pad[2])
    ax.set_zlim(-hi[1] - pad[1], -lo[1] + pad[1])
    ax.set_xlabel('x'); ax.set_ylabel('z (depth)'); ax.set_zlabel('-y'); ax.set_title('Sparse 3D point cloud + camera poses')
    plt.tight_layout()
    plt.savefig('L07-Q4_result.png', dpi=110, bbox_inches='tight')
    plt.show()


args = sys.argv[1:] or ['images']
if len(args) == 1 and os.path.isdir(args[0]):
    image_dir = args[0]
    files = sorted(sum([glob.glob(os.path.join(image_dir, e)) for e in ('*.jpg', '*.png', '*.JPG')], []))
else:
    files = args
    image_dir = os.path.dirname(os.path.abspath(files[0]))
if len(files) < 2:
    print('Error: give a folder with at least 2 overlapping photos')
    sys.exit(1)
try:
    import pycolmap
except ImportError:
    pycolmap = None
if shutil.which('colmap') and os.path.isdir(args[0]):
    run_colmap(image_dir)
elif pycolmap is not None and os.path.isdir(args[0]) and len(files) >= 3 and run_pycolmap(image_dir):
    pass
else:
    print('COLMAP not found on PATH (or single images given): showing the SfM stages with OpenCV on two views')
    two_view_sfm(files[0], files[1])
