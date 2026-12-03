"""COLMAP 3D reconstruction from the command line (sparse model, dense cloud, mesh)

Asks: run colmap from the command line; colmap feature extraction matching mapper commands; colmap automatic reconstruction
Run: python colmap.py <folder of overlapping photos> [workspace]    (colmap on PATH, or: pip install pycolmap)

Commands (each is one stage of the Structure-from-Motion / Multi-View Stereo pipeline):
    colmap feature_extractor  --database_path db.db --image_path images          # SIFT features per photo
    colmap exhaustive_matcher --database_path db.db                              # match all pairs + geometric verification
    mkdir sparse
    colmap mapper --database_path db.db --image_path images --output_path sparse # poses + sparse points (bundle adjustment)
    colmap image_undistorter --image_path images --input_path sparse/0 --output_path dense
    colmap patch_match_stereo --workspace_path dense                             # depth maps (CUDA GPU)
    colmap stereo_fusion --workspace_path dense --output_path dense/fused.ply    # dense point cloud
    colmap poisson_mesher --input_path dense/fused.ply --output_path dense/meshed-poisson.ply   # mesh
One command for everything: colmap automatic_reconstructor --workspace_path . --image_path images
GUI: colmap gui -> Reconstruction > Automatic reconstruction. Open .ply files in MeshLab.
Without the colmap program, the Python bindings run the same sparse pipeline:
    pycolmap.extract_features(db, images); pycolmap.match_exhaustive(db)
    maps = pycolmap.incremental_mapping(db, images, out); maps[0].export_PLY('sparse.ply')
"""
import os
import shutil
import subprocess
import sys

images = sys.argv[1] if len(sys.argv) > 1 else 'images'
ws = sys.argv[2] if len(sys.argv) > 2 else 'colmap_ws'
os.makedirs(os.path.join(ws, 'sparse'), exist_ok=True)
db = os.path.join(ws, 'database.db')
if not shutil.which('colmap'):
    try:
        import pycolmap
    except ImportError:
        print('colmap is not on PATH and pycolmap is missing: install COLMAP (https://colmap.github.io) or pip install pycolmap')
        sys.exit(2)
    if os.path.exists(db):
        os.remove(db)
    print('>> pycolmap: feature extraction, exhaustive matching, incremental mapping')
    pycolmap.extract_features(db, images)
    pycolmap.match_exhaustive(db)
    maps = pycolmap.incremental_mapping(db, images, os.path.join(ws, 'sparse'))
    if not maps:
        print('No reconstruction: the photos need more overlap (60-80%) and texture')
        sys.exit(1)
    rec = max(maps.values(), key=lambda r: r.num_points3D())
    rec.export_PLY(os.path.join(ws, 'sparse.ply'))
    print(f'{rec.num_reg_images()} cameras registered, {rec.num_points3D()} 3D points -> {ws}/sparse.ply')
    sys.exit(0)
for step in (['feature_extractor', '--database_path', db, '--image_path', images],
             ['exhaustive_matcher', '--database_path', db],
             ['mapper', '--database_path', db, '--image_path', images, '--output_path', os.path.join(ws, 'sparse')],
             ['model_converter', '--input_path', os.path.join(ws, 'sparse', '0'),
              '--output_path', os.path.join(ws, 'sparse.ply'), '--output_type', 'PLY']):
    print('>> colmap', step[0])
    subprocess.run(['colmap'] + step, check=True)
print(f'sparse point cloud: {ws}/sparse.ply (dense + mesh: see the commands at the top of this file)')
