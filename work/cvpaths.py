"""Where cvassist finds its knowledge base and model files.

Works in two layouts:
  * repo checkout:  <repo>/work/*.py, <repo>/outputs/cv_knowledge_base, <repo>/models
  * pip install:    <site-packages>/cvassist/work/*.py, <site-packages>/cvassist/kb,
                    models downloaded once into a user cache folder (see download.py)

Override with the environment variables CVASSIST_KB and CVASSIST_MODELS.
"""
from pathlib import Path
import os, sys

HERE = Path(__file__).resolve().parent
_REPO_KB = HERE.parent / 'outputs' / 'cv_knowledge_base'
_PKG_KB = HERE.parent / 'kb'
_REPO_MODELS = HERE.parent / 'models'


def user_cache() -> Path:
    """Per-user folder for downloaded models."""
    if os.environ.get('CVASSIST_HOME'):
        return Path(os.environ['CVASSIST_HOME'])
    if sys.platform == 'win32':
        base = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
    elif sys.platform == 'darwin':
        base = Path.home() / 'Library' / 'Caches'
    else:
        base = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    return base / 'cvassist'


if os.environ.get('CVASSIST_KB'):
    KB = Path(os.environ['CVASSIST_KB'])
else:
    KB = _REPO_KB if _REPO_KB.is_dir() else _PKG_KB

if os.environ.get('CVASSIST_MODELS'):
    MODELS = Path(os.environ['CVASSIST_MODELS'])
elif (_REPO_MODELS / 'nli-deberta-v3-base').is_dir():
    MODELS = _REPO_MODELS
else:
    MODELS = user_cache() / 'models'
