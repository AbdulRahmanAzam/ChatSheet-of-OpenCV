"""Make the `cvassist` command work in a new terminal.

pip puts cvassist.exe (Windows) or cvassist (macOS/Linux) in the Python "Scripts"/"bin" folder. With a user
install, the Microsoft Store Python, or a uv/pyenv Python, that folder is often not on PATH, so typing
`cvassist` says "not recognized". pip cannot change PATH during install, so `python -m cvassist setup` (and the
first run) does it: the folder holding the cvassist command is added to the user's PATH.
"""
from pathlib import Path
import os
import sys
import sysconfig


def script_dir():
    """The folder that holds the installed cvassist command, or None."""
    names = ('cvassist.exe', 'cvassist-script.py', 'cvassist') if os.name == 'nt' else ('cvassist',)
    dirs = []
    for scheme in (None, f'{os.name}_user', 'nt_user' if os.name == 'nt' else 'posix_user', 'osx_framework_user'):
        try:
            dirs.append(sysconfig.get_path('scripts') if scheme is None else sysconfig.get_path('scripts', scheme))
        except KeyError:
            pass
    dirs.append(str(Path(sys.executable).parent))
    dirs.append(str(Path(sys.executable).parent / ('Scripts' if os.name == 'nt' else 'bin')))
    for d in dict.fromkeys(dirs):
        if d and any((Path(d) / n).is_file() for n in names):
            return str(Path(d))
    return None


def _norm(p):
    return os.path.normcase(os.path.normpath(os.path.expandvars(p.strip().strip('"')))) if p.strip() else ''


def _on(path_value, d):
    return _norm(d) in {_norm(p) for p in path_value.split(os.pathsep)}


def _windows_user_path():
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment', 0, winreg.KEY_READ) as k:
        try:
            value, kind = winreg.QueryValueEx(k, 'Path')
        except FileNotFoundError:
            value, kind = '', winreg.REG_EXPAND_SZ
    return value, kind


def _windows_add(d):
    import ctypes
    import winreg
    value, kind = _windows_user_path()
    if _on(value, d):
        return False
    new = (value.rstrip(';') + ';' + d) if value else d
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment', 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, 'Path', 0, kind if kind in (winreg.REG_SZ, winreg.REG_EXPAND_SZ) else winreg.REG_EXPAND_SZ, new)
    try:   # tell Explorer and new terminals that the environment changed
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, 'Environment', 0x0002, 5000, ctypes.byref(ctypes.c_ulong()))
    except Exception:
        pass
    return True


def _posix_add(d):
    line = f'\nexport PATH="{d}:$PATH"   # added by cvassist setup\n'
    home = Path.home()
    targets = [home / '.profile'] + [home / f for f in ('.bashrc', '.zshrc') if (home / f).exists()]
    changed = False
    for t in targets:
        text = t.read_text(encoding='utf-8') if t.exists() else ''
        if d not in text:
            with open(t, 'a', encoding='utf-8') as fh:
                fh.write(line)
            changed = True
    return changed


def ensure_on_path(quiet=False):
    """Add the cvassist command's folder to the user PATH if it is missing. Returns a message ('' if nothing to do)."""
    d = script_dir()
    if not d or _on(os.environ.get('PATH', ''), d):
        return ''
    try:
        if os.name == 'nt':
            value, _ = _windows_user_path()
            changed = False if _on(value, d) else _windows_add(d)
        else:
            changed = _posix_add(d)
    except Exception as e:
        return (f'The cvassist command is in {d}, which is not on PATH, and adding it failed ({e}).\n'
                f'Use  python -m cvassist <command>  or add that folder to PATH yourself.')
    os.environ['PATH'] = os.environ.get('PATH', '') + os.pathsep + d
    if changed:
        return (f'Added {d} to your PATH so the `cvassist` command works.\n'
                f'Open a NEW terminal window for it to take effect (this one still needs  python -m cvassist ...).')
    return (f'{d} is on your PATH for new terminals. Open a new terminal window to use `cvassist` directly.')


if __name__ == '__main__':
    print(ensure_on_path() or 'cvassist is already on PATH (or not installed as a command).')
