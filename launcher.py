import os, sys, subprocess, platform
from pathlib import Path

def main():
    base_dir = Path(__file__).resolve().parent
    if (base_dir / "amusant").exists(): base_dir = base_dir / "amusant"

    system = platform.system()
    venv_python = base_dir / ".venv" / "Scripts" / "pythonw.exe" if system == "Windows" else base_dir / ".venv" / "bin" / "python"
    app_py = base_dir / "app.py"
    start_script = base_dir / "start.bat" if system == "Windows" else (base_dir / "start.command" if system == "Darwin" else base_dir / "start.sh")

    if venv_python.exists() and app_py.exists():
        kwargs = {} if system == "Windows" else {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        subprocess.Popen([str(venv_python), str(app_py)], cwd=str(base_dir), **kwargs)
    elif start_script.exists():
        if system == "Windows": subprocess.Popen(["cmd", "/c", str(start_script)], cwd=str(base_dir))
        else: subprocess.Popen(["open", str(start_script)] if system == "Darwin" else ["bash", str(start_script)], cwd=str(base_dir))
