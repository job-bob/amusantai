import os, sys, shutil, subprocess, platform
from pathlib import Path

def main():
    system = platform.system()
    
    # Where the app will permanently live so it doesn't delete itself
    app_dir = Path.home() / ".amusant_app"
    app_dir.mkdir(parents=True, exist_ok=True)
    
    # If running as a compiled .exe, extract bundled files
    if getattr(sys, 'frozen', False):
        bundle_dir = Path(sys._MEIPASS)
        for item in ["app.py", "requirements.txt", "start.bat", "start.sh", "start.command", "assets"]:
            src = bundle_dir / item
            dst = app_dir / item
            if src.exists():
                if src.is_dir():
                    if dst.exists(): shutil.rmtree(dst)
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)
    else:
        app_dir = Path(__file__).resolve().parent

    venv_python = app_dir / ".venv" / "Scripts" / "pythonw.exe" if system == "Windows" else app_dir / ".venv" / "bin" / "python"
    app_py = app_dir / "app.py"
    start_script = app_dir / "start.bat" if system == "Windows" else (app_dir / "start.command" if system == "Darwin" else app_dir / "start.sh")

    if venv_python.exists() and app_py.exists():
        # Hide console output on Mac/Linux
        kwargs = {} if system == "Windows" else {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        subprocess.Popen([str(venv_python), str(app_py)], cwd=str(app_dir), **kwargs)
    elif start_script.exists():
        # First run, show the terminal so they see pip install progress
        if system == "Windows": 
            subprocess.Popen(["cmd", "/c", str(start_script)], cwd=str(app_dir))
        else: 
            subprocess.Popen(["open", str(start_script)] if system == "Darwin" else ["bash", str(start_script)], cwd=str(app_dir))

if __name__ == "__main__":
    main()
