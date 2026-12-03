# setup.py
import sys
from cx_Freeze import setup, Executable

# Files and folders to include in the build.
# We include the entire 'amusant' folder, but cx_Freeze will skip
# '.git', '.svn', and 'CVS' by default. To be safe, ensure no
# '.venv' is created inside 'amusant' during the build step.
build_exe_options = {
    "packages": ["os", "sys"],
    "include_files": ["amusant/"],  # Copies the folder, excluding VCS dirs
    "excludes": ["tkinter"],       # Exclude unused heavy modules if any
}

# GUI applications on Windows should use 'Win32GUI' base
base = "Win32GUI" if sys.platform == "win32" else None

setup(
    name="Amusant",
    version="1.0",
    description="Amusant Launcher",
    options={"build_exe": build_exe_options},
    executables=[Executable("launcher.py", base=base)],
)
