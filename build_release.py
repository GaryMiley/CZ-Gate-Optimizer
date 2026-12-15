"""Build the Windows x64 portable release from a matching Python environment."""

import argparse
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "release"
NAME = "CZGateOptimizer"
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
STEM = f"CZ-Gate-Optimizer-{VERSION}-win-x64"
MANUAL = ROOT / "docs" / "使用说明.html"
OPTIONAL_MODULES = ("matplotlib", "PIL", "PyQt5", "PyQt6", "PySide2", "PySide6.QtNetwork")
SOFTWARE_OPENGL = Path("_internal/PySide6/opengl32sw.dll")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-profile", type=Path, help="Folder with settings.json and lab-devices.json")
    profile = parser.parse_args().lab_profile
    profile_files = [profile / name for name in ("settings.json", "lab-devices.json")] if profile else []
    if any(not file.is_file() for file in profile_files):
        parser.error("--lab-profile needs both settings.json and lab-devices.json")
    stem = f"{STEM}-lab" if profile else STEM
    if sys.platform != "win32":
        raise SystemExit("Run this build with x64 Python on Windows.")
    with Path(sys.executable).open("rb") as python_exe:
        python_exe.seek(60)
        offset = struct.unpack("<I", python_exe.read(4))[0]
        python_exe.seek(offset)
        if python_exe.read(4) != b"PE\x00\x00" or struct.unpack("<H", python_exe.read(2))[0] != 0x8664:
            raise SystemExit("The portable Windows build requires an x64 Python executable.")
    import scipy.stats
    RELEASE.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="cz-release-") as temp:
        build = Path(temp)
        subprocess.run([
            sys.executable, "-m", "PyInstaller", "--noconfirm", "--windowed",
            "--add-data", f"{Path(scipy.stats.__file__).parent / '_sobol_direction_numbers.npz'}:scipy/stats",
            "--name", NAME, "--paths", str(ROOT),
            "--distpath", str(build / "dist"), "--workpath", str(build / "work"),
            "--specpath", str(build),
            *(argument for module in OPTIONAL_MODULES for argument in ("--exclude-module", module)),
            "--add-data", f"{ROOT / 'cz_optimizer' / 'labsuite.py'}:cz_optimizer",
            "--add-data", f"{ROOT / 'cz_optimizer' / '_experiment_worker.py'}:cz_optimizer",
            "--add-data", f"{ROOT / 'cz_optimizer' / 'fpga_handoff.py'}:cz_optimizer",
            "--add-data", f"{ROOT / 'cz_optimizer' / 'phase_control.py'}:cz_optimizer",
            "--add-data", f"{ROOT / 'cz_optimizer' / 'ni_phase_step.py'}:cz_optimizer",
            "--add-data", f"{ROOT / 'cz_optimizer' / 'local_timing.py'}:cz_optimizer",
            "--add-data", f"{ROOT / 'cz_optimizer' / 'sequences'}:cz_optimizer/sequences",
            str(ROOT / "cz_optimizer" / "__main__.py"),
        ], cwd=ROOT, check=True)
        app = build / "dist" / NAME
        shutil.copy2(MANUAL, app / MANUAL.name)
        shutil.copy2(ROOT / "docs" / "LabSuite使用说明.html", app)
        shutil.copy2(ROOT / "docs" / "快速上手.html", app)
        for file in profile_files:
            shutil.copy2(file, app / file.name)
        temporary_archive = RELEASE / f"{stem}.tmp"
        with ZipFile(temporary_archive, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
            for file in sorted(app.rglob("*")):
                relative_path = file.relative_to(app)
                # The interface uses QWidget painting and SVG, without an OpenGL context.
                if file.is_file() and relative_path != SOFTWARE_OPENGL:
                    archive.write(file, Path(NAME) / relative_path)
        path = RELEASE / f"{stem}.zip"
        temporary_archive.replace(path)
        print(path)


if __name__ == "__main__":
    main()
