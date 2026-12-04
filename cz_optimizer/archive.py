from datetime import datetime
from itertools import count
import json
from pathlib import Path
import re


def create_run_folder(output: Path) -> Path:
    """Reserve a distinct run folder, including when two runs start in the same second."""
    now = datetime.now()
    day = output / now.strftime("%Y%m%d")
    day.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    for number in count(1):
        folder = day / (stamp if number == 1 else f"{stamp}_{number:02d}")
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder


def latest_calibration(output: Path, mode: str, arm_mode: int | None = None) -> dict | None:
    """Find the newest calibration in this output directory and device mode."""
    for day in sorted(output.glob("[0-9]" * 8), reverse=True):
        folders = []
        for path in day.glob("*/calibration.json"):
            match = re.fullmatch(r"(\d{8}_\d{6})(?:_(\d+))?", path.parent.name)
            if match:
                folders.append((match[1], int(match[2] or 1), path))
        for _, _, path in sorted(folders, reverse=True):
            try:
                saved = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if not isinstance(saved, dict) or not isinstance(saved.get("steps"), list):
                continue
            saved_mode = saved.get("mode", "hardware" if (path.parent / "hardware").is_dir() else "simulation")
            if saved_mode == mode and (arm_mode is None or saved.get("arm_mode", 999) == arm_mode):
                return {**saved, "output": str(path.parent), "mode": saved_mode}
    return None
