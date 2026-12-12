import sys


def main():
    if sys.argv[1:2] == ["--offline-check"]:
        from pathlib import Path
        from threading import Event
        from cz_optimizer.calibration import CalibrationOptions, SimulatedCalibration, run_calibration

        if len(sys.argv) != 3:
            raise SystemExit("Usage: --offline-check NEW_DIRECTORY")
        root = Path(sys.argv[2])
        root.mkdir(parents=True, exist_ok=False)
        result = run_calibration(CalibrationOptions(arm_mode=190), SimulatedCalibration(),
                                 root / "simulation", Event())
        return 0 if result["status"] == "completed" and result.get("rb") else 1
    from cz_optimizer.gui import main as gui_main
    return gui_main()


if __name__ == "__main__":
    raise SystemExit(main())
