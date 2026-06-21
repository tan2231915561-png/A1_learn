#!/usr/bin/env python3
from pathlib import Path

try:
    import mujoco
    import mujoco.viewer
except ImportError as exc:
    raise SystemExit(
        "MuJoCo viewer dependency is missing. Install with: "
        "bash scripts/15_setup_mujoco_venv.sh && "
        "source .venv-mujoco/bin/activate"
    ) from exc


def main():
    model_path = Path(__file__).with_name("a1_minimal.xml")
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    print("A1_Base MuJoCo blocking viewer starting...")
    print("Close the MuJoCo window to stop.")
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
