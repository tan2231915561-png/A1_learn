"""Select a DreamWaQ checkpoint and launch GUI inference in Isaac Sim."""

from __future__ import annotations

import os
from pathlib import Path
import argparse
import subprocess
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from gogo_learn.dreamwaq.terrain_presets import TERRAIN_PRESETS, TERRAIN_PRESET_LABELS


PROJECT_ROOT = Path(__file__).resolve().parent
WORKTREE = PROJECT_ROOT.parent
ISAACLAB_PYTHON = Path(r"D:\NVIDIA\env_isaaclab\Scripts\python.exe")
PLAY_SCRIPT = PROJECT_ROOT / "training" / "isaaclab_dreamwaq_teleop_follow.py"
REFERENCE_EXPERIMENT = "gogo_a1_pace_dreamwaq_reference_v0"
PACE_TASKS = {
    "Reference DreamWaQ GUI": "Gogo-A1-PACE-DreamWaQ-Reference-Play-v0",
    "FlatStart OnlineRMS GUI": "Gogo-A1-PACE-DreamWaQ-FlatStart-OnlineRMS-v0",
    "MidRough GUI": "Gogo-A1-PACE-DreamWaQ-MidRough-Play-v0",
    "RoughGeo GUI": "Gogo-A1-PACE-DreamWaQ-RoughGeo-Play-v0",
    "FlatStart GUI": "Gogo-A1-PACE-DreamWaQ-FlatStart-Play-v0",
}


def discover_checkpoints() -> list[str]:
    """Return recent local checkpoints for the model selector."""

    roots = (WORKTREE / "logs" / "rsl_rl", PROJECT_ROOT / "logs" / "rsl_rl")
    found: dict[str, Path] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for checkpoint in root.glob("**/model_*.pt"):
            if checkpoint.is_file():
                found[str(checkpoint.resolve())] = checkpoint
    checkpoints = sorted(found.values(), key=lambda path: path.stat().st_mtime, reverse=True)
    return [str(path) for path in checkpoints[:40]]


def latest_reference_checkpoint() -> str:
    """Return the newest local pure-DreamWaQ checkpoint, if one exists."""

    root = WORKTREE / "logs" / "rsl_rl" / REFERENCE_EXPERIMENT
    checkpoints = list(root.glob("**/model_*.pt"))
    if not checkpoints:
        return ""
    return str(max(checkpoints, key=lambda path: path.stat().st_mtime))


class InferenceLauncher(tk.Tk):
    def __init__(self, initial_checkpoint: str = "") -> None:
        super().__init__()
        self.title("DreamWaQ + PACE Inference")
        self.geometry("980x330")
        self.minsize(760, 300)
        self.model_choices = discover_checkpoints()
        if initial_checkpoint and initial_checkpoint not in self.model_choices:
            self.model_choices.insert(0, initial_checkpoint)
        self.model_label = tk.StringVar(value=initial_checkpoint)
        self.checkpoint = tk.StringVar(value=initial_checkpoint)
        self.task_label = tk.StringVar(value="Reference DreamWaQ GUI")
        self.terrain_label = tk.StringVar(value=TERRAIN_PRESETS["mixed"].label)
        self.num_envs = tk.StringVar(value="1")
        self.steps = tk.StringVar(value="0")
        self.status = tk.StringVar(value="Select a checkpoint")
        self._build()

    def _build(self) -> None:
        frame = ttk.Frame(self, padding=18)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="DreamWaQ + PACE GUI inference", font=("Segoe UI", 16, "bold")).pack(anchor="w")
        ttk.Label(frame, text="Follow camera and keyboard teleoperation; the selected checkpoint is never used for training.").pack(anchor="w", pady=(4, 16))

        model_row = ttk.Frame(frame)
        model_row.pack(fill="x", pady=4)
        ttk.Label(model_row, text="Model", width=14).pack(side="left")
        self.model_selector = ttk.Combobox(
            model_row, textvariable=self.model_label, values=self.model_choices, state="readonly", width=112
        )
        self.model_selector.pack(side="left", fill="x", expand=True, padx=8)
        self.model_selector.bind("<<ComboboxSelected>>", self._select_model)

        row = ttk.Frame(frame)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="Checkpoint", width=14).pack(side="left")
        ttk.Entry(row, textvariable=self.checkpoint).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(row, text="Browse", command=self._browse).pack(side="right")

        options = ttk.Frame(frame)
        options.pack(fill="x", pady=8)
        ttk.Label(options, text="Task").pack(side="left")
        ttk.Combobox(options, textvariable=self.task_label, values=list(PACE_TASKS), state="readonly", width=17).pack(
            side="left", padx=(8, 20)
        )
        ttk.Label(options, text="Terrain").pack(side="left")
        ttk.Combobox(
            options,
            textvariable=self.terrain_label,
            values=list(TERRAIN_PRESET_LABELS),
            state="readonly",
            width=18,
        ).pack(side="left", padx=(8, 20))
        ttk.Label(options, text="Environments").pack(side="left")
        ttk.Entry(options, textvariable=self.num_envs, width=8).pack(side="left", padx=(8, 20))
        ttk.Label(options, text="Steps (0=continuous)").pack(side="left")
        ttk.Entry(options, textvariable=self.steps, width=8).pack(side="left", padx=8)

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=(12, 0))
        ttk.Button(buttons, text="Launch GUI", command=self._launch).pack(side="left")
        ttk.Label(buttons, textvariable=self.status).pack(side="left", padx=14)

    def _browse(self) -> None:
        path = filedialog.askopenfilename(
            title="Select DreamWaQ checkpoint",
            filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")],
        )
        if path:
            self.checkpoint.set(path)
            self.status.set("Checkpoint selected")

    def _select_model(self, _event=None) -> None:
        self.checkpoint.set(self.model_label.get())
        self.status.set("Model selected")

    def _launch(self) -> None:
        checkpoint = Path(self.checkpoint.get()).expanduser()
        if not checkpoint.is_file():
            messagebox.showerror("Checkpoint not found", str(checkpoint))
            return
        if not ISAACLAB_PYTHON.is_file() or not PLAY_SCRIPT.is_file():
            messagebox.showerror("Runtime missing", f"Python: {ISAACLAB_PYTHON}\nPlay script: {PLAY_SCRIPT}")
            return
        try:
            envs = int(self.num_envs.get())
            steps = int(self.steps.get())
            if envs <= 0 or steps < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid options", "Environments must be positive and steps must be >= 0.")
            return

        env = os.environ.copy()
        env.update(
            {
                "ISAACLAB_PATH": r"D:\NVIDIA\IsaacLab",
                "A1_PACE_REPOSITORY_ROOT": r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot\pace-sim2real",
                "A1_PACE_FIT_MANIFEST": r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot\pace-sim2real\logs\pace\a1\26_08_13_14-55-03\a1_pace_fit_manifest.posthoc.json",
                "GOGO_A1_LATENCY_MODEL": "0",
                "GOGO_SKIP_EXPORT": "1",
                "PYTHONPATH": ";".join(
                    [
                        r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\runtime\rsl_rl_3_0_1",
                        r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot\pace-sim2real\source\pace_sim2real",
                        str(PROJECT_ROOT),
                    ]
                ),
            }
        )
        command = [
            str(ISAACLAB_PYTHON),
            str(PLAY_SCRIPT),
            "--task",
            PACE_TASKS[self.task_label.get()],
            "--terrain-preset",
            TERRAIN_PRESET_LABELS[self.terrain_label.get()],
            "--num_envs",
            str(envs),
            "--checkpoint",
            str(checkpoint.resolve()),
            "--steps",
            str(steps),
        ]
        try:
            subprocess.Popen(command, cwd=str(WORKTREE), env=env)
        except OSError as exc:
            messagebox.showerror("Could not launch Isaac Sim", str(exc))
            return
        self.status.set("Isaac Sim launched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="", help="Pre-fill the checkpoint selector.")
    args = parser.parse_args()
    initial_checkpoint = args.checkpoint or latest_reference_checkpoint()
    InferenceLauncher(initial_checkpoint=initial_checkpoint).mainloop()
