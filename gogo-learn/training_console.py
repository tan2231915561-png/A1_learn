"""Small Windows training console for DreamWaQ + PACE experiments.

The console owns the training subprocess, tails its stdout, and renders the
metrics that answer four questions: is training numerically healthy, is the
command being tracked, is the robot staying upright, and is CENet learning?
"""

from __future__ import annotations

import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import tkinter as tk
from tkinter import messagebox, ttk


ROOT = Path(__file__).resolve().parent
LAUNCHER = ROOT.parent / "run_windows_pace_dreamwaq_ab_from_scratch.cmd"

METRIC_PATTERNS = {
    "reward": re.compile(r"Mean reward:\s*([-+0-9.eE]+)"),
    "velocity_error": re.compile(r"Metrics/base_velocity/error_vel_xy:\s*([-+0-9.eE]+)"),
    "base_contact": re.compile(r"Episode_Termination/base_contact:\s*([-+0-9.eE]+)"),
    "timeout": re.compile(r"Episode_Termination/time_out:\s*([-+0-9.eE]+)"),
    "cenet_estimation": re.compile(r"(?:Mean )?cenet_estimation(?: loss)?:\s*([-+0-9.eE]+)"),
    "cenet_reconstruction": re.compile(r"(?:Mean )?cenet_reconstruction(?: loss)?:\s*([-+0-9.eE]+)"),
    "cenet_kl": re.compile(r"(?:Mean )?cenet_kl(?: loss)?:\s*([-+0-9.eE]+)"),
    "entropy": re.compile(r"(?:Mean entropy loss|entropy):\s*([-+0-9.eE]+)"),
    "action_noise": re.compile(r"Mean action noise std:\s*([-+0-9.eE]+)"),
    "iteration": re.compile(r"Learning iteration\s+(\d+)/(\d+)"),
}


class TrainingConsole(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("DreamWaQ + PACE Training Console")
        self.geometry("1080x720")
        self.minsize(860, 560)
        self.process: subprocess.Popen[str] | None = None
        self.output_queue: queue.Queue[str] = queue.Queue()
        self.history: dict[str, list[float]] = {key: [] for key in METRIC_PATTERNS if key != "iteration"}
        self.iteration = 0
        self.total_iterations = 0
        self.status_var = tk.StringVar(value="Idle")
        self._build_ui()
        self.after(150, self._poll_output)

    def _build_ui(self) -> None:
        controls = ttk.LabelFrame(self, text="Experiment")
        controls.pack(fill="x", padx=12, pady=10)

        self.mode = tk.StringVar(value="online_rms")
        self.envs = tk.StringVar(value="128")
        self.iterations = tk.StringVar(value="50")
        self.seed = tk.StringVar(value="42")
        self.run_name = tk.StringVar(value="console_run")
        fields = [
            ("Normalization", self.mode, ("online_rms", "fixed_scale")),
            ("Environments", self.envs, None),
            ("Iterations", self.iterations, None),
            ("Seed", self.seed, None),
            ("Run name", self.run_name, None),
        ]
        for column, (label, variable, values) in enumerate(fields):
            ttk.Label(controls, text=label).grid(row=0, column=column, padx=(10, 4), pady=8, sticky="w")
            if values:
                ttk.Combobox(controls, textvariable=variable, values=values, state="readonly", width=13).grid(
                    row=1, column=column, padx=(10, 4), pady=(0, 8), sticky="ew"
                )
            else:
                ttk.Entry(controls, textvariable=variable, width=14).grid(
                    row=1, column=column, padx=(10, 4), pady=(0, 8), sticky="ew"
                )
        controls.columnconfigure(4, weight=1)
        self.start_button = ttk.Button(controls, text="Start", command=self.start_training)
        self.start_button.grid(row=0, column=5, rowspan=2, padx=8, pady=8, sticky="ns")
        self.stop_button = ttk.Button(controls, text="Stop", command=self.stop_training, state="disabled")
        self.stop_button.grid(row=0, column=6, rowspan=2, padx=(0, 10), pady=8, sticky="ns")

        status = ttk.Frame(self)
        status.pack(fill="x", padx=12)
        ttk.Label(status, textvariable=self.status_var).pack(side="left")
        self.iteration_label = ttk.Label(status, text="Iteration: -")
        self.iteration_label.pack(side="right")

        metrics = ttk.LabelFrame(self, text="Live metrics")
        metrics.pack(fill="x", padx=12, pady=10)
        self.metric_labels: dict[str, ttk.Label] = {}
        names = [
            ("reward", "Mean reward"),
            ("velocity_error", "Velocity error"),
            ("base_contact", "Base-contact term."),
            ("timeout", "Timeout"),
            ("cenet_estimation", "CENet velocity loss"),
            ("cenet_reconstruction", "CENet reconstruction"),
            ("cenet_kl", "CENet KL"),
            ("entropy", "Entropy"),
            ("action_noise", "Action noise std"),
        ]
        for index, (key, label) in enumerate(names):
            row, column = divmod(index, 3)
            cell = ttk.Frame(metrics)
            cell.grid(row=row, column=column, sticky="ew", padx=12, pady=5)
            metrics.columnconfigure(column, weight=1)
            ttk.Label(cell, text=label).pack(anchor="w")
            value = ttk.Label(cell, text="-", font=("Segoe UI", 13, "bold"))
            value.pack(anchor="w")
            self.metric_labels[key] = value

        chart_frame = ttk.LabelFrame(self, text="Trend")
        chart_frame.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.chart = tk.Canvas(chart_frame, background="#111827", highlightthickness=0)
        self.chart.pack(fill="both", expand=True, padx=8, pady=8)

        log_frame = ttk.LabelFrame(self, text="Training log")
        log_frame.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.log = tk.Text(log_frame, height=8, state="disabled", background="#111827", foreground="#d1d5db")
        self.log.pack(fill="both", expand=True, padx=8, pady=8)

    def start_training(self) -> None:
        if self.process is not None:
            return
        try:
            envs = int(self.envs.get())
            iterations = int(self.iterations.get())
            seed = int(self.seed.get())
            if envs <= 0 or iterations <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid settings", "Environments, iterations and seed must be integers; environments and iterations must be positive.")
            return

        if not LAUNCHER.is_file():
            messagebox.showerror("Missing launcher", str(LAUNCHER))
            return
        child_env = os.environ.copy()
        child_env.update(
            {
                "GOGO_NUM_ENVS": str(envs),
                "GOGO_MAX_ITERATIONS": str(iterations),
                "GOGO_SEED": str(seed),
                "GOGO_RUN_NAME": self.run_name.get().strip() or "console_run",
            }
        )
        command = ["cmd", "/c", str(LAUNCHER), self.mode.get()]
        self.process = subprocess.Popen(
            command,
            cwd=str(ROOT.parent),
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        self.history = {key: [] for key in self.history}
        self.iteration = 0
        self.total_iterations = iterations
        self.status_var.set("Running")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        threading.Thread(target=self._read_process_output, daemon=True).start()

    def stop_training(self) -> None:
        if self.process is None:
            return
        pid = self.process.pid
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)
        self.status_var.set("Stopping...")

    def _read_process_output(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            self.output_queue.put(line.rstrip())
        self.output_queue.put("__PROCESS_FINISHED__")

    def _poll_output(self) -> None:
        try:
            while True:
                line = self.output_queue.get_nowait()
                if line == "__PROCESS_FINISHED__":
                    self._process_finished()
                    continue
                self._consume_line(line)
        except queue.Empty:
            pass
        self.after(150, self._poll_output)

    def _consume_line(self, line: str) -> None:
        if line:
            self.log.configure(state="normal")
            self.log.insert("end", line + "\n")
            self.log.see("end")
            self.log.configure(state="disabled")
        iteration_match = METRIC_PATTERNS["iteration"].search(line)
        if iteration_match:
            self.iteration = int(iteration_match.group(1))
            self.total_iterations = int(iteration_match.group(2))
            self.iteration_label.configure(text=f"Iteration: {self.iteration}/{self.total_iterations}")
        for key, pattern in METRIC_PATTERNS.items():
            if key == "iteration":
                continue
            match = pattern.search(line)
            if not match:
                continue
            value = float(match.group(1))
            self.history[key].append(value)
            self.metric_labels[key].configure(text=f"{value:.5f}")
        if any(token in line.lower() for token in ("traceback", "error executing", "nan", " inf")):
            self.status_var.set("Error detected in log")
        self._draw_chart()

    def _draw_chart(self) -> None:
        self.chart.delete("all")
        width = max(self.chart.winfo_width(), 300)
        height = max(self.chart.winfo_height(), 180)
        self.chart.create_text(12, 12, anchor="nw", fill="#d1d5db", text="velocity error / reward / contact termination")
        series = [("velocity_error", "#60a5fa"), ("reward", "#34d399"), ("base_contact", "#f87171")]
        visible = [self.history[key] for key, _ in series if self.history[key]]
        if not visible:
            return
        values = [value for items in visible for value in items]
        low, high = min(values), max(values)
        if high == low:
            high = low + 1.0
        for key, color in series:
            values = self.history[key]
            if len(values) < 2:
                continue
            points: list[float] = []
            for index, value in enumerate(values):
                x = 45 + (width - 65) * index / max(1, len(values) - 1)
                y = height - 25 - (height - 55) * (value - low) / (high - low)
                points.extend((x, y))
            self.chart.create_line(*points, fill=color, width=2, smooth=True)
            self.chart.create_text(width - 10, 20 + 18 * series.index((key, color)), anchor="e", fill=color, text=key)

    def _process_finished(self) -> None:
        if self.process is None:
            return
        code = self.process.poll()
        self.status_var.set("Finished" if code == 0 else f"Exited with code {code}")
        self.process = None
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")


if __name__ == "__main__":
    TrainingConsole().mainloop()
