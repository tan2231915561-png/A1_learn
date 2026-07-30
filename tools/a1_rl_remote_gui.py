#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tkinter remote for the Unitree A1 RL real-policy runtime."""

import argparse
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Optional


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TELEOP_FILE = Path("/tmp/a1_rl_teleop_cmd.txt")
DEFAULT_BINARY = ROOT_DIR / "real" / "unitree_sdk_rl" / "build" / "a1_rl_policy_real"
DEFAULT_POLICY_LOG = Path("/tmp/a1_rl_remote_gui_policy.log")
MAX_VX = 1.90
MAX_VY = 0.75
MAX_WZ = 1.10


class A1RemoteGui:
    def __init__(self, root: tk.Tk, repo_root: Path, binary: Path, teleop_file: Path) -> None:
        self.root = root
        self.repo_root = repo_root
        self.binary = binary
        self.teleop_file = teleop_file
        self.policy_log_path = DEFAULT_POLICY_LOG
        self.proc = None  # type: Optional[subprocess.Popen]
        self.output_queue = queue.Queue()
        self.reader_thread = None  # type: Optional[threading.Thread]
        self.last_command_write = 0.0

        self.vx = tk.DoubleVar(value=0.0)
        self.vy = tk.DoubleVar(value=0.0)
        self.wz = tk.DoubleVar(value=0.0)
        self.step_vx = tk.DoubleVar(value=0.15)
        self.step_vy = tk.DoubleVar(value=0.10)
        self.step_wz = tk.DoubleVar(value=0.40)
        self.stand_sec = tk.DoubleVar(value=6.0)
        self.run_sec = tk.DoubleVar(value=3600.0)
        self.damping_kd = tk.DoubleVar(value=4.0)
        self.damping_sec = tk.DoubleVar(value=1.0)
        self.gait_threshold = tk.DoubleVar(value=0.05)
        self.max_tracking_error = tk.DoubleVar(value=0.75)
        self.status = tk.StringVar(value="未运行")
        self.command_text = tk.StringVar(value="vx=0.00  vy=0.00  wz=0.00")

        self.root.title("A1 RL 遥控器")
        self.root.geometry("920x680")
        self.root.minsize(760, 560)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._build_ui()
        self._bind_keys()
        self.write_teleop_file()
        self.root.after(100, self.drain_output_queue)
        self.root.after(400, self.poll_process)
        self.root.after(250, self.teleop_heartbeat)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)

        top = ttk.Frame(outer)
        top.pack(fill=tk.X)
        ttk.Label(top, textvariable=self.status, font=("", 13, "bold")).pack(side=tk.LEFT)
        ttk.Label(top, textvariable=self.command_text).pack(side=tk.RIGHT)

        command_frame = ttk.LabelFrame(outer, text="真机控制", padding=10)
        command_frame.pack(fill=tk.X, pady=(10, 8))

        ttk.Button(command_frame, text="起立并进入推理", command=self.start_policy).grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(command_frame, text="命令归零", command=self.zero_command).grid(row=0, column=1, sticky="ew", padx=4, pady=4)
        ttk.Button(command_frame, text="进入阻尼/停止", command=self.enter_damping).grid(row=0, column=2, sticky="ew", padx=4, pady=4)
        ttk.Button(command_frame, text="清空日志", command=self.clear_log).grid(row=0, column=3, sticky="ew", padx=4, pady=4)
        for col in range(4):
            command_frame.columnconfigure(col, weight=1)

        move_frame = ttk.LabelFrame(outer, text="离散命令", padding=10)
        move_frame.pack(fill=tk.X, pady=8)
        buttons = [
            ("前进", lambda: self.set_command(self.step_vx.get(), 0.0, 0.0)),
            ("后退", lambda: self.set_command(-self.step_vx.get(), 0.0, 0.0)),
            ("左移", lambda: self.set_command(0.0, self.step_vy.get(), 0.0)),
            ("右移", lambda: self.set_command(0.0, -self.step_vy.get(), 0.0)),
            ("左转", lambda: self.set_command(0.0, 0.0, self.step_wz.get())),
            ("右转", lambda: self.set_command(0.0, 0.0, -self.step_wz.get())),
        ]
        for col, (label, command) in enumerate(buttons):
            ttk.Button(move_frame, text=label, command=command).grid(row=0, column=col, sticky="ew", padx=3, pady=3)
            move_frame.columnconfigure(col, weight=1)

        sliders = ttk.LabelFrame(outer, text="连续速度", padding=10)
        sliders.pack(fill=tk.X, pady=8)
        self._add_scale(sliders, 0, "vx 前进/后退 m/s", self.vx, -MAX_VX, MAX_VX)
        self._add_scale(sliders, 1, "vy 左移/右移 m/s", self.vy, -MAX_VY, MAX_VY)
        self._add_scale(sliders, 2, "wz 左转/右转 rad/s", self.wz, -MAX_WZ, MAX_WZ)

        config = ttk.LabelFrame(outer, text="参数", padding=10)
        config.pack(fill=tk.X, pady=8)
        self._add_entry(config, 0, 0, "起立秒", self.stand_sec)
        self._add_entry(config, 0, 2, "推理秒", self.run_sec)
        self._add_entry(config, 0, 4, "阻尼 Kd", self.damping_kd)
        self._add_entry(config, 1, 0, "阻尼秒", self.damping_sec)
        self._add_entry(config, 1, 2, "步态阈值", self.gait_threshold)
        self._add_entry(config, 1, 4, "最大跟踪误差", self.max_tracking_error)
        self._add_entry(config, 2, 0, "前进步长", self.step_vx)
        self._add_entry(config, 2, 2, "横移步长", self.step_vy)
        self._add_entry(config, 2, 4, "角速度步长", self.step_wz)
        for col in range(6):
            config.columnconfigure(col, weight=1 if col % 2 == 1 else 0)

        path_frame = ttk.Frame(outer)
        path_frame.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(path_frame, text="二进制: {}".format(self.binary)).pack(anchor=tk.W)
        ttk.Label(path_frame, text="遥控文件: {}".format(self.teleop_file)).pack(anchor=tk.W)
        ttk.Label(path_frame, text="子进程日志: {}".format(self.policy_log_path)).pack(anchor=tk.W)

        log_frame = ttk.LabelFrame(outer, text="运行日志", padding=8)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log = tk.Text(log_frame, wrap=tk.WORD, height=16, state=tk.DISABLED)
        yscroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log.yview)
        self.log.configure(yscrollcommand=yscroll.set)
        self.log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)

    def _add_scale(self, parent: ttk.Frame, row: int, label: str, var: tk.DoubleVar, lo: float, hi: float) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=5)
        scale = tk.Scale(
            parent,
            from_=lo,
            to=hi,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            variable=var,
            showvalue=True,
            command=lambda _value: self.on_slider_change(),
        )
        scale.grid(row=row, column=1, sticky="ew", pady=5)
        parent.columnconfigure(1, weight=1)

    def _add_entry(self, parent: ttk.Frame, row: int, col: int, label: str, var: tk.DoubleVar) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=(0, 4), pady=4)
        ttk.Entry(parent, textvariable=var, width=8).grid(row=row, column=col + 1, sticky="ew", padx=(0, 12), pady=4)

    def _bind_keys(self) -> None:
        self.root.bind("<Up>", lambda _event: self.set_command(self.step_vx.get(), 0.0, 0.0))
        self.root.bind("<Down>", lambda _event: self.set_command(-self.step_vx.get(), 0.0, 0.0))
        self.root.bind("<Left>", lambda _event: self.set_command(0.0, 0.0, self.step_wz.get()))
        self.root.bind("<Right>", lambda _event: self.set_command(0.0, 0.0, -self.step_wz.get()))
        self.root.bind("a", lambda _event: self.set_command(0.0, self.step_vy.get(), 0.0))
        self.root.bind("d", lambda _event: self.set_command(0.0, -self.step_vy.get(), 0.0))
        self.root.bind("<space>", lambda _event: self.zero_command())
        self.root.bind("<Escape>", lambda _event: self.enter_damping())

    def append_log(self, text: str) -> None:
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, text)
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)

    def clear_log(self) -> None:
        self.log.configure(state=tk.NORMAL)
        self.log.delete("1.0", tk.END)
        self.log.configure(state=tk.DISABLED)

    def clamp(self, value: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, value))

    def set_command(self, vx: float, vy: float, wz: float) -> None:
        self.vx.set(self.clamp(vx, -MAX_VX, MAX_VX))
        self.vy.set(self.clamp(vy, -MAX_VY, MAX_VY))
        self.wz.set(self.clamp(wz, -MAX_WZ, MAX_WZ))
        self.write_teleop_file()

    def zero_command(self) -> None:
        self.set_command(0.0, 0.0, 0.0)

    def on_slider_change(self) -> None:
        now = time.monotonic()
        if now - self.last_command_write >= 0.03:
            self.write_teleop_file()

    def write_teleop_file(self) -> None:
        vx = self.clamp(float(self.vx.get()), -MAX_VX, MAX_VX)
        vy = self.clamp(float(self.vy.get()), -MAX_VY, MAX_VY)
        wz = self.clamp(float(self.wz.get()), -MAX_WZ, MAX_WZ)
        self.teleop_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.teleop_file.with_suffix(self.teleop_file.suffix + ".tmp")
        tmp_path.write_text("vx={:.6f}\nvy={:.6f}\nwz={:.6f}\n".format(vx, vy, wz), encoding="utf-8")
        os.replace(tmp_path, self.teleop_file)
        self.last_command_write = time.monotonic()
        self.command_text.set("vx={:.2f}  vy={:.2f}  wz={:.2f}".format(vx, vy, wz))

    def teleop_heartbeat(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.write_teleop_file()
        self.root.after(250, self.teleop_heartbeat)

    def start_policy(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.append_log("已有推理进程在运行。\n")
            return
        if not self.binary.exists():
            messagebox.showerror("缺少二进制", "找不到 {}\n请先运行 scripts/21_build_unitree_sdk_rl.sh".format(self.binary))
            return
        self.write_teleop_file()
        stand_sec = float(self.stand_sec.get())
        policy_sec = float(self.run_sec.get())
        total_duration = stand_sec + policy_sec
        cmd = [
            str(self.binary),
            "--execute",
            "--confirm",
            "YES",
            "--prime-damping",
            "--duration",
            "{:.3f}".format(total_duration),
            "--stand-sec",
            "{:.3f}".format(stand_sec),
            "--stand-ratio",
            "1",
            "--hold-sec",
            "-1",
            "--vx",
            "{:.6f}".format(float(self.vx.get())),
            "--vy",
            "{:.6f}".format(float(self.vy.get())),
            "--wz",
            "{:.6f}".format(float(self.wz.get())),
            "--teleop-file",
            str(self.teleop_file),
            "--teleop-poll-sec",
            "0.03",
            "--teleop-timeout-sec",
            "1.0",
            "--gait-start-threshold",
            "{:.3f}".format(float(self.gait_threshold.get())),
            "--damping-kd",
            "{:.3f}".format(float(self.damping_kd.get())),
            "--max-tracking-error",
            "{:.3f}".format(float(self.max_tracking_error.get())),
            "--log-every-policy",
            "10",
            "--latency-stats",
            "--wait-command-before-policy",
        ]
        self.policy_log_path.write_text("", encoding="utf-8")
        self.append_log("$ " + " ".join(cmd) + "\n")
        with self.policy_log_path.open("a", encoding="utf-8") as log_file:
            log_file.write("$ " + " ".join(cmd) + "\n")
        self.proc = subprocess.Popen(
            cmd,
            cwd=self.repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            preexec_fn=os.setsid,
        )
        self.status.set("推理运行中 pid={}".format(self.proc.pid))
        self.reader_thread = threading.Thread(target=self._read_process_output, daemon=True)
        self.reader_thread.start()

    def _read_process_output(self) -> None:
        proc = self.proc
        assert proc is not None
        assert proc.stdout is not None
        for line in proc.stdout:
            self.output_queue.put(line)
            with self.policy_log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(line)
        code = proc.wait()
        exit_line = "[process exited code={}]\n".format(code)
        self.output_queue.put(exit_line)
        with self.policy_log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(exit_line)

    def enter_damping(self) -> None:
        self.zero_command()
        if self.proc is not None and self.proc.poll() is None:
            self.append_log("发送 SIGINT，控制进程会进入阻尼收尾。\n")
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
            except ProcessLookupError:
                pass
            self.status.set("正在进入阻尼")
            return
        self.run_damping_only()

    def run_damping_only(self) -> None:
        if not self.binary.exists():
            messagebox.showerror("缺少二进制", "找不到 {}\n请先运行 scripts/21_build_unitree_sdk_rl.sh".format(self.binary))
            return
        cmd = [
            str(self.binary),
            "--execute",
            "--confirm",
            "YES",
            "--damping-only",
            "--duration",
            "{:.3f}".format(float(self.damping_sec.get())),
            "--damping-kd",
            "{:.3f}".format(float(self.damping_kd.get())),
        ]
        self.append_log("$ " + " ".join(cmd) + "\n")
        self.proc = subprocess.Popen(
            cmd,
            cwd=self.repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            preexec_fn=os.setsid,
        )
        self.status.set("阻尼中 pid={}".format(self.proc.pid))
        self.reader_thread = threading.Thread(target=self._read_process_output, daemon=True)
        self.reader_thread.start()

    def drain_output_queue(self) -> None:
        try:
            while True:
                self.append_log(self.output_queue.get_nowait())
        except queue.Empty:
            pass
        self.root.after(100, self.drain_output_queue)

    def poll_process(self) -> None:
        if self.proc is not None:
            code = self.proc.poll()
            if code is not None:
                self.status.set("未运行，上次退出码 {}".format(code))
                self.proc = None
        self.root.after(400, self.poll_process)

    def on_close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            if not messagebox.askyesno("退出", "控制进程仍在运行，是否先进入阻尼并退出？"):
                return
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
            except ProcessLookupError:
                pass
            time.sleep(0.4)
        self.root.destroy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A1 RL real-policy remote GUI")
    parser.add_argument("--repo-root", type=Path, default=ROOT_DIR)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--teleop-file", type=Path, default=DEFAULT_TELEOP_FILE)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = tk.Tk()
    A1RemoteGui(root, args.repo_root.resolve(), args.binary.resolve(), args.teleop_file)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
