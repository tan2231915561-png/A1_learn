#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-button WiFi launcher and GUI teleop for the A1 RL policy runtime."""

import argparse
import os
import queue
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
except ImportError:
    tk = None
    messagebox = None
    ttk = None


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "192.168.123.161"
DEFAULT_USER = "unitree"
DEFAULT_PROXY = "/home/cb/gogo-learn/tools/ssh_bind_interface_proxy.py"
DEFAULT_INTERFACE = os.environ.get("A1_WIFI_IFACE", "auto")
DEFAULT_REMOTE_REPO = "/home/unitree/A1_Base-a1-pace"
DEFAULT_TELEOP_FILE = "/tmp/a1_rl_teleop_cmd.txt"
DEFAULT_POLICY_LOG = Path("/tmp/a1_rl_wifi_stand_gui_policy.log")

MAX_VX = 1.90
MAX_VY = 0.75
MAX_WZ = 1.10
KEY_RELEASE_DEBOUNCE_MS = 80

KEY_DIRECTIONS = {
    "w": (1, 0, 0),
    "s": (-1, 0, 0),
    "a": (0, 1, 0),
    "d": (0, -1, 0),
    "q": (0, 0, 1),
    "e": (0, 0, -1),
    "Up": (1, 0, 0),
    "Down": (-1, 0, 0),
    "Left": (0, 0, 1),
    "Right": (0, 0, -1),
}


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def shell_join(parts):
    return " ".join(shlex.quote(str(part)) for part in parts)


def list_up_interfaces():
    try:
        out = subprocess.check_output(
            ["ip", "-br", "addr"],
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
            timeout=2,
        )
    except Exception:
        return []
    names = []
    for line in out.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[1] == "UP" and fields[0] != "lo":
            names.append(fields[0])
    return names


def can_connect_on_interface(ifname, host, port):
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.8)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, ifname.encode() + b"\0")
        sock.connect((host, port))
        sock.close()
        return True
    except Exception:
        return False


def detect_route_interface(host):
    try:
        out = subprocess.check_output(
            ["ip", "route", "get", host],
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
            timeout=2,
        )
    except Exception:
        return ""
    tokens = out.split()
    for index, token in enumerate(tokens[:-1]):
        if token == "dev":
            return tokens[index + 1]
    return ""


def resolve_interface(interface, host):
    if not interface:
        return ""
    if interface == "auto":
        route_if = detect_route_interface(host)
        candidates = []
        if route_if:
            candidates.append(route_if)
        for ifname in list_up_interfaces():
            if ifname not in candidates:
                candidates.append(ifname)
        for ifname in candidates:
            if can_connect_on_interface(ifname, host, 22):
                return ifname
        return route_if
    return interface


class SshConfig(object):
    def __init__(self, args):
        self.host = args.host
        self.user = args.user
        self.interface = "" if args.no_proxy else resolve_interface(args.interface, self.host)
        self.proxy = args.proxy
        self.identity_file = args.identity_file
        self.connect_timeout = args.connect_timeout
        self.ssh_timeout = args.ssh_timeout

    def base_command(self):
        dest = "{}@{}".format(self.user, self.host) if self.user else self.host
        cmd = [
            "ssh",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "ConnectTimeout={}".format(self.connect_timeout),
        ]
        if self.interface:
            proxy = Path(self.proxy)
            if not proxy.exists():
                raise RuntimeError("Proxy script not found: {}".format(proxy))
            proxy_cmd = "python3 {} {} %h %p".format(
                shlex.quote(str(proxy)),
                shlex.quote(self.interface),
            )
            cmd.extend(["-o", "ProxyCommand={}".format(proxy_cmd)])
        if self.identity_file:
            cmd.extend(["-i", self.identity_file])
        cmd.append(dest)
        return cmd


def run_ssh(ssh, remote_cmd, timeout=None, input_text=None):
    proc = subprocess.Popen(
        ssh.base_command() + [remote_cmd],
        stdin=subprocess.PIPE if input_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    try:
        out, _ = proc.communicate(input_text, timeout=timeout or ssh.ssh_timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        raise RuntimeError("SSH timeout: {}\n{}".format(remote_cmd, out.strip()))
    if proc.returncode != 0:
        raise RuntimeError("SSH failed code={} cmd={}\n{}".format(
            proc.returncode, remote_cmd, out.strip()
        ))
    return out


def sudo_cmd(password, command):
    return "printf '%s\\n' {} | sudo -S -p '' {}".format(
        shlex.quote(password),
        command,
    )


class PersistentTeleopWriter(object):
    def __init__(self, ssh, teleop_file, log_fn):
        self.ssh = ssh
        self.teleop_file = teleop_file
        self.log_fn = log_fn
        self.proc = None
        self.lock = threading.Lock()

    def start(self):
        with self.lock:
            self.start_locked()

    def start_locked(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        remote_dir = os.path.dirname(self.teleop_file) or "."
        remote_cmd = (
            "teleop_file={path}; mkdir -p {dir}; "
            "while read vx vy wz; do "
            "tmp=\"$teleop_file.$$\"; "
            "printf 'vx=%s\\nvy=%s\\nwz=%s\\n' \"$vx\" \"$vy\" \"$wz\" > \"$tmp\" && "
            "mv \"$tmp\" \"$teleop_file\"; "
            "done"
        ).format(path=shlex.quote(self.teleop_file), dir=shlex.quote(remote_dir))
        self.proc = subprocess.Popen(
            self.ssh.base_command() + [remote_cmd],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )

    def stop(self):
        with self.lock:
            self.stop_locked()

    def stop_locked(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
            except OSError:
                pass
        self.proc = None

    def send(self, vx, vy, wz):
        vx = clamp(float(vx), -MAX_VX, MAX_VX)
        vy = clamp(float(vy), -MAX_VY, MAX_VY)
        wz = clamp(float(wz), -MAX_WZ, MAX_WZ)
        line = "{:.6f} {:.6f} {:.6f}\n".format(vx, vy, wz)
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.start_locked()
            try:
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
            except Exception:
                self.stop_locked()
                self.start_locked()
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
        return vx, vy, wz


class VirtualJoystick(object):
    def __init__(self, parent, title, mode, command_fn, size=210):
        self.frame = ttk.LabelFrame(parent, text=title, padding=8)
        self.mode = mode
        self.command_fn = command_fn
        self.size = size
        self.center = size / 2.0
        self.radius = size * 0.38
        self.handle_radius = size * 0.075
        self.x_norm = 0.0
        self.y_norm = 0.0
        self.canvas = tk.Canvas(
            self.frame,
            width=size,
            height=size,
            bg="#f5f5f5",
            highlightthickness=1,
            highlightbackground="#9a9a9a",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.value = ttk.Label(self.frame, text="0.00, 0.00", anchor=tk.CENTER)
        self.value.pack(fill=tk.X, pady=(6, 0))
        self.canvas.bind("<ButtonPress-1>", self.on_drag)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.draw()

    def grid(self, **kwargs):
        self.frame.grid(**kwargs)

    def draw(self):
        c = self.canvas
        c.delete("all")
        cx = self.center
        cy = self.center
        r = self.radius
        c.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#555555", width=2)
        c.create_line(cx - r, cy, cx + r, cy, fill="#b0b0b0")
        c.create_line(cx, cy - r, cx, cy + r, fill="#b0b0b0")
        if self.mode == "yaw":
            c.create_line(cx - r, cy - 20, cx - r, cy + 20, fill="#777777", width=2)
            c.create_line(cx + r, cy - 20, cx + r, cy + 20, fill="#777777", width=2)
        hx = cx + self.x_norm * r
        hy = cy + self.y_norm * r
        hr = self.handle_radius
        c.create_oval(hx - hr, hy - hr, hx + hr, hy + hr, fill="#1f6feb", outline="#0b3d91", width=2)
        self.value.configure(text="{:.2f}, {:.2f}".format(self.x_norm, self.y_norm))

    def set_norm(self, x_norm, y_norm):
        x = clamp(float(x_norm), -1.0, 1.0)
        y = clamp(float(y_norm), -1.0, 1.0)
        if self.mode == "xy":
            length = (x * x + y * y) ** 0.5
            if length > 1.0:
                x /= length
                y /= length
        else:
            y = 0.0
        self.x_norm = x
        self.y_norm = y
        self.draw()

    def event_to_norm(self, event):
        x = (float(event.x) - self.center) / self.radius
        y = (float(event.y) - self.center) / self.radius
        if self.mode == "xy":
            length = (x * x + y * y) ** 0.5
            if length > 1.0:
                x /= length
                y /= length
        else:
            x = clamp(x, -1.0, 1.0)
            y = 0.0
        return x, y

    def on_drag(self, event):
        x, y = self.event_to_norm(event)
        self.set_norm(x, y)
        self.command_fn(x, y)

    def on_release(self, _event):
        self.set_norm(0.0, 0.0)
        self.command_fn(0.0, 0.0)


class A1WifiStandGui(object):
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.ssh = SshConfig(args)
        self.output_queue = queue.Queue()
        self.policy_proc = None
        self.reader_thread = None
        self.launch_thread = None
        self.last_command_write = 0.0
        self.attach_running = args.attach_running
        self.remote_monitor_inflight = False
        self.remote_runtime_running = None
        self.last_fault_line = ""
        self.runtime_lowstate_event = threading.Event()
        self.runtime_ready_event = threading.Event()
        self.runtime_fault_event = threading.Event()
        self.active_keys = set()
        self.key_release_jobs = {}
        self.keyboard_control_active = False
        self.writer = PersistentTeleopWriter(self.ssh, args.teleop_file, self.enqueue_log)

        self.vx = tk.DoubleVar(value=0.0)
        self.vy = tk.DoubleVar(value=0.0)
        self.wz = tk.DoubleVar(value=0.0)
        self.joy_max_vx = tk.DoubleVar(value=args.joy_max_vx)
        self.joy_max_vy = tk.DoubleVar(value=args.joy_max_vy)
        self.joy_max_wz = tk.DoubleVar(value=args.joy_max_wz)
        self.stand_sec = tk.DoubleVar(value=args.stand_sec)
        self.run_sec = tk.DoubleVar(value=args.duration)
        self.kp_scale = tk.DoubleVar(value=args.kp_scale)
        self.kd_scale = tk.DoubleVar(value=args.kd_scale)
        self.target_lowpass_hz = tk.DoubleVar(value=args.target_lowpass_hz)
        self.action_rate = tk.DoubleVar(value=args.action_rate)
        self.damping_kd = tk.DoubleVar(value=args.damping_kd)
        self.gait_threshold = tk.DoubleVar(value=args.gait_threshold)
        self.max_tracking_error = tk.DoubleVar(value=args.max_tracking_error)
        self.status = tk.StringVar(value="连接已有 runtime" if args.attach_running else "未启动")
        self.command_text = tk.StringVar(value="vx=0.00  vy=0.00  wz=0.00")

        self.root.title("A1 RL WiFi 遥控启动器")
        self.root.geometry("980x720")
        self.root.minsize(820, 600)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.build_ui()
        self.bind_keys()
        self.root.after(100, self.drain_output_queue)
        self.root.after(250, self.teleop_heartbeat)
        self.root.after(1200, self.remote_runtime_monitor)
        threading.Thread(target=self.initial_zero_worker, daemon=True).start()
        if args.auto_start:
            self.root.after(600, self.start_sequence)

    def build_ui(self):
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)

        top = ttk.Frame(outer)
        top.pack(fill=tk.X)
        ttk.Label(top, textvariable=self.status, font=("", 13, "bold")).pack(side=tk.LEFT)
        ttk.Label(top, textvariable=self.command_text).pack(side=tk.RIGHT)

        command_frame = ttk.LabelFrame(outer, text="真机控制", padding=10)
        command_frame.pack(fill=tk.X, pady=(10, 8))
        ttk.Button(command_frame, text="起立/启动推理", command=self.start_sequence).grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(command_frame, text="保护后重启", command=self.restart_sequence).grid(row=0, column=1, sticky="ew", padx=4, pady=4)
        ttk.Button(command_frame, text="命令归零", command=self.zero_command).grid(row=0, column=2, sticky="ew", padx=4, pady=4)
        ttk.Button(command_frame, text="进入阻尼/停止", command=self.stop_policy).grid(row=0, column=3, sticky="ew", padx=4, pady=4)
        ttk.Button(command_frame, text="清空日志", command=self.clear_log).grid(row=0, column=4, sticky="ew", padx=4, pady=4)
        for col in range(5):
            command_frame.columnconfigure(col, weight=1)

        joystick_frame = ttk.LabelFrame(outer, text="摇杆控制", padding=10)
        joystick_frame.pack(fill=tk.X, pady=8)
        self.move_joystick = VirtualJoystick(
            joystick_frame, "平移 vx/vy", "xy", self.on_move_joystick
        )
        self.yaw_joystick = VirtualJoystick(
            joystick_frame, "转向 wz", "yaw", self.on_yaw_joystick
        )
        self.move_joystick.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.yaw_joystick.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        joystick_frame.columnconfigure(0, weight=1)
        joystick_frame.columnconfigure(1, weight=1)

        config = ttk.LabelFrame(outer, text="参数", padding=10)
        config.pack(fill=tk.X, pady=8)
        self.add_entry(config, 0, 0, "起立秒", self.stand_sec)
        self.add_entry(config, 0, 2, "推理秒", self.run_sec)
        self.add_entry(config, 0, 4, "Kp 比例", self.kp_scale)
        self.add_entry(config, 1, 0, "Kd 比例", self.kd_scale)
        self.add_entry(config, 1, 2, "低通 Hz", self.target_lowpass_hz)
        self.add_entry(config, 1, 4, "Action 速率", self.action_rate)
        self.add_entry(config, 2, 0, "阻尼 Kd", self.damping_kd)
        self.add_entry(config, 2, 2, "步态阈值", self.gait_threshold)
        self.add_entry(config, 2, 4, "最大跟踪误差", self.max_tracking_error)
        self.add_entry(config, 3, 0, "前进最大", self.joy_max_vx)
        self.add_entry(config, 3, 2, "横移最大", self.joy_max_vy)
        self.add_entry(config, 3, 4, "转向最大", self.joy_max_wz)
        for col in range(6):
            config.columnconfigure(col, weight=1 if col % 2 == 1 else 0)

        path_frame = ttk.Frame(outer)
        path_frame.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(path_frame, text="机载电脑: {}@{}".format(self.args.user, self.args.host)).pack(anchor=tk.W)
        ttk.Label(path_frame, text="SSH 网卡: {}".format(self.ssh.interface or "系统默认路由")).pack(anchor=tk.W)
        ttk.Label(path_frame, text="远端项目: {}".format(self.args.remote_repo)).pack(anchor=tk.W)
        ttk.Label(path_frame, text="遥控文件: {}".format(self.args.teleop_file)).pack(anchor=tk.W)
        ttk.Label(path_frame, text="日志: {}".format(DEFAULT_POLICY_LOG)).pack(anchor=tk.W)

        log_frame = ttk.LabelFrame(outer, text="运行日志", padding=8)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log = tk.Text(log_frame, wrap=tk.WORD, height=16, state=tk.DISABLED)
        yscroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log.yview)
        self.log.configure(yscrollcommand=yscroll.set)
        self.log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)

    def add_entry(self, parent, row, col, label, var):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=(0, 4), pady=4)
        ttk.Entry(parent, textvariable=var, width=8).grid(row=row, column=col + 1, sticky="ew", padx=(0, 12), pady=4)

    def bind_keys(self):
        self.root.bind_all("<KeyPress>", self.on_key_press)
        self.root.bind_all("<KeyRelease>", self.on_key_release)
        self.root.bind_all("<space>", lambda _event: self.zero_command())
        self.root.bind_all("<Escape>", lambda _event: self.stop_policy())

    def normalize_key(self, keysym):
        if keysym in ("Up", "Down", "Left", "Right"):
            return keysym
        return str(keysym).lower()

    def on_key_press(self, event):
        key = self.normalize_key(event.keysym)
        if key not in KEY_DIRECTIONS:
            return None
        job = self.key_release_jobs.pop(key, None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
        self.active_keys.add(key)
        self.keyboard_control_active = True
        self.apply_keyboard_command()
        return "break"

    def on_key_release(self, event):
        key = self.normalize_key(event.keysym)
        if key not in KEY_DIRECTIONS:
            return None

        def release_key():
            self.active_keys.discard(key)
            self.key_release_jobs.pop(key, None)
            self.apply_keyboard_command()

        old_job = self.key_release_jobs.pop(key, None)
        if old_job is not None:
            try:
                self.root.after_cancel(old_job)
            except Exception:
                pass
        self.key_release_jobs[key] = self.root.after(KEY_RELEASE_DEBOUNCE_MS, release_key)
        return "break"

    def initial_zero_worker(self):
        try:
            self.send_command(0.0, 0.0, 0.0, quiet=True)
        except Exception as exc:
            self.enqueue_log("ERROR initial zero command: {}\n".format(exc))

    def enqueue_log(self, text):
        self.output_queue.put(text)

    def append_log(self, text):
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, text)
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)

    def clear_log(self):
        self.log.configure(state=tk.NORMAL)
        self.log.delete("1.0", tk.END)
        self.log.configure(state=tk.DISABLED)

    def drain_output_queue(self):
        try:
            while True:
                item = self.output_queue.get_nowait()
                if isinstance(item, tuple) and item[0] == "status":
                    self.status.set(item[1])
                elif isinstance(item, tuple) and item[0] == "command":
                    vx, vy, wz = item[1], item[2], item[3]
                    self.vx.set(vx)
                    self.vy.set(vy)
                    self.wz.set(wz)
                    self.command_text.set("vx={:.2f}  vy={:.2f}  wz={:.2f}".format(vx, vy, wz))
                    self.update_joystick_views(vx, vy, wz)
                elif isinstance(item, tuple) and item[0] == "runtime_monitor":
                    self.handle_runtime_monitor(item[1], item[2])
                elif isinstance(item, tuple) and item[0] == "runtime_monitor_error":
                    if self.remote_runtime_running is not None:
                        self.remote_runtime_running = None
                        self.status.set("runtime 状态未知")
                    self.append_log("WARN runtime monitor: {}\n".format(item[1]))
                else:
                    self.append_log(item)
        except queue.Empty:
            pass
        self.root.after(100, self.drain_output_queue)

    def set_status(self, text):
        self.output_queue.put(("status", text))
        self.enqueue_log("[{}] {}\n".format(time.strftime("%H:%M:%S"), text))

    def send_command(self, vx, vy, wz, quiet=False):
        vx, vy, wz = self.writer.send(vx, vy, wz)
        self.output_queue.put(("command", vx, vy, wz))
        self.last_command_write = time.monotonic()
        if not quiet:
            self.enqueue_log("CMD vx={:.3f} vy={:.3f} wz={:.3f}\n".format(vx, vy, wz))

    def set_command(self, vx, vy, wz, quiet=False):
        try:
            self.send_command(vx, vy, wz, quiet=quiet)
        except Exception as exc:
            self.enqueue_log("ERROR send command: {}\n".format(exc))
            self.set_status("命令发送失败")

    def zero_command(self):
        self.clear_keyboard_control()
        self.set_command(0.0, 0.0, 0.0)

    def clear_keyboard_control(self):
        for job in list(self.key_release_jobs.values()):
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
        self.key_release_jobs.clear()
        self.active_keys.clear()
        self.keyboard_control_active = False

    def keyboard_axis_signs(self):
        sx = 0
        sy = 0
        sw = 0
        for key in self.active_keys:
            dx, dy, dw = KEY_DIRECTIONS[key]
            sx += dx
            sy += dy
            sw += dw
        return (
            1 if sx > 0 else -1 if sx < 0 else 0,
            1 if sy > 0 else -1 if sy < 0 else 0,
            1 if sw > 0 else -1 if sw < 0 else 0,
        )

    def apply_keyboard_command(self):
        if self.keyboard_control_active:
            sx, sy, sw = self.keyboard_axis_signs()
            max_vx = min(MAX_VX, max(0.0, float(self.joy_max_vx.get())))
            max_vy = min(MAX_VY, max(0.0, float(self.joy_max_vy.get())))
            max_wz = min(MAX_WZ, max(0.0, float(self.joy_max_wz.get())))
            vx = sx * max_vx
            vy = sy * max_vy
            wz = sw * max_wz
            if not self.active_keys:
                self.keyboard_control_active = False
            self.set_command(vx, vy, wz, quiet=True)

    def on_move_joystick(self, x_norm, y_norm):
        self.clear_keyboard_control()
        vx = -float(y_norm) * max(0.0, float(self.joy_max_vx.get()))
        vy = -float(x_norm) * max(0.0, float(self.joy_max_vy.get()))
        self.set_command(vx, vy, float(self.wz.get()), quiet=True)

    def on_yaw_joystick(self, x_norm, _y_norm):
        self.clear_keyboard_control()
        wz = -float(x_norm) * max(0.0, float(self.joy_max_wz.get()))
        self.set_command(float(self.vx.get()), float(self.vy.get()), wz, quiet=True)

    def update_joystick_views(self, vx, vy, wz):
        if not hasattr(self, "move_joystick") or not hasattr(self, "yaw_joystick"):
            return
        max_vx = max(1.0e-6, float(self.joy_max_vx.get()))
        max_vy = max(1.0e-6, float(self.joy_max_vy.get()))
        max_wz = max(1.0e-6, float(self.joy_max_wz.get()))
        self.move_joystick.set_norm(-float(vy) / max_vy, -float(vx) / max_vx)
        self.yaw_joystick.set_norm(-float(wz) / max_wz, 0.0)

    def teleop_heartbeat(self):
        policy_running = self.policy_proc is not None and self.policy_proc.poll() is None
        remote_running = self.remote_runtime_running is True
        if self.attach_running or policy_running or remote_running:
            try:
                self.send_command(float(self.vx.get()), float(self.vy.get()), float(self.wz.get()), quiet=True)
            except Exception as exc:
                self.enqueue_log("ERROR teleop heartbeat: {}\n".format(exc))
        self.root.after(250, self.teleop_heartbeat)

    def start_sequence(self):
        self.queue_launch(restart=False)

    def restart_sequence(self):
        self.queue_launch(restart=True)

    def queue_launch(self, restart):
        if self.launch_thread is not None and self.launch_thread.is_alive():
            self.enqueue_log("启动流程已经在运行。\n")
            return
        if self.policy_proc is not None and self.policy_proc.poll() is None:
            if not restart:
                self.enqueue_log("策略 runtime 已经在运行；如需重新起立请按“保护后重启”。\n")
                return
        if self.remote_runtime_running is True and not restart:
            self.enqueue_log("远端 runtime 已经在运行；如需重新起立请按“保护后重启”。\n")
            return
        self.launch_thread = threading.Thread(
            target=self.launch_sequence_worker,
            args=(restart,),
            daemon=True,
        )
        self.launch_thread.start()

    def launch_sequence_worker(self, restart=False):
        try:
            DEFAULT_POLICY_LOG.write_text("", encoding="utf-8")
            self.reset_runtime_events()
            self.set_status("命令归零")
            self.send_command(0.0, 0.0, 0.0, quiet=True)
            if restart:
                self.set_status("停止旧 runtime")
                self.stop_remote_runtime()
                time.sleep(0.5)
            self.set_status("停止 A1_sport")
            self.stop_a1_sport()
            self.set_status("执行 preflight")
            self.run_preflight()
            self.set_status("检查 LowState")
            self.run_lowstate_check()
            self.set_status("启动站立和推理 runtime")
            self.start_remote_policy()
            self.wait_for_remote_policy_ready()
        except Exception as exc:
            self.set_status("启动失败")
            self.enqueue_log("ERROR {}\n".format(exc))
            try:
                self.send_command(0.0, 0.0, 0.0, quiet=True)
            except Exception:
                pass

    def remote_runtime_monitor(self):
        if not self.remote_monitor_inflight:
            self.remote_monitor_inflight = True
            threading.Thread(target=self.remote_runtime_monitor_worker, daemon=True).start()
        self.root.after(2000, self.remote_runtime_monitor)

    def remote_runtime_monitor_worker(self):
        cmd = (
            "if pgrep -af '[a]1_rl_policy_real.*--execute' >/tmp/a1_rl_gui_runtime_pids.txt; then "
            "echo RUNNING; cat /tmp/a1_rl_gui_runtime_pids.txt; "
            "else echo STOPPED; fi; "
            "echo __FAULT__; "
            "grep -n 'FAULT' /tmp/a1_base/real_rl_policy_execute/execute.log 2>/dev/null | tail -n 1 || true"
        )
        try:
            out = run_ssh(self.ssh, cmd, timeout=4)
            lines = [line.strip() for line in out.splitlines() if line.strip()]
            running = bool(lines and lines[0] == "RUNNING")
            fault = ""
            if "__FAULT__" in lines:
                idx = lines.index("__FAULT__")
                if idx + 1 < len(lines):
                    fault = lines[idx + 1]
            self.output_queue.put(("runtime_monitor", running, fault))
        except Exception as exc:
            self.output_queue.put(("runtime_monitor_error", str(exc)))
        finally:
            self.remote_monitor_inflight = False

    def handle_runtime_monitor(self, running, fault):
        previous = self.remote_runtime_running
        self.remote_runtime_running = bool(running)
        if fault and fault != self.last_fault_line:
            self.last_fault_line = fault
            self.enqueue_log("REMOTE {}\n".format(fault))
        if previous is None:
            if running:
                if self.runtime_ready_event.is_set():
                    return
                self.status.set("远端 runtime 运行中")
            elif fault:
                self.status.set("保护退出，可按“保护后重启”")
            else:
                self.status.set("远端 runtime 未运行")
            return
        if previous != running:
            if running:
                if self.runtime_ready_event.is_set():
                    return
                self.set_status("远端 runtime 运行中")
            elif fault:
                self.set_status("保护退出，可按“保护后重启”")
            else:
                self.set_status("远端 runtime 已停止")

    def stop_a1_sport(self):
        commands = [
            "ps -eo pid,user,cmd | grep -E '[A]1_sport|[k]eep_program' || true",
            sudo_cmd(self.args.sudo_password, "pkill -TERM -f '[k]eep_program_alive|[k]eep_program_alive.sh|[s]tart.sh' || true"),
            sudo_cmd(self.args.sudo_password, "pkill -TERM -f '[A]1_sport' || true"),
            "sleep 1",
            sudo_cmd(self.args.sudo_password, "pkill -KILL -f '[k]eep_program_alive|[k]eep_program_alive.sh|[s]tart.sh' || true"),
            sudo_cmd(self.args.sudo_password, "pkill -KILL -f '[A]1_sport' || true"),
            "sleep 1",
            "ps -eo pid,user,cmd | grep -E '[A]1_sport|[k]eep_program' || true",
            sudo_cmd(self.args.sudo_password, "ss -uapn 2>/dev/null | grep -E '[A]1_sport|8007|8008|8082|192\\.168\\.123' || true"),
        ]
        out = run_ssh(self.ssh, "set -e; " + "; ".join(commands), timeout=20)
        self.enqueue_log(out)

    def run_preflight(self):
        cmd = "cd {} && bash scripts/25_real_rl_policy_preflight.sh".format(
            shlex.quote(self.args.remote_repo)
        )
        out = run_ssh(self.ssh, cmd, timeout=float(self.args.preflight_timeout))
        self.enqueue_log(out)

    def run_lowstate_check(self):
        env = {
            "A1_SUDO_PASSWORD": self.args.sudo_password,
            "A1_RL_PRIME_DAMPING": "YES",
            "A1_RL_DURATION": "2.0",
            "A1_RL_STAND_SEC": "0",
            "A1_RL_STARTUP_WAIT": "3",
            "A1_RL_LOG_EVERY_POLICY": "20",
            "A1_RL_TARGET_LOWPASS_HZ": "{:.3f}".format(float(self.target_lowpass_hz.get())),
            "A1_RL_ACTION_RATE": "{:.3f}".format(float(self.action_rate.get())),
            "A1_RL_GAIT_START_THRESHOLD": "{:.3f}".format(float(self.gait_threshold.get())),
            "A1_RL_DAMPING_KD": "{:.3f}".format(float(self.damping_kd.get())),
            "A1_RL_MAX_TRACKING_ERROR": "{:.3f}".format(float(self.max_tracking_error.get())),
        }
        env_text = " ".join("{}={}".format(k, shlex.quote(v)) for k, v in sorted(env.items()))
        cmd = (
            "cd {repo} && {env} bash scripts/22_real_rl_policy_dryrun.sh"
        ).format(
            repo=shlex.quote(self.args.remote_repo),
            env=env_text,
        )
        out = run_ssh(self.ssh, cmd, timeout=30)
        self.enqueue_log(out)
        if "LowState initialized" not in out or "PASS gogo a1 policy runtime finished" not in out:
            raise RuntimeError("LowState check did not complete cleanly")

    def stop_remote_runtime(self):
        kill_cmd = (
            "printf 'vx=0.000000\\nvy=0.000000\\nwz=0.000000\\n' > {teleop}; "
            "pkill -INT -f '[a]1_rl_policy_real.*--execute' || true; "
            "sleep 1; "
            "pgrep -af '[a]1_rl_policy_real.*--execute' || true"
        ).format(teleop=shlex.quote(self.args.teleop_file))
        out = run_ssh(self.ssh, kill_cmd, timeout=8)
        self.enqueue_log(out)

    def remote_policy_command(self):
        env = {
            "A1_CONFIRM_RL_POLICY": "YES",
            "A1_RL_TELEOP_FILE": self.args.teleop_file,
            "A1_RL_WAIT_COMMAND_BEFORE_POLICY": "YES",
            "A1_SUDO_PASSWORD": self.args.sudo_password,
            "A1_RL_DURATION": "{:.3f}".format(float(self.run_sec.get())),
            "A1_RL_STAND_SEC": "{:.3f}".format(float(self.stand_sec.get())),
            "A1_RL_KP_SCALE": "{:.3f}".format(float(self.kp_scale.get())),
            "A1_RL_KD_SCALE": "{:.3f}".format(float(self.kd_scale.get())),
            "A1_RL_TARGET_LOWPASS_HZ": "{:.3f}".format(float(self.target_lowpass_hz.get())),
            "A1_RL_ACTION_RATE": "{:.3f}".format(float(self.action_rate.get())),
            "A1_RL_DAMPING_KD": "{:.3f}".format(float(self.damping_kd.get())),
            "A1_RL_GAIT_START_THRESHOLD": "{:.3f}".format(float(self.gait_threshold.get())),
            "A1_RL_MAX_TRACKING_ERROR": "{:.3f}".format(float(self.max_tracking_error.get())),
            "A1_RL_TELEOP_TIMEOUT_SEC": "{:.3f}".format(float(self.args.teleop_timeout)),
            "GOGO_TELEOP_VX": "0",
            "GOGO_TELEOP_VY": "0",
            "GOGO_TELEOP_WZ": "0",
        }
        env_text = " ".join("{}={}".format(k, shlex.quote(v)) for k, v in sorted(env.items()))
        return "cd {} && {} bash scripts/23_real_rl_policy_execute.sh".format(
            shlex.quote(self.args.remote_repo),
            env_text,
        )

    def start_remote_policy(self):
        cmd = self.remote_policy_command()
        self.reset_runtime_events()
        self.enqueue_log("$ ssh {} '{}'\n".format(self.args.host, cmd))
        DEFAULT_POLICY_LOG.write_text("$ {}\n".format(cmd), encoding="utf-8")
        self.policy_proc = subprocess.Popen(
            self.ssh.base_command() + [cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
            preexec_fn=os.setsid,
        )
        self.reader_thread = threading.Thread(target=self.read_policy_output, daemon=True)
        self.reader_thread.start()

    def reset_runtime_events(self):
        self.runtime_lowstate_event.clear()
        self.runtime_ready_event.clear()
        self.runtime_fault_event.clear()
        self.last_fault_line = ""

    def wait_for_remote_policy_ready(self):
        lowstate_timeout = float(self.args.runtime_start_timeout)
        if not self.runtime_lowstate_event.wait(lowstate_timeout):
            if self.runtime_fault_event.is_set():
                raise RuntimeError("runtime faulted before LowState initialization")
            raise RuntimeError("runtime did not report LowState initialized within {:.1f}s".format(lowstate_timeout))

        stand_timeout = float(self.stand_sec.get()) + float(self.args.ready_timeout_margin)
        stand_timeout = max(stand_timeout, 3.0)
        if not self.runtime_ready_event.wait(stand_timeout):
            if self.runtime_fault_event.is_set():
                raise RuntimeError("runtime faulted before stand complete")
            if self.policy_proc is not None and self.policy_proc.poll() is None:
                self.runtime_ready_event.set()
                self.enqueue_log(
                    "WARN runtime did not print STAND complete; "
                    "falling back to elapsed stand timeout. "
                    "Sync and rebuild the remote runtime for exact ready detection.\n"
                )
                self.set_status("推理就绪(按时间判断)，等待速度命令")
                return
            raise RuntimeError("runtime did not report stand complete within {:.1f}s".format(stand_timeout))

        self.set_status("推理就绪，等待速度命令")

    def handle_policy_output_line(self, line):
        if "LowState initialized" in line:
            self.runtime_lowstate_event.set()
            self.output_queue.put(("status", "LowState OK，正在插值起立"))
        if "STAND complete" in line:
            self.runtime_ready_event.set()
            self.output_queue.put(("status", "推理就绪，等待速度命令"))
        if "POLICY started" in line:
            self.runtime_ready_event.set()
            self.output_queue.put(("status", "策略推理已开始"))
        if "FAULT:" in line or line.startswith("FAULT"):
            self.runtime_fault_event.set()
            self.output_queue.put(("status", "保护退出，可按“保护后重启”"))

    def read_policy_output(self):
        proc = self.policy_proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            self.enqueue_log(line)
            self.handle_policy_output_line(line)
            with DEFAULT_POLICY_LOG.open("a", encoding="utf-8") as log_file:
                log_file.write(line)
        code = proc.wait()
        self.enqueue_log("[policy exited code={}]\n".format(code))
        if self.runtime_fault_event.is_set():
            self.set_status("保护退出，可按“保护后重启”")
        else:
            self.set_status("runtime 已退出 code={}".format(code))

    def stop_policy(self):
        threading.Thread(target=self.stop_policy_worker, daemon=True).start()

    def stop_policy_worker(self):
        self.set_status("发送阻尼停止")
        try:
            self.send_command(0.0, 0.0, 0.0, quiet=True)
        except Exception as exc:
            self.enqueue_log("ERROR zero before stop: {}\n".format(exc))
        kill_cmd = (
            "printf 'vx=0.000000\\nvy=0.000000\\nwz=0.000000\\n' > {teleop}; "
            "pkill -INT -f '[a]1_rl_policy_real.*--execute' || true; "
            "sleep 1; "
            "pgrep -af '[a]1_rl_policy_real.*--execute' || true"
        ).format(
            teleop=shlex.quote(self.args.teleop_file)
        )
        try:
            out = run_ssh(self.ssh, kill_cmd, timeout=8)
            self.enqueue_log(out)
        except Exception as exc:
            self.enqueue_log("ERROR remote stop: {}\n".format(exc))
        if self.policy_proc is not None and self.policy_proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.policy_proc.pid), signal.SIGINT)
            except Exception:
                pass
        self.set_status("已请求停止")

    def on_close(self):
        if self.policy_proc is not None and self.policy_proc.poll() is None:
            if not messagebox.askyesno("退出", "策略 runtime 仍在运行，是否先进入阻尼并退出？"):
                return
            self.stop_policy_worker()
            time.sleep(0.4)
        try:
            self.send_command(0.0, 0.0, 0.0, quiet=True)
        except Exception:
            pass
        self.writer.stop()
        self.root.destroy()


def parse_args():
    parser = argparse.ArgumentParser(description="A1 RL WiFi stand-up GUI launcher")
    parser.add_argument("--host", default=os.environ.get("A1_ROBOT_UP_IP", DEFAULT_HOST))
    parser.add_argument("--user", default=os.environ.get("A1_ROBOT_SSH_USER", DEFAULT_USER))
    parser.add_argument("--interface", default=DEFAULT_INTERFACE)
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument("--proxy", default=DEFAULT_PROXY)
    parser.add_argument("--identity-file")
    parser.add_argument("--connect-timeout", default=5, type=int)
    parser.add_argument("--ssh-timeout", default=10.0, type=float)
    parser.add_argument("--remote-repo", default=DEFAULT_REMOTE_REPO)
    parser.add_argument("--teleop-file", default=DEFAULT_TELEOP_FILE)
    parser.add_argument("--sudo-password", default=os.environ.get("A1_ROBOT_SSH_PASSWORD", "123"))
    parser.add_argument("--stand-sec", default=6.0, type=float)
    parser.add_argument("--duration", default=3600.0, type=float)
    parser.add_argument("--kp-scale", default=1.0, type=float)
    parser.add_argument("--kd-scale", default=1.0, type=float)
    parser.add_argument("--target-lowpass-hz", default=12.0, type=float)
    parser.add_argument("--action-rate", default=0.0, type=float)
    parser.add_argument("--damping-kd", default=4.0, type=float)
    parser.add_argument("--gait-threshold", default=0.0, type=float)
    parser.add_argument("--max-tracking-error", default=1.20, type=float)
    parser.add_argument("--teleop-timeout", default=1.0, type=float)
    parser.add_argument("--preflight-timeout", default=180.0, type=float)
    parser.add_argument("--runtime-start-timeout", default=45.0, type=float)
    parser.add_argument("--ready-timeout-margin", default=12.0, type=float)
    parser.add_argument("--step-vx", default=0.0, type=float, help=argparse.SUPPRESS)
    parser.add_argument("--step-vy", default=0.0, type=float, help=argparse.SUPPRESS)
    parser.add_argument("--step-wz", default=0.0, type=float, help=argparse.SUPPRESS)
    parser.add_argument("--joy-max-vx", default=1.90, type=float)
    parser.add_argument("--joy-max-vy", default=0.75, type=float)
    parser.add_argument("--joy-max-wz", default=1.10, type=float)
    parser.add_argument("--attach-running", action="store_true", help="Open teleop GUI attached to a running remote runtime; manual restart remains available")
    parser.add_argument("--no-auto-start", dest="auto_start", action="store_false")
    parser.set_defaults(auto_start=True)
    args = parser.parse_args()
    if args.attach_running:
        args.auto_start = False
    return args


def main():
    args = parse_args()
    if tk is None:
        print("ERROR: tkinter is unavailable. On Ubuntu install python3-tk, or run this GUI on the local operator PC.", file=sys.stderr)
        return 2
    root = tk.Tk()
    A1WifiStandGui(root, args)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
