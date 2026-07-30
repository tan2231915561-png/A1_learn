#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mobile web controller for the Unitree A1 RL real-policy runtime."""

import argparse
import collections
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
try:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from urllib.parse import parse_qs, urlparse
    import socketserver
except ImportError:  # pragma: no cover
    from BaseHTTPServer import BaseHTTPRequestHandler, HTTPServer
    from urlparse import parse_qs, urlparse
    import SocketServer as socketserver


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_TELEOP_FILE = "/tmp/a1_rl_teleop_cmd.txt"
DEFAULT_BIND = "0.0.0.0"
DEFAULT_PORT = 8088
MAX_VX = 1.90
MAX_VY = 0.75
MAX_WZ = 1.10


INDEX_HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <title>A1 RL 控制台</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #101417;
      --panel: #171d22;
      --panel2: #202830;
      --line: #34414b;
      --text: #f0f4f6;
      --muted: #9fb0bc;
      --green: #38c172;
      --yellow: #f2b84b;
      --red: #e95656;
      --blue: #4da3ff;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      min-height: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
      overscroll-behavior: none;
    }
    button, input { font: inherit; }
    input:disabled { opacity: 0.45; }
    input[type="checkbox"] {
      width: 22px;
      min-width: 22px;
      height: 22px;
      padding: 0;
      accent-color: var(--blue);
    }
    .app {
      width: min(1120px, 100%);
      margin: 0 auto;
      padding: max(12px, env(safe-area-inset-top)) 12px max(16px, env(safe-area-inset-bottom));
    }
    .top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 8px 2px 12px;
    }
    h1 {
      margin: 0;
      font-size: 21px;
      font-weight: 700;
    }
    .status {
      min-width: 0;
      padding: 7px 10px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      font-size: 14px;
    }
    .command {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
      margin-bottom: 10px;
    }
    .metric {
      padding: 9px 10px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
    }
    .metric span {
      display: block;
      color: var(--muted);
      font-size: 12px;
    }
    .metric strong {
      display: block;
      margin-top: 2px;
      font-size: 20px;
      font-weight: 700;
    }
    .actions {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px;
      margin: 10px 0;
    }
    .btn {
      min-height: 48px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel2);
      color: var(--text);
      font-weight: 700;
      touch-action: manipulation;
    }
    .btn:disabled {
      opacity: 0.55;
      transform: none;
    }
    .btn:active, .btn.active { transform: translateY(1px); filter: brightness(1.16); }
    .btn.primary { background: #145a38; border-color: #217a50; }
    .btn.warn { background: #5c4317; border-color: #866022; }
    .btn.stop { background: #681d1d; border-color: #993232; }
    .sticks {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-top: 10px;
    }
    .stick-panel, .pad-panel, .settings, .log-panel {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      padding: 10px;
    }
    .panel-title {
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 8px;
    }
    .stick {
      position: relative;
      width: min(42vw, 250px);
      max-width: 100%;
      aspect-ratio: 1 / 1;
      margin: 0 auto;
      border-radius: 50%;
      border: 1px solid #465864;
      background:
        linear-gradient(90deg, transparent 49.5%, #34414b 49.5%, #34414b 50.5%, transparent 50.5%),
        linear-gradient(0deg, transparent 49.5%, #34414b 49.5%, #34414b 50.5%, transparent 50.5%),
        #13191e;
      touch-action: none;
      user-select: none;
    }
    .knob {
      position: absolute;
      left: 50%;
      top: 50%;
      width: 34%;
      aspect-ratio: 1 / 1;
      border-radius: 50%;
      background: var(--blue);
      border: 2px solid #acd4ff;
      transform: translate(-50%, -50%);
      box-shadow: 0 8px 22px rgba(0,0,0,0.35);
      pointer-events: none;
    }
    .pad-panel {
      margin-top: 10px;
    }
    .pad-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      grid-template-areas:
        ". w . q e"
        "a s d q e";
      gap: 8px;
      touch-action: none;
    }
    .hold {
      min-height: 54px;
      border: 1px solid #4b5c68;
      border-radius: 8px;
      background: #1e2730;
      color: var(--text);
      font-weight: 800;
      touch-action: none;
      user-select: none;
    }
    .hold[data-key="w"] { grid-area: w; }
    .hold[data-key="s"] { grid-area: s; }
    .hold[data-key="a"] { grid-area: a; }
    .hold[data-key="d"] { grid-area: d; }
    .hold[data-key="q"] { grid-area: q; }
    .hold[data-key="e"] { grid-area: e; }
    .settings {
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 8px;
      margin-top: 10px;
    }
    label {
      display: flex;
      flex-direction: column;
      gap: 4px;
      color: var(--muted);
      font-size: 12px;
    }
    .checkbox-label {
      justify-content: center;
      align-items: flex-start;
    }
    .disabled-control { opacity: 0.62; }
    input {
      min-width: 0;
      height: 38px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #0f1519;
      color: var(--text);
      padding: 0 8px;
    }
    .log-panel {
      margin-top: 10px;
      min-height: 140px;
      max-height: 28vh;
      overflow: auto;
      white-space: pre-wrap;
      font: 12px/1.35 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      color: #c8d3da;
    }
    @media (max-width: 720px) {
      .app { padding-left: 10px; padding-right: 10px; }
      .top { align-items: stretch; flex-direction: column; }
      .command { grid-template-columns: repeat(3, 1fr); }
      .actions { grid-template-columns: repeat(2, 1fr); }
      .sticks { grid-template-columns: 1fr 1fr; }
      .stick { width: min(43vw, 210px); }
      .settings { grid-template-columns: repeat(3, minmax(0, 1fr)); }
      .pad-grid { gap: 7px; }
      .hold { min-height: 50px; }
    }
  </style>
</head>
<body>
  <main class="app">
    <section class="top">
      <h1>A1 RL 控制台</h1>
      <div id="status" class="status">连接中</div>
    </section>

    <section class="command">
      <div class="metric"><span>vx</span><strong id="vxText">0.00</strong></div>
      <div class="metric"><span>vy</span><strong id="vyText">0.00</strong></div>
      <div class="metric"><span>wz</span><strong id="wzText">0.00</strong></div>
    </section>

    <section class="actions">
      <button id="startBtn" class="btn primary">起立/推理</button>
      <button id="restartBtn" class="btn warn">保护后重启</button>
      <button id="zeroBtn" class="btn">归零</button>
      <button id="stopBtn" class="btn stop">阻尼停止</button>
    </section>

    <section class="sticks">
      <div class="stick-panel">
        <div class="panel-title">平移</div>
        <div id="moveStick" class="stick"><div class="knob"></div></div>
      </div>
      <div class="stick-panel">
        <div class="panel-title">转向</div>
        <div id="yawStick" class="stick"><div class="knob"></div></div>
      </div>
    </section>

    <section class="pad-panel">
      <div class="panel-title">按键</div>
      <div class="pad-grid">
        <button class="hold" data-key="w">W</button>
        <button class="hold" data-key="a">A</button>
        <button class="hold" data-key="s">S</button>
        <button class="hold" data-key="d">D</button>
        <button class="hold" data-key="q">Q</button>
        <button class="hold" data-key="e">E</button>
      </div>
    </section>

    <section class="settings">
      <label>前进最大<input id="maxVx" type="number" step="0.01" value="1.90"></label>
      <label>横移最大<input id="maxVy" type="number" step="0.01" value="0.75"></label>
      <label>转向最大<input id="maxWz" type="number" step="0.01" value="1.10"></label>
      <label>起立秒<input id="standSec" type="number" step="0.1" value="6.0"></label>
      <label>推理秒<input id="duration" type="number" step="1" value="3600"></label>
      <label>低通 Hz<input id="lowpass" type="number" step="0.5" value="12.0"></label>
      <label id="lowpassOffLabel" class="checkbox-label">关闭低通<input id="disableLowpass" type="checkbox"></label>
      <label>Kp 比例<input id="kpScale" type="number" step="0.05" value="1.0"></label>
      <label>Kd 比例<input id="kdScale" type="number" step="0.05" value="1.0"></label>
      <label>跟踪误差<input id="trackErr" type="number" step="0.05" value="1.20"></label>
      <label>超时秒<input id="teleopTimeout" type="number" step="0.1" value="1.0"></label>
    </section>

    <section id="log" class="log-panel"></section>
  </main>

  <script>
    const HARD = {vx: 1.90, vy: 0.75, wz: 1.10};
    const keyDirs = {
      w: [1, 0, 0], s: [-1, 0, 0],
      a: [0, 1, 0], d: [0, -1, 0],
      q: [0, 0, 1], e: [0, 0, -1],
      ArrowUp: [1, 0, 0], ArrowDown: [-1, 0, 0],
      ArrowLeft: [0, 0, 1], ArrowRight: [0, 0, -1]
	    };
	    let cmd = {vx: 0, vy: 0, wz: 0};
	    let keys = new Set();
	    let lastSend = 0;
	    let stopping = false;
	    const STICK_DEADZONE = 0.08;

    function num(id, fallback) {
      const value = parseFloat(document.getElementById(id).value);
      return Number.isFinite(value) ? value : fallback;
    }
	    function clamp(value, lo, hi) {
	      return Math.max(lo, Math.min(hi, value));
	    }
	    function axisSign(value) {
	      if (Math.abs(value) < STICK_DEADZONE) return 0;
	      return value > 0 ? 1 : -1;
	    }
    function maxVx() { return clamp(Math.abs(num('maxVx', 1.90)), 0, HARD.vx); }
    function maxVy() { return clamp(Math.abs(num('maxVy', 0.75)), 0, HARD.vy); }
    function maxWz() { return clamp(Math.abs(num('maxWz', 1.10)), 0, HARD.wz); }
    function updateCommandText() {
      document.getElementById('vxText').textContent = cmd.vx.toFixed(2);
      document.getElementById('vyText').textContent = cmd.vy.toFixed(2);
      document.getElementById('wzText').textContent = cmd.wz.toFixed(2);
    }
    async function postJson(path, payload) {
      const res = await fetch(path, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload || {})
      });
      if (!res.ok) throw new Error(await res.text());
      return await res.json();
    }
    async function sendCommand(force) {
      updateCommandText();
      const now = performance.now();
      if (!force && now - lastSend < 45) return;
      lastSend = now;
      try {
        const data = await postJson('/api/cmd', cmd);
        cmd = {vx: data.command.vx, vy: data.command.vy, wz: data.command.wz};
        updateCommandText();
      } catch (err) {
        document.getElementById('status').textContent = '命令发送失败';
      }
    }
    function beaconZero() {
      cmd = {vx: 0, vy: 0, wz: 0};
      updateCommandText();
      const payload = JSON.stringify(cmd);
      if (navigator.sendBeacon) {
        const blob = new Blob([payload], {type: 'application/json'});
        navigator.sendBeacon('/api/cmd', blob);
        return;
      }
      fetch('/api/cmd', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: payload,
        keepalive: true
      }).catch(() => {});
    }
    function setCmd(vx, vy, wz, force) {
      cmd.vx = clamp(vx, -HARD.vx, HARD.vx);
      cmd.vy = clamp(vy, -HARD.vy, HARD.vy);
      cmd.wz = clamp(wz, -HARD.wz, HARD.wz);
      sendCommand(force);
    }
    function applyKeys() {
      let sx = 0, sy = 0, sw = 0;
      keys.forEach((key) => {
        const d = keyDirs[key];
        if (d) { sx += d[0]; sy += d[1]; sw += d[2]; }
      });
      sx = sx > 0 ? 1 : (sx < 0 ? -1 : 0);
      sy = sy > 0 ? 1 : (sy < 0 ? -1 : 0);
      sw = sw > 0 ? 1 : (sw < 0 ? -1 : 0);
      setCmd(sx * maxVx(), sy * maxVy(), sw * maxWz(), true);
    }
    function clearKeys() {
      keys.clear();
      document.querySelectorAll('.hold.active').forEach((el) => el.classList.remove('active'));
    }
    document.addEventListener('keydown', (ev) => {
      const key = ev.key.length === 1 ? ev.key.toLowerCase() : ev.key;
      if (key === 'Escape') {
        ev.preventDefault();
        emergencyStop();
        return;
      }
      if (!keyDirs[key]) return;
      ev.preventDefault();
      keys.add(key);
      applyKeys();
    });
    document.addEventListener('keyup', (ev) => {
      const key = ev.key.length === 1 ? ev.key.toLowerCase() : ev.key;
      if (!keyDirs[key]) return;
      ev.preventDefault();
      keys.delete(key);
      applyKeys();
    });
    document.querySelectorAll('.hold').forEach((button) => {
      const key = button.dataset.key;
      const down = (ev) => {
        ev.preventDefault();
        button.classList.add('active');
        keys.add(key);
        if (ev.pointerId !== undefined) button.setPointerCapture(ev.pointerId);
        applyKeys();
      };
      const up = (ev) => {
        ev.preventDefault();
        button.classList.remove('active');
        keys.delete(key);
        applyKeys();
      };
      button.addEventListener('pointerdown', down);
      button.addEventListener('pointerup', up);
      button.addEventListener('pointercancel', up);
      button.addEventListener('lostpointercapture', up);
    });

    class Stick {
      constructor(el, mode) {
        this.el = el;
        this.knob = el.querySelector('.knob');
        this.mode = mode;
        this.active = false;
        this.pointer = null;
        el.addEventListener('pointerdown', (ev) => this.start(ev));
        el.addEventListener('pointermove', (ev) => this.move(ev));
        el.addEventListener('pointerup', (ev) => this.end(ev));
        el.addEventListener('pointercancel', (ev) => this.end(ev));
      }
      start(ev) {
        ev.preventDefault();
        clearKeys();
        this.active = true;
        this.pointer = ev.pointerId;
        this.el.setPointerCapture(ev.pointerId);
        this.move(ev);
      }
      move(ev) {
        if (!this.active || ev.pointerId !== this.pointer) return;
        ev.preventDefault();
        const rect = this.el.getBoundingClientRect();
        const cx = rect.left + rect.width / 2;
        const cy = rect.top + rect.height / 2;
        let nx = (ev.clientX - cx) / (rect.width / 2);
        let ny = (ev.clientY - cy) / (rect.height / 2);
        const mag = Math.hypot(nx, ny);
        if (mag > 1) { nx /= mag; ny /= mag; }
	        const travel = rect.width * 0.33;
	        this.knob.style.transform = `translate(calc(-50% + ${nx * travel}px), calc(-50% + ${ny * travel}px))`;
	        if (this.mode === 'move') {
	          setCmd(-axisSign(ny) * maxVx(), -axisSign(nx) * maxVy(), cmd.wz, false);
	        } else {
	          setCmd(cmd.vx, cmd.vy, -axisSign(nx) * maxWz(), false);
	        }
	      }
      end(ev) {
        if (!this.active || ev.pointerId !== this.pointer) return;
        ev.preventDefault();
        this.active = false;
        this.pointer = null;
        this.knob.style.transform = 'translate(-50%, -50%)';
        if (this.mode === 'move') {
          setCmd(0, 0, cmd.wz, true);
        } else {
          setCmd(cmd.vx, cmd.vy, 0, true);
        }
      }
    }
    new Stick(document.getElementById('moveStick'), 'move');
    new Stick(document.getElementById('yawStick'), 'yaw');

	    function settingsPayload() {
	      const disableLowpass = document.getElementById('disableLowpass').checked;
	      return {
	        stand_sec: num('standSec', 6.0),
	        duration: num('duration', 3600),
	        target_lowpass_hz: disableLowpass ? 0 : num('lowpass', 12.0),
	        disable_lowpass: disableLowpass,
	        kp_scale: num('kpScale', 1.0),
	        kd_scale: num('kdScale', 1.0),
	        max_tracking_error: num('trackErr', 1.20),
	        teleop_timeout: num('teleopTimeout', 1.0)
	      };
	    }
	    function syncLowpassControl() {
	      const disableLowpass = document.getElementById('disableLowpass').checked;
	      const lowpass = document.getElementById('lowpass');
	      lowpass.disabled = disableLowpass;
	      lowpass.parentElement.classList.toggle('disabled-control', disableLowpass);
	      document.getElementById('lowpassOffLabel').classList.toggle('active', disableLowpass);
	    }
	    document.getElementById('disableLowpass').addEventListener('change', syncLowpassControl);
	    syncLowpassControl();
	    document.getElementById('startBtn').onclick = () => postJson('/api/start', settingsPayload()).then(pollStatus).catch(showError);
    document.getElementById('restartBtn').onclick = () => postJson('/api/restart', settingsPayload()).then(pollStatus).catch(showError);
    document.getElementById('zeroBtn').onclick = () => { clearKeys(); setCmd(0, 0, 0, true); };
    document.getElementById('stopBtn').onclick = () => emergencyStop();
    function showError(err) {
      document.getElementById('status').textContent = String(err.message || err);
    }
    async function emergencyStop() {
      if (stopping) return;
      stopping = true;
      clearKeys();
      cmd = {vx: 0, vy: 0, wz: 0};
      updateCommandText();
      try {
        await sendCommand(true);
        await postJson('/api/stop', {});
        await pollStatus();
      } catch (err) {
        showError(err);
      } finally {
        stopping = false;
      }
    }
    function updateButtons(data) {
      document.getElementById('startBtn').disabled = !!(data.launching || data.running);
      document.getElementById('restartBtn').disabled = !!data.launching;
      document.getElementById('stopBtn').disabled = !!stopping;
    }
    async function pollStatus() {
      try {
        const res = await fetch('/api/status', {cache: 'no-store'});
        const data = await res.json();
        let text = data.status;
        if (data.launching) text = `启动中 · ${text}`;
        else if (data.running) text = `运行中 · ${text}`;
        document.getElementById('status').textContent = text;
        updateButtons(data);
        if (data.command) {
          cmd = data.command;
          updateCommandText();
        }
        document.getElementById('log').textContent = (data.logs || []).join('');
      } catch (err) {
        document.getElementById('status').textContent = '连接断开';
      }
    }
    setInterval(() => {
      if (Math.abs(cmd.vx) + Math.abs(cmd.vy) + Math.abs(cmd.wz) > 0.0001) sendCommand(true);
    }, 250);
    window.addEventListener('blur', () => {
      clearKeys();
      setCmd(0, 0, 0, true);
    });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        clearKeys();
        beaconZero();
      }
    });
    window.addEventListener('pagehide', () => {
      clearKeys();
      beaconZero();
    });
    setInterval(pollStatus, 1000);
    setCmd(0, 0, 0, true);
    pollStatus();
  </script>
</body>
</html>
'''


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def mkdir_p(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def shell_join(parts):
    return " ".join(shlex.quote(str(part)) for part in parts)


def parse_float(data, key, default, lo, hi):
    try:
        value = float(data.get(key, default))
    except (TypeError, ValueError):
        value = default
    return clamp(value, lo, hi)


def parse_bool(data, key, default=False):
    value = data.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(default)


def parse_target_lowpass_hz(data, default):
    if parse_bool(data, "disable_lowpass"):
        return 0.0
    return parse_float(data, "target_lowpass_hz", default, 0.0, 100.0)


def parse_command_text(text):
    tokens = text.replace("\n", " ").split()
    if len(tokens) == 3 and all("=" not in token for token in tokens):
        try:
            return {
                "vx": clamp(float(tokens[0]), -MAX_VX, MAX_VX),
                "vy": clamp(float(tokens[1]), -MAX_VY, MAX_VY),
                "wz": clamp(float(tokens[2]), -MAX_WZ, MAX_WZ),
            }
        except ValueError:
            return None
    values = {}
    for token in tokens:
        if "=" not in token:
            continue
        key, value_text = token.split("=", 1)
        if key in ("vx", "vy", "wz"):
            try:
                values[key] = float(value_text)
            except ValueError:
                return None
    if not all(key in values for key in ("vx", "vy", "wz")):
        return None
    return {
        "vx": clamp(values["vx"], -MAX_VX, MAX_VX),
        "vy": clamp(values["vy"], -MAX_VY, MAX_VY),
        "wz": clamp(values["wz"], -MAX_WZ, MAX_WZ),
    }


def commands_differ(left, right):
    return any(abs(float(left[key]) - float(right[key])) > 1.0e-6 for key in ("vx", "vy", "wz"))


class A1MobileController(object):
    def __init__(self, args):
        self.args = args
        self.repo_root = os.path.abspath(args.repo_root)
        self.teleop_file = args.teleop_file
        self.sudo_password = args.sudo_password
        self.policy_profile = args.policy_profile
        self.runtime_name = "a1_dreamwaq_policy_real" if self.policy_profile == "dreamwaq" else "a1_rl_policy_real"
        self.runtime_pattern = "[{}]{}.*--execute".format(self.runtime_name[0], self.runtime_name[1:])
        self.preflight_script = "scripts/34_real_dreamwaq_preflight.sh" if self.policy_profile == "dreamwaq" else "scripts/25_real_rl_policy_preflight.sh"
        self.dryrun_script = "scripts/35_real_dreamwaq_dryrun.sh" if self.policy_profile == "dreamwaq" else "scripts/22_real_rl_policy_dryrun.sh"
        self.execute_script = "scripts/36_real_dreamwaq_execute.sh" if self.policy_profile == "dreamwaq" else "scripts/23_real_rl_policy_execute.sh"
        self.lock = threading.RLock()
        self.logs = collections.deque(maxlen=300)
        self.status = "未启动"
        self.command = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
        self.target_command = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
        self.policy_proc = None
        self.reader_thread = None
        self.launch_thread = None
        self.cancel_launch = False
        self.last_external_check = 0.0
        self.external_running = False
        self.last_fault_line = ""
        self.write_command(0.0, 0.0, 0.0, immediate=True)

    def log(self, text):
        stamp = time.strftime("%H:%M:%S")
        with self.lock:
            for line in text.splitlines(True):
                if line.endswith("\n"):
                    self.logs.append("{} {}\n".format(stamp, line[:-1]))
                else:
                    self.logs.append("{} {}\n".format(stamp, line))

    def set_status(self, status):
        with self.lock:
            self.status = status
        self.log("STATUS {}".format(status))

    def sudo_cmd(self, command):
        if self.sudo_password:
            return "printf '%s\\n' {} | sudo -S -p '' {}".format(
                shlex.quote(self.sudo_password),
                command,
            )
        return "sudo {}".format(command)

    def redact_command(self, command):
        if not self.sudo_password:
            return command
        redacted = command.replace(self.sudo_password, "***")
        redacted = redacted.replace(shlex.quote(self.sudo_password), "'***'")
        return redacted

    def run_shell(self, command, timeout, log_output=True):
        proc = subprocess.Popen(
            command,
            cwd=self.repo_root,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            preexec_fn=os.setsid,
        )
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
            out, _ = proc.communicate()
            raise RuntimeError("command timed out after {:.1f}s: {}".format(
                timeout, self.redact_command(command)
            ))
        if out and log_output:
            self.log(out)
        if proc.returncode != 0:
            raise RuntimeError("command failed with code {}: {}".format(
                proc.returncode, self.redact_command(command)
            ))
        return out or ""

    def write_command_file_locked(self, command):
        directory = os.path.dirname(self.teleop_file) or "."
        mkdir_p(directory)
        tmp_path = "{}.{}.{}.tmp".format(self.teleop_file, os.getpid(), threading.get_ident())
        with open(tmp_path, "w") as stream:
            stream.write(
                "vx={:.6f}\nvy={:.6f}\nwz={:.6f}\n".format(
                    command["vx"], command["vy"], command["wz"]
                )
            )
        os.rename(tmp_path, self.teleop_file)

    def write_command(self, vx, vy, wz, immediate=False):
        vx = clamp(float(vx), -MAX_VX, MAX_VX)
        vy = clamp(float(vy), -MAX_VY, MAX_VY)
        wz = clamp(float(wz), -MAX_WZ, MAX_WZ)
        with self.lock:
            self.target_command = {"vx": vx, "vy": vy, "wz": wz}
            self.command = dict(self.target_command)
            self.write_command_file_locked(self.command)
            return dict(self.command)

    def read_command_file(self):
        try:
            with open(self.teleop_file, "r") as stream:
                return parse_command_text(stream.read())
        except IOError:
            return None

    def runtime_running_fast(self):
        with self.lock:
            proc = self.policy_proc
        if proc is not None and proc.poll() is None:
            return True
        now = time.monotonic()
        if now - self.last_external_check < 2.0:
            return self.external_running
        try:
            out = self.run_shell("pgrep -af {} || true".format(shlex.quote(self.runtime_pattern)), 2, log_output=False)
            running = bool(out.strip())
        except Exception:
            running = False
        with self.lock:
            self.last_external_check = now
            self.external_running = running
        return running

    def stop_runtime(self, cancel_launch=True):
        if cancel_launch:
            self.cancel_launch = True
        self.write_command(0.0, 0.0, 0.0, immediate=True)
        with self.lock:
            proc = self.policy_proc
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            except Exception as exc:
                self.log("WARN kill process group failed: {}".format(exc))
        command = (
            "printf 'vx=0.000000\\nvy=0.000000\\nwz=0.000000\\n' > {teleop}; "
            "pkill -INT -f '[{first}]{rest}.*--execute' || true; "
            "{sudo_int} || true; "
            "sleep 1; "
            "pkill -TERM -f '[{first}]{rest}.*--execute' || true; "
            "{sudo_term} || true; "
            "pgrep -af '[{first}]{rest}.*--execute' || true"
        ).format(
            teleop=shlex.quote(self.teleop_file),
            first=self.runtime_name[0], rest=self.runtime_name[1:],
            sudo_int=self.sudo_cmd("pkill -INT -f '[{}]{}.*--execute'".format(self.runtime_name[0], self.runtime_name[1:])),
            sudo_term=self.sudo_cmd("pkill -TERM -f '[{}]{}.*--execute'".format(self.runtime_name[0], self.runtime_name[1:])),
        )
        try:
            self.run_shell(command, 8)
        except Exception as exc:
            self.log("WARN stop runtime: {}".format(exc))
        self.set_status("已请求阻尼停止")

    def stop_a1_sport(self):
        commands = [
            "ps -eo pid,user,cmd | grep -E '[A]1_sport|[k]eep_program' || true",
            self.sudo_cmd("pkill -TERM -f '[k]eep_program_alive|[k]eep_program_alive.sh|[s]tart.sh' || true"),
            self.sudo_cmd("pkill -TERM -f '[A]1_sport' || true"),
            "sleep 1",
            self.sudo_cmd("pkill -KILL -f '[k]eep_program_alive|[k]eep_program_alive.sh|[s]tart.sh' || true"),
            self.sudo_cmd("pkill -KILL -f '[A]1_sport' || true"),
            "sleep 1",
            "ps -eo pid,user,cmd | grep -E '[A]1_sport|[k]eep_program' || true",
            self.sudo_cmd("ss -uapn 2>/dev/null | grep -E '[A]1_sport|8007|8008|8082|192\\.168\\.123' || true"),
        ]
        self.run_shell("set -e; " + "; ".join(commands), 20)

    def env_from_params(self, params, dryrun=False):
        env = {
            "A1_SUDO_PASSWORD": self.sudo_password,
            "A1_RL_TELEOP_FILE": self.teleop_file,
            "A1_RL_TARGET_LOWPASS_HZ": "{:.3f}".format(
                parse_target_lowpass_hz(params, self.args.target_lowpass_hz)
            ),
            "A1_RL_ACTION_RATE": "{:.3f}".format(parse_float(params, "action_rate", self.args.action_rate, 0.0, 100.0)),
            "A1_RL_GAIT_START_THRESHOLD": "{:.3f}".format(parse_float(params, "gait_threshold", self.args.gait_threshold, 0.0, 2.0)),
            "A1_RL_DAMPING_KD": "{:.3f}".format(parse_float(params, "damping_kd", self.args.damping_kd, 0.0, 20.0)),
            "A1_RL_MAX_TRACKING_ERROR": "{:.3f}".format(parse_float(params, "max_tracking_error", self.args.max_tracking_error, 0.05, 5.0)),
            "GOGO_TELEOP_VX": "0",
            "GOGO_TELEOP_VY": "0",
            "GOGO_TELEOP_WZ": "0",
        }
        if dryrun:
            env.update({
                "A1_RL_PRIME_DAMPING": "YES",
                "A1_RL_DURATION": "2.0",
                "A1_RL_STAND_SEC": "0",
                "A1_RL_STARTUP_WAIT": "3",
                "A1_RL_LOG_EVERY_POLICY": "20",
            })
        else:
            env.update({
                "A1_CONFIRM_RL_POLICY": "YES",
                "A1_RL_WAIT_COMMAND_BEFORE_POLICY": "YES",
                "A1_RL_DURATION": "{:.3f}".format(parse_float(params, "duration", self.args.duration, 1.0, 86400.0)),
                "A1_RL_STAND_SEC": "{:.3f}".format(parse_float(params, "stand_sec", self.args.stand_sec, 0.0, 30.0)),
                "A1_RL_KP_SCALE": "{:.3f}".format(parse_float(params, "kp_scale", self.args.kp_scale, 0.0, 3.0)),
                "A1_RL_KD_SCALE": "{:.3f}".format(parse_float(params, "kd_scale", self.args.kd_scale, 0.0, 3.0)),
                "A1_RL_TELEOP_TIMEOUT_SEC": "{:.3f}".format(parse_float(params, "teleop_timeout", self.args.teleop_timeout, 0.1, 10.0)),
            })
        return env

    def env_prefix(self, env):
        return " ".join("{}={}".format(key, shlex.quote(str(value))) for key, value in sorted(env.items()))

    def run_preflight(self):
        self.run_shell("bash {}".format(self.preflight_script), self.args.preflight_timeout)

    def run_lowstate_check(self, params):
        env = self.env_from_params(params, dryrun=True)
        out = self.run_shell(
            "{} bash {}".format(self.env_prefix(env), self.dryrun_script),
            35,
        )
        if "LowState initialized" not in out or "PASS gogo a1 policy runtime finished" not in out:
            raise RuntimeError("LowState check did not complete cleanly")

    def start_policy_process(self, params):
        env = os.environ.copy()
        env.update(self.env_from_params(params, dryrun=False))
        cmd = ["bash", self.execute_script]
        self.log("$ {}".format(shell_join(cmd)))
        proc = subprocess.Popen(
            cmd,
            cwd=self.repo_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
            preexec_fn=os.setsid,
        )
        with self.lock:
            self.policy_proc = proc
            self.last_external_check = 0.0
        thread = threading.Thread(target=self.read_policy_output, args=(proc,))
        thread.daemon = True
        self.reader_thread = thread
        thread.start()

    def read_policy_output(self, proc):
        try:
            for line in iter(proc.stdout.readline, ""):
                if not line:
                    break
                self.log(line)
                self.handle_policy_line(line.strip())
        finally:
            code = proc.wait()
            with self.lock:
                if self.policy_proc is proc:
                    self.policy_proc = None
                    self.last_external_check = 0.0
            if code == 0:
                self.set_status("runtime 正常退出")
            elif "保护" not in self.status and "FAULT" not in self.status:
                self.set_status("runtime 退出 code {}".format(code))

    def handle_policy_line(self, line):
        if "LowState initialized" in line:
            self.set_status("LowState OK，正在起立")
        if "STAND complete" in line:
            self.set_status("推理就绪，等待速度命令")
        if "POLICY started" in line:
            self.set_status("策略推理已开始")
        if "FAULT:" in line or line.startswith("FAULT"):
            self.last_fault_line = line
            self.set_status("保护退出，可重启")

    def queue_start(self, params, restart):
        with self.lock:
            if self.launch_thread is not None and self.launch_thread.is_alive():
                return {"ok": False, "message": "启动流程已经在运行"}
            if self.runtime_running_fast() and not restart:
                return {"ok": False, "message": "runtime 已在运行"}
            self.cancel_launch = False
            thread = threading.Thread(target=self.launch_sequence, args=(dict(params), restart))
            thread.daemon = True
            self.launch_thread = thread
            thread.start()
        return {"ok": True, "message": "启动流程已开始"}

    def check_cancelled(self):
        if self.cancel_launch:
            raise RuntimeError("start sequence cancelled")

    def launch_sequence(self, params, restart):
        try:
            self.set_status("命令归零")
            self.write_command(0.0, 0.0, 0.0, immediate=True)
            if restart:
                self.set_status("停止旧 runtime")
                self.stop_runtime(cancel_launch=False)
                time.sleep(0.5)
            self.check_cancelled()
            self.set_status("停止 A1_sport")
            self.stop_a1_sport()
            self.check_cancelled()
            self.set_status("执行 preflight")
            self.run_preflight()
            self.check_cancelled()
            self.set_status("检查 LowState")
            self.run_lowstate_check(params)
            self.check_cancelled()
            self.set_status("启动站立和推理 runtime")
            self.start_policy_process(params)
        except Exception as exc:
            self.write_command(0.0, 0.0, 0.0, immediate=True)
            self.set_status("启动失败")
            self.log("ERROR {}".format(exc))
        finally:
            with self.lock:
                self.launch_thread = None
                self.cancel_launch = False

    def snapshot(self):
        running = self.runtime_running_fast()
        with self.lock:
            status = self.status
            command = dict(self.command)
            target_command = dict(self.target_command)
            logs = list(self.logs)
            launching = self.launch_thread is not None and self.launch_thread.is_alive()
        file_command = self.read_command_file()
        external_command = False
        if file_command is not None and commands_differ(file_command, command):
            external_command = True
            command = file_command
            status = "外部遥控正在写命令"
        return {
            "ok": True,
            "status": status,
            "running": running,
            "launching": launching,
            "command": target_command,
            "actual_command": command,
            "file_command": file_command,
            "external_command": external_command,
            "logs": logs[-160:],
            "teleop_file": self.teleop_file,
            "repo_root": self.repo_root,
            "policy_profile": self.policy_profile,
            "runtime_name": self.runtime_name,
            "bind": self.args.bind,
            "port": self.args.port,
            "last_fault": self.last_fault_line,
        }


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "A1RLMobileWeb/1.0"

    def log_message(self, fmt, *args):
        return

    def send_bytes(self, payload, content_type, code=200):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, payload, code=200):
        data = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_bytes(data, "application/json; charset=utf-8", code)

    def read_payload(self):
        length_text = self.headers.get("Content-Length", "0")
        try:
            length = int(length_text)
        except ValueError:
            length = 0
        raw = self.rfile.read(min(length, 65536)).decode("utf-8", "replace")
        if "application/json" in self.headers.get("Content-Type", ""):
            if not raw.strip():
                return {}
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("JSON payload must be an object")
            return value
        parsed = parse_qs(raw, keep_blank_values=True)
        return dict((key, values[-1] if values else "") for key, values in parsed.items())

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            self.send_bytes(INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/status":
            self.send_json(self.server.controller.snapshot())
            return
        if parsed.path == "/favicon.ico":
            self.send_bytes(b"", "image/x-icon", 204)
            return
        self.send_json({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        try:
            parsed = urlparse(self.path)
            data = self.read_payload()
            ctl = self.server.controller
            if parsed.path == "/api/cmd":
                command = ctl.write_command(
                    parse_float(data, "vx", 0.0, -MAX_VX, MAX_VX),
                    parse_float(data, "vy", 0.0, -MAX_VY, MAX_VY),
                    parse_float(data, "wz", 0.0, -MAX_WZ, MAX_WZ),
                )
                self.send_json({"ok": True, "command": command})
                return
            if parsed.path == "/api/zero":
                command = ctl.write_command(0.0, 0.0, 0.0, immediate=True)
                self.send_json({"ok": True, "command": command})
                return
            if parsed.path == "/api/start":
                result = ctl.queue_start(data, restart=False)
                self.send_json(result, 200 if result.get("ok") else 409)
                return
            if parsed.path == "/api/restart":
                result = ctl.queue_start(data, restart=True)
                self.send_json(result, 200 if result.get("ok") else 409)
                return
            if parsed.path == "/api/stop":
                ctl.stop_runtime()
                self.send_json({"ok": True, "command": ctl.command})
                return
            self.send_json({"ok": False, "error": "not found"}, 404)
        except Exception as exc:
            self.server.controller.log("ERROR request {}: {}".format(self.path, exc))
            self.send_json({"ok": False, "error": str(exc)}, 500)


def parse_args():
    parser = argparse.ArgumentParser(description="A1 RL mobile web controller")
    parser.add_argument("--bind", default=DEFAULT_BIND)
    parser.add_argument("--port", default=int(os.environ.get("A1_RL_MOBILE_WEB_PORT", DEFAULT_PORT)), type=int)
    parser.add_argument("--repo-root", default=ROOT_DIR)
    parser.add_argument("--teleop-file", default=DEFAULT_TELEOP_FILE)
    parser.add_argument("--policy-profile", choices=("gogo", "dreamwaq"), default=os.environ.get("A1_RL_POLICY_PROFILE", "dreamwaq"))
    parser.add_argument(
        "--sudo-password",
        default=os.environ.get("A1_SUDO_PASSWORD", os.environ.get("A1_ROBOT_SSH_PASSWORD", "123")),
    )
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
    parser.add_argument(
        "--command-ramp-sec",
        default=0.0,
        type=float,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--preflight-timeout", default=180.0, type=float)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def self_test():
    assert "A1 RL 控制台" in INDEX_HTML
    assert "teleopTimeout" in INDEX_HTML
    assert "disableLowpass" in INDEX_HTML
    assert "visibilitychange" in INDEX_HTML
    assert clamp(2.0, -1.0, 1.0) == 1.0
    assert clamp(-2.0, -1.0, 1.0) == -1.0
    assert parse_bool({"disable_lowpass": True}, "disable_lowpass") is True
    assert parse_bool({"disable_lowpass": "on"}, "disable_lowpass") is True
    assert parse_bool({"disable_lowpass": "0"}, "disable_lowpass") is False
    assert parse_target_lowpass_hz({"disable_lowpass": True, "target_lowpass_hz": 12}, 12) == 0.0
    assert parse_target_lowpass_hz({"disable_lowpass": False, "target_lowpass_hz": 8}, 12) == 8.0
    assert parse_command_text("vx=0.1\nvy=0\nwz=-0.2\n") == {"vx": 0.1, "vy": 0.0, "wz": -0.2}
    assert parse_command_text("2 0 -2") == {"vx": 1.9, "vy": 0.0, "wz": -1.1}
    print("PASS a1_rl_mobile_web self-test")


def main():
    args = parse_args()
    if args.self_test:
        self_test()
        return 0
    controller = A1MobileController(args)
    server = ThreadingHTTPServer((args.bind, args.port), RequestHandler)
    server.controller = controller
    host = "192.168.123.161" if args.bind in ("", "0.0.0.0") else args.bind
    print("A1 RL mobile web controller listening on http://{}:{}/".format(host, args.port))
    print("This page can start low-level robot control. Keep physical E-stop ready.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        controller.write_command(0.0, 0.0, 0.0, immediate=True)
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
