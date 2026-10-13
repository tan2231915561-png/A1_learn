"""Windows 前台进程按键按下沿轮询。"""

from __future__ import annotations

import ctypes
import os
from typing import Any


WINDOWS_CONTROL_KEYS = (
    ("W", 0x57),
    ("S", 0x53),
    ("A", 0x41),
    ("D", 0x44),
    ("Q", 0x51),
    ("E", 0x45),
    ("SPACE", 0x20),
    ("R", 0x52),
    ("C", 0x43),
    ("ESCAPE", 0x1B),
)


class WindowsForegroundKeyPoller:
    """仅在当前 Python 进程拥有前台窗口时报告按键按下沿。"""

    def __init__(self, *, user32: Any | None = None, process_id: int | None = None) -> None:
        if user32 is None:
            if os.name != "nt":
                raise OSError("WindowsForegroundKeyPoller 仅支持 Windows")
            user32 = ctypes.windll.user32
        self._user32 = user32
        self._process_id = int(os.getpid() if process_id is None else process_id)
        self._was_down = {virtual_key: False for _, virtual_key in WINDOWS_CONTROL_KEYS}

    def _foreground_process_id(self) -> int:
        window = self._user32.GetForegroundWindow()
        process_id = ctypes.c_ulong(0)
        self._user32.GetWindowThreadProcessId(window, ctypes.byref(process_id))
        return int(process_id.value)

    def poll(self) -> tuple[str, ...]:
        if self._foreground_process_id() != self._process_id:
            for virtual_key in self._was_down:
                key_state = int(self._user32.GetAsyncKeyState(virtual_key))
                self._was_down[virtual_key] = bool(key_state & 0x8000)
            return ()

        pressed = []
        for name, virtual_key in WINDOWS_CONTROL_KEYS:
            key_state = int(self._user32.GetAsyncKeyState(virtual_key))
            is_down = bool(key_state & 0x8000)
            was_pressed = bool(key_state & 0x0001)
            if was_pressed or (is_down and not self._was_down[virtual_key]):
                pressed.append(name)
            self._was_down[virtual_key] = is_down
        return tuple(pressed)



    def held_keys(self) -> set[str]:
        """Return the set of control keys currently held down (level-triggered)."""
        if self._foreground_process_id() != self._process_id:
            return set()
        held = set()
        for name, virtual_key in WINDOWS_CONTROL_KEYS:
            key_state = int(self._user32.GetAsyncKeyState(virtual_key))
            if key_state & 0x8000:
                held.add(name)
        return held


__all__ = ["WINDOWS_CONTROL_KEYS", "WindowsForegroundKeyPoller"]
