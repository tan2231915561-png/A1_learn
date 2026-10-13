from __future__ import annotations

import ctypes
import unittest

from gogo_learn.dreamwaq.windows_keyboard import WindowsForegroundKeyPoller


class FakeUser32:
    def __init__(self, foreground_pid: int) -> None:
        self.foreground_pid = foreground_pid
        self.foreground_hwnd = 100
        self.down_keys: set[int] = set()
        self.pressed_since_poll: set[int] = set()

    def GetForegroundWindow(self) -> int:
        return self.foreground_hwnd

    def GetWindowThreadProcessId(self, _hwnd: int, pid_pointer) -> int:
        ctypes.cast(pid_pointer, ctypes.POINTER(ctypes.c_ulong)).contents.value = self.foreground_pid
        return 1

    def GetAsyncKeyState(self, virtual_key: int) -> int:
        state = 0x8000 if virtual_key in self.down_keys else 0
        if virtual_key in self.pressed_since_poll:
            state |= 0x0001
            self.pressed_since_poll.remove(virtual_key)
        return state


class WindowsForegroundKeyPollerTest(unittest.TestCase):
    def test_reports_only_key_down_edges_for_target_foreground_process(self) -> None:
        user32 = FakeUser32(foreground_pid=42)
        poller = WindowsForegroundKeyPoller(user32=user32, process_id=42)
        user32.down_keys.add(0x57)

        self.assertEqual(poller.poll(), ("W",))
        self.assertEqual(poller.poll(), ())

        user32.down_keys.clear()
        self.assertEqual(poller.poll(), ())
        user32.down_keys.add(0x57)
        self.assertEqual(poller.poll(), ("W",))

    def test_ignores_keys_when_another_process_has_focus(self) -> None:
        user32 = FakeUser32(foreground_pid=7)
        user32.down_keys.update((0x57, 0x20))
        poller = WindowsForegroundKeyPoller(user32=user32, process_id=42)

        self.assertEqual(poller.poll(), ())

    def test_reports_quick_tap_released_before_poll(self) -> None:
        user32 = FakeUser32(foreground_pid=42)
        poller = WindowsForegroundKeyPoller(user32=user32, process_id=42)
        user32.pressed_since_poll.add(0x57)

        self.assertEqual(poller.poll(), ("W",))
        self.assertEqual(poller.poll(), ())

    def test_background_key_does_not_fire_after_refocusing_target(self) -> None:
        user32 = FakeUser32(foreground_pid=7)
        poller = WindowsForegroundKeyPoller(user32=user32, process_id=42)
        user32.pressed_since_poll.add(0x57)

        self.assertEqual(poller.poll(), ())
        user32.foreground_pid = 42
        self.assertEqual(poller.poll(), ())

    def test_maps_all_supported_control_keys(self) -> None:
        user32 = FakeUser32(foreground_pid=42)
        poller = WindowsForegroundKeyPoller(user32=user32, process_id=42)
        user32.down_keys.update((0x57, 0x53, 0x41, 0x44, 0x51, 0x45, 0x20, 0x52, 0x43, 0x1B))

        self.assertEqual(
            poller.poll(),
            ("W", "S", "A", "D", "Q", "E", "SPACE", "R", "C", "ESCAPE"),
        )


if __name__ == "__main__":
    unittest.main()
