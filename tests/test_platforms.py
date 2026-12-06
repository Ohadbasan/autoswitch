"""Cross-platform keycode mapping and layout ID parsing tests (macOS & Windows)."""

import unittest

from autoswitch.keycodes import (
    KEY_BACKSPACE,
    KEY_CAPSLOCK,
    KEY_ENTER,
    KEY_LEFTALT,
    KEY_LEFTCTRL,
    KEY_LEFTMETA,
    KEY_LEFTSHIFT,
    KEY_RIGHTALT,
    KEY_RIGHTCTRL,
    KEY_RIGHTMETA,
    KEY_RIGHTSHIFT,
    KEY_SPACE,
    LAYOUT_IL,
    LAYOUT_US,
)
from autoswitch.platform_mac import EVDEV_TO_MAC, MAC_TO_EVDEV, parse_mac_input_source_id
from autoswitch.platform_win import EVDEV_TO_VK, VK_TO_EVDEV, WIN_PRIMARY_LANG_TO_LAYOUT

REQUIRED_KEYS = (
    set(LAYOUT_US.keys())
    | set(LAYOUT_IL.keys())
    | {
        KEY_BACKSPACE,
        KEY_SPACE,
        KEY_ENTER,
        KEY_LEFTSHIFT,
        KEY_RIGHTSHIFT,
        KEY_LEFTCTRL,
        KEY_RIGHTCTRL,
        KEY_LEFTALT,
        KEY_RIGHTALT,
        KEY_LEFTMETA,
        KEY_RIGHTMETA,
        KEY_CAPSLOCK,
    }
)


class TestCrossPlatformMappings(unittest.TestCase):
    def test_windows_vk_mapping_complete_and_bijective(self) -> None:
        for code in REQUIRED_KEYS:
            self.assertIn(code, EVDEV_TO_VK, f"Missing Windows VK for evdev {code}")
            vk = EVDEV_TO_VK[code]
            self.assertEqual(VK_TO_EVDEV[vk], code, f"Non-bijective VK {hex(vk)} for evdev {code}")
        self.assertEqual(WIN_PRIMARY_LANG_TO_LAYOUT[0x09], "us")
        self.assertEqual(WIN_PRIMARY_LANG_TO_LAYOUT[0x0D], "il")

    def test_macos_cgkeycode_mapping_complete_and_bijective(self) -> None:
        for code in REQUIRED_KEYS:
            self.assertIn(code, EVDEV_TO_MAC, f"Missing macOS CGKeyCode for evdev {code}")
            mac = EVDEV_TO_MAC[code]
            self.assertEqual(MAC_TO_EVDEV[mac], code, f"Non-bijective macOS key {hex(mac)} for evdev {code}")

    def test_macos_input_source_id_parsing(self) -> None:
        self.assertEqual(parse_mac_input_source_id("com.apple.keylayout.US"), "us")
        self.assertEqual(parse_mac_input_source_id("com.apple.keylayout.ABC"), "us")
        self.assertIsNone(parse_mac_input_source_id("com.apple.keylayout.ABC-AZERTY"))
        self.assertIsNone(parse_mac_input_source_id("com.apple.keylayout.ABC-QWERTZ"))
        self.assertEqual(parse_mac_input_source_id("com.apple.keylayout.Hebrew"), "il")
        self.assertEqual(parse_mac_input_source_id("com.apple.keylayout.Hebrew-PC"), "il")
        self.assertIsNone(parse_mac_input_source_id("com.apple.keylayout.Hebrew-QWERTY"))
        self.assertIsNone(parse_mac_input_source_id("com.apple.keylayout.Russian"))

    def test_tray_icon_pixmap_rendering(self) -> None:
        from autoswitch.tray import _LINUX_ICON_SIZES, _render_icon_rgba, _rgba_to_argb_network

        for size in _LINUX_ICON_SIZES:
            active = _render_icon_rgba(True, size)
            paused = _render_icon_rgba(False, size)
            self.assertEqual(len(active), size * size * 4)
            self.assertEqual(len(paused), size * size * 4)
            self.assertNotEqual(active, paused)
            # Strictly white/black monochrome (R == G == B for every pixel) with visible foreground
            for buf in (active, paused):
                has_visible = False
                for i in range(0, len(buf), 4):
                    r, g, b, a = buf[i], buf[i + 1], buf[i + 2], buf[i + 3]
                    self.assertEqual(r, g)
                    self.assertEqual(g, b)
                    if a > 200:
                        has_visible = True
                self.assertTrue(has_visible)
            argb = _rgba_to_argb_network(active)
            self.assertEqual(len(argb), size * size * 4)

    def test_evdev_atomic_grab_never_sticks_held_keys(self) -> None:
        """_try_grab_device_atomically must refuse to grab while keys are held AND
        immediately ungrab if a key goes down in the TOCTOU window during EVIOCGRAB."""
        import sys
        from unittest import mock

        if sys.platform != "linux":
            return

        from autoswitch import input_io

        mon = input_io.EvdevMonitor(passthrough=True)
        dev = input_io.InputDevice(path="/dev/input/fake", fd=99, name="Fake Kbd", is_keyboard=True, is_pointer=False)

        # Case 1: key already held before grab -> must not call EVIOCGRAB at all
        with mock.patch.object(input_io, "_any_key_held", return_value=True), \
             mock.patch.object(input_io.fcntl, "ioctl") as m_ioctl:
            self.assertFalse(mon._try_grab_device_atomically(dev))
            self.assertFalse(dev.grabbed)
            m_ioctl.assert_not_called()

        # Case 2: TOCTOU race — clear before EVIOCGRAB, key pressed right as EVIOCGRAB runs -> must IMMEDIATELY ungrab!
        with mock.patch.object(input_io, "_any_key_held", side_effect=[False, True]), \
             mock.patch.object(input_io.fcntl, "ioctl") as m_ioctl:
            self.assertFalse(mon._try_grab_device_atomically(dev))
            self.assertFalse(dev.grabbed)
            self.assertEqual(
                m_ioctl.call_args_list,
                [mock.call(99, input_io.EVIOCGRAB, 1), mock.call(99, input_io.EVIOCGRAB, 0)],
            )

        # Case 3: clear both before and after EVIOCGRAB -> succeeds and drains stale bytes
        with mock.patch.object(input_io, "_any_key_held", side_effect=[False, False]), \
             mock.patch.object(input_io.fcntl, "ioctl") as m_ioctl, \
             mock.patch.object(input_io.EvdevMonitor, "_drain_fd") as m_drain:
            self.assertTrue(mon._try_grab_device_atomically(dev))
            self.assertTrue(dev.grabbed)
            m_ioctl.assert_called_once_with(99, input_io.EVIOCGRAB, 1)
            m_drain.assert_called_once_with(99)

    def test_evdev_keyd_coexistence_vendor_ebusy_backoff_and_deadlock_guard(self) -> None:
        """1) VirtualKeyboard uses keyd's virtual vendor (0x0FAC) with a distinct product ID
        so keyd ignores it under `[ids] *`.
        2) Keyboards already grabbed by another remapper (EBUSY) back off cleanly instead
        of spinning at 15ms intervals or stalling startup.
        3) If another remapper still grabs autoswitch-virtual-keyboard, daemon refuses to
        grab keyboards and cleans up instead of deadlocking user input."""
        import errno
        import sys
        from unittest import mock

        if sys.platform != "linux":
            return

        from autoswitch import input_io
        from autoswitch.config import Config
        from autoswitch.daemon import AutoSwitchDaemon

        # 1) Vendor ID avoids keyd grabbing autoswitch-virtual-keyboard; product ID distinct from keyd
        self.assertEqual(input_io.VIRTUAL_KBD_VENDOR, 0x0FAC)
        self.assertNotIn(input_io.VIRTUAL_KBD_PRODUCT, (0x0ADE, 0x1ADE))

        # 2) EBUSY backoff in _grab_device_cleanly and poll()
        mon = input_io.EvdevMonitor(rescan_interval=2.5, passthrough=True)
        busy_dev = input_io.InputDevice(
            path="/dev/input/event2",
            fd=101,
            name="AT Translated Set 2 keyboard",
            is_keyboard=True,
            is_pointer=False,
        )
        grabbed_dev = input_io.InputDevice(
            path="/dev/input/event10",
            fd=102,
            name="keyd virtual keyboard",
            is_keyboard=True,
            is_pointer=False,
            grabbed=True,
        )
        mon._devices = {busy_dev.path: busy_dev, grabbed_dev.path: grabbed_dev}

        ebusy_err = OSError(errno.EBUSY, "Device or resource busy")
        with mock.patch.object(input_io, "_any_key_held", return_value=False), \
             mock.patch.object(input_io.fcntl, "ioctl", side_effect=ebusy_err) as m_ioctl, \
             mock.patch.object(input_io.time, "sleep") as m_sleep:
            mon._grab_device_cleanly(busy_dev)
            self.assertFalse(busy_dev.grabbed)
            self.assertGreater(busy_dev.grab_busy_until, 0.0)
            # Must abort immediately on EBUSY instead of sleeping/spinning for 250ms
            m_ioctl.assert_called_once_with(101, input_io.EVIOCGRAB, 1)
            m_sleep.assert_not_called()

        # poll() skips EBUSY device during backoff and keeps full timeout (not 15ms busy-poll)
        with mock.patch.object(mon, "scan"), \
             mock.patch.object(input_io.fcntl, "ioctl") as m_ioctl, \
             mock.patch.object(input_io.select, "select", return_value=([], [], [])) as m_select:
            mon.poll(timeout=0.25)
            m_ioctl.assert_not_called()
            m_select.assert_called_once_with([102], [], [], 0.25)

        # Once backoff expires (e.g. keyd stops), poll() retries and grabs cleanly
        busy_dev.grab_busy_until = 0.0
        with mock.patch.object(mon, "scan"), \
             mock.patch.object(input_io, "_any_key_held", side_effect=[False, False]), \
             mock.patch.object(input_io.fcntl, "ioctl") as m_ioctl, \
             mock.patch.object(input_io.EvdevMonitor, "_drain_fd"), \
             mock.patch.object(input_io.select, "select", return_value=([], [], [])):
            mon.poll(timeout=0.25)
            self.assertTrue(busy_dev.grabbed)
            self.assertEqual(busy_dev.grab_busy_until, 0.0)
            m_ioctl.assert_called_once_with(101, input_io.EVIOCGRAB, 1)

        # 3) _is_device_grabbed_by_other detects EBUSY and immediately releases free devices
        with mock.patch.object(input_io, "_any_key_held", return_value=False), \
             mock.patch.object(input_io.fcntl, "ioctl", side_effect=ebusy_err):
            self.assertTrue(input_io._is_device_grabbed_by_other(103))
        with mock.patch.object(input_io, "_any_key_held", return_value=False), \
             mock.patch.object(input_io.fcntl, "ioctl") as m_ioctl:
            self.assertFalse(input_io._is_device_grabbed_by_other(103))
            self.assertEqual(
                m_ioctl.call_args_list,
                [mock.call(103, input_io.EVIOCGRAB, 1), mock.call(103, input_io.EVIOCGRAB, 0)],
            )

        # 4) Daemon startup guard aborts & cleans up without grabbing keyboards if vkbd is grabbed
        fake_mon = mock.MagicMock()
        fake_mon.is_passthrough = True
        fake_mon.is_virtual_keyboard_grabbed.return_value = True
        fake_vkbd = mock.MagicMock()
        fake_layout = mock.MagicMock()
        daemon = AutoSwitchDaemon(
            Config(),
            layout_mgr=fake_layout,
            detector=mock.MagicMock(),
            monitor=fake_mon,
            vkbd=fake_vkbd,
        )
        daemon._owns_vkbd = True
        with self.assertRaises(RuntimeError):
            daemon.run()
        fake_mon.scan.assert_not_called()
        fake_vkbd.close.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
