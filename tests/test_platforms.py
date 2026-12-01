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


if __name__ == "__main__":
    unittest.main(verbosity=2)
