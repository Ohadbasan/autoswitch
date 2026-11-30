"""Platform backend factory: selects Linux (GNOME/evdev/uinput), macOS (CGEventTap/Carbon),
or Windows (Win32 Hook/SendInput/HKL) automatically."""

from __future__ import annotations

import sys
from typing import Any, Tuple

from .config import Config


def create_platform_backends(config: Config) -> Tuple[Any, Any, Any]:
    """Return (layout_mgr, monitor, vkbd) for the current OS."""
    if sys.platform.startswith("linux"):
        from .gnome_layout import GnomeLayoutManager
        from .input_io import EvdevMonitor, VirtualKeyboard

        return (
            GnomeLayoutManager(),
            EvdevMonitor(),
            VirtualKeyboard(key_delay_ms=config.key_delay_ms),
        )

    if sys.platform == "darwin":
        from .platform_mac import MacInputMonitor, MacLayoutManager, MacVirtualKeyboard

        return (
            MacLayoutManager(),
            MacInputMonitor(),
            MacVirtualKeyboard(key_delay_ms=config.key_delay_ms),
        )

    if sys.platform == "win32":
        from .platform_win import (
            WindowsInputMonitor,
            WindowsLayoutManager,
            WindowsVirtualKeyboard,
        )

        return (
            WindowsLayoutManager(),
            WindowsInputMonitor(),
            WindowsVirtualKeyboard(key_delay_ms=config.key_delay_ms),
        )

    raise RuntimeError(f"Unsupported platform: {sys.platform}")
