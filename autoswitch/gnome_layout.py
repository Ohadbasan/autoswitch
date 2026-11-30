"""GNOME Wayland keyboard layout tracker (via live IBus + Gio.Settings) and switcher."""

from __future__ import annotations

import time
from typing import Callable, List, Optional, Tuple

import gi

gi.require_version("IBus", "1.0")
from gi.repository import Gio, GLib, IBus


def _normalize_xkb_code(source_type: str, source_id: str) -> Optional[str]:
    """Normalize GNOME input source tuples like ('xkb', 'us'), ('xkb', 'il+si2') -> 'us'/'il'."""
    if source_type != "xkb":
        return None
    return source_id.split("+", 1)[0].strip().lower()


def _parse_ibus_engine_name(name: str) -> Optional[str]:
    """Parse IBus engine names like 'xkb:us::eng', 'xkb:il::heb', 'xkb:il:si2:heb' -> 'us'/'il'."""
    if not name or not name.startswith("xkb:"):
        return None
    parts = name.split(":")
    if len(parts) >= 2 and parts[1]:
        return parts[1].strip().lower()
    return None


class GnomeLayoutManager:
    """Reads live GNOME/IBus active layout and switches layouts reliably on Wayland."""

    def __init__(self) -> None:
        self._input_settings = Gio.Settings.new("org.gnome.desktop.input-sources")
        self._ctx = GLib.MainContext.default()
        self._ibus: Optional[IBus.Bus] = None
        try:
            bus = IBus.Bus()
            if bus.is_connected():
                self._ibus = bus
        except Exception:
            self._ibus = None

    def _pump(self) -> None:
        while self._ctx.pending():
            self._ctx.iteration(False)

    def get_sources(self) -> List[str]:
        """Return configured XKB layout codes in GNOME order (e.g. ['us', 'il'])."""
        self._pump()
        raw: List[Tuple[str, str]] = self._input_settings.get_value("sources").unpack()
        out: List[str] = []
        for stype, sid in raw:
            code = _normalize_xkb_code(stype, sid)
            if code and code not in out:
                out.append(code)
        return out

    def get_current_layout(self) -> Optional[str]:
        """Return the live active XKB layout code via IBus (0.25ms, no dconf lag),
        falling back to GNOME mru-sources."""
        if self._ibus is not None:
            try:
                eng = self._ibus.get_global_engine()
                if eng is not None:
                    code = _parse_ibus_engine_name(eng.get_name())
                    if code:
                        return code
            except Exception:
                pass

        self._pump()
        mru: List[Tuple[str, str]] = self._input_settings.get_value("mru-sources").unpack()
        if mru:
            code = _normalize_xkb_code(mru[0][0], mru[0][1])
            if code:
                return code
        sources = self.get_sources()
        return sources[0] if sources else None

    def preferred_switch_method(self) -> str:
        """On GNOME Wayland, Super+Space is the verified Mutter shortcut."""
        return "super_space"

    def switch_to(
        self,
        target_layout: str,
        send_switch_fn: Callable[[str], None],
        pump_fn: Optional[Callable[[], None]] = None,
        timeout_ms: float = 300.0,
        settle_ms: float = 12.0,
    ) -> bool:
        """Switch GNOME active layout to `target_layout` and verify via live IBus.
        Calls `pump_fn` while waiting so grabbed physical keystrokes are buffered cleanly."""
        sources = self.get_sources()
        if target_layout not in sources:
            return False
        if self.get_current_layout() == target_layout:
            return True

        method = self.preferred_switch_method()
        # Only cycle more than once if there are 3+ layouts AND layout actually changed
        max_steps = max(1, len(sources) - 1)

        for _ in range(max_steps):
            before = self.get_current_layout()
            send_switch_fn(method)
            deadline = time.monotonic() + (timeout_ms / 1000.0)
            changed = False
            while time.monotonic() < deadline:
                if pump_fn is not None:
                    pump_fn()
                time.sleep(0.004)
                cur = self.get_current_layout()
                if cur == target_layout:
                    if settle_ms > 0:
                        settle_end = time.monotonic() + (settle_ms / 1000.0)
                        while time.monotonic() < settle_end:
                            if pump_fn is not None:
                                pump_fn()
                            time.sleep(0.003)
                    return True
                if cur != before and cur is not None:
                    changed = True
                    break
            if not changed:
                # Don't spam additional Super+Space presses if the first one didn't take effect
                break

        return self.get_current_layout() == target_layout
