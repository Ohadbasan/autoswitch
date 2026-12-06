"""macOS backend for autoswitch using native CoreGraphics + Carbon TIS via ctypes
(zero extra Python dependencies; requires macOS Accessibility permission).

- Permission check: ApplicationServices AXIsProcessTrusted() / AXIsProcessTrustedWithOptions().
- Global input monitor: CGEventTapCreate (kCGSessionEventTap, kCGEventTapOptionDefault)
  so Accessibility alone covers both reading and posting keys (no separate Input Monitoring
  toggle required), skipping our own synthetic events tagged with AUTOSWITCH_MAGIC.
- Active layout & switching: Carbon TISCopyCurrentKeyboardInputSource / TISSelectInputSource
  (switches directly to the exact target layout, zero hotkey conflicts).
- Key injection: CGEventCreateKeyboardEvent (private event source) + CGEventPost.
"""

from __future__ import annotations

import ctypes
import os
import queue
import select
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

from .input_io import InputDevice, RawKeyEvent
from .keycodes import (
    BTN_LEFT,
    BTN_MIDDLE,
    BTN_RIGHT,
    KEY_0,
    KEY_1,
    KEY_2,
    KEY_3,
    KEY_4,
    KEY_5,
    KEY_6,
    KEY_7,
    KEY_8,
    KEY_9,
    KEY_A,
    KEY_APOSTROPHE,
    KEY_B,
    KEY_BACKSLASH,
    KEY_BACKSPACE,
    KEY_C,
    KEY_CAPSLOCK,
    KEY_COMMA,
    KEY_D,
    KEY_DELETE,
    KEY_DOT,
    KEY_DOWN,
    KEY_E,
    KEY_END,
    KEY_ENTER,
    KEY_EQUAL,
    KEY_ESC,
    KEY_F,
    KEY_G,
    KEY_GRAVE,
    KEY_H,
    KEY_HOME,
    KEY_I,
    KEY_J,
    KEY_K,
    KEY_L,
    KEY_LEFT,
    KEY_LEFTALT,
    KEY_LEFTBRACE,
    KEY_LEFTCTRL,
    KEY_LEFTMETA,
    KEY_LEFTSHIFT,
    KEY_M,
    KEY_MINUS,
    KEY_N,
    KEY_O,
    KEY_P,
    KEY_PAGEDOWN,
    KEY_PAGEUP,
    KEY_PAUSE,
    KEY_Q,
    KEY_R,
    KEY_RIGHT,
    KEY_RIGHTALT,
    KEY_RIGHTBRACE,
    KEY_RIGHTCTRL,
    KEY_RIGHTMETA,
    KEY_RIGHTSHIFT,
    KEY_S,
    KEY_SCROLLLOCK,
    KEY_SEMICOLON,
    KEY_SLASH,
    KEY_SPACE,
    KEY_T,
    KEY_TAB,
    KEY_U,
    KEY_UP,
    KEY_V,
    KEY_W,
    KEY_X,
    KEY_Y,
    KEY_Z,
    KeyStroke,
)

# Mapping between Linux evdev keycodes and macOS Carbon/CoreGraphics virtual keycodes (Events.h)
EVDEV_TO_MAC: Dict[int, int] = {
    KEY_A: 0x00, KEY_S: 0x01, KEY_D: 0x02, KEY_F: 0x03, KEY_H: 0x04,
    KEY_G: 0x05, KEY_Z: 0x06, KEY_X: 0x07, KEY_C: 0x08, KEY_V: 0x09,
    KEY_B: 0x0B, KEY_Q: 0x0C, KEY_W: 0x0D, KEY_E: 0x0E, KEY_R: 0x0F,
    KEY_Y: 0x10, KEY_T: 0x11,
    KEY_1: 0x12, KEY_2: 0x13, KEY_3: 0x14, KEY_4: 0x15, KEY_6: 0x16,
    KEY_5: 0x17, KEY_EQUAL: 0x18, KEY_9: 0x19, KEY_7: 0x1A, KEY_MINUS: 0x1B,
    KEY_8: 0x1C, KEY_0: 0x1D, KEY_RIGHTBRACE: 0x1E, KEY_O: 0x1F,
    KEY_U: 0x20, KEY_LEFTBRACE: 0x21, KEY_I: 0x22, KEY_P: 0x23,
    KEY_ENTER: 0x24, KEY_L: 0x25, KEY_J: 0x26, KEY_APOSTROPHE: 0x27,
    KEY_K: 0x28, KEY_SEMICOLON: 0x29, KEY_BACKSLASH: 0x2A, KEY_COMMA: 0x2B,
    KEY_SLASH: 0x2C, KEY_N: 0x2D, KEY_M: 0x2E, KEY_DOT: 0x2F,
    KEY_TAB: 0x30, KEY_SPACE: 0x31, KEY_GRAVE: 0x32, KEY_BACKSPACE: 0x33,
    KEY_ESC: 0x35,
    KEY_RIGHTMETA: 0x36, KEY_LEFTMETA: 0x37,
    KEY_LEFTSHIFT: 0x38, KEY_CAPSLOCK: 0x39,
    KEY_LEFTALT: 0x3A, KEY_LEFTCTRL: 0x3B,
    KEY_RIGHTSHIFT: 0x3C, KEY_RIGHTALT: 0x3D, KEY_RIGHTCTRL: 0x3E,
    KEY_HOME: 0x73, KEY_PAGEUP: 0x74, KEY_DELETE: 0x75,
    KEY_END: 0x77, KEY_PAGEDOWN: 0x79,
    KEY_LEFT: 0x7B, KEY_RIGHT: 0x7C, KEY_DOWN: 0x7D, KEY_UP: 0x7E,
    KEY_SCROLLLOCK: 0x6B, KEY_PAUSE: 0x71,  # macOS F14 / F15 (standard PC ScrollLock / Pause)
}

MAC_TO_EVDEV: Dict[int, int] = {mac: ev for ev, mac in EVDEV_TO_MAC.items()}

AUTOSWITCH_MAGIC = 0x41535731  # 'ASW1' tag for our own synthetic CGEvents
GRAB_MAX_S = 1.0


def parse_mac_input_source_id(source_id: str) -> Optional[str]:
    """Map macOS Carbon TIS input source IDs to XKB layout codes."""
    low = source_id.lower()
    if "hebrew" in low:
        # Phonetic Hebrew-QWERTY uses a different keymap than standard Israeli layout
        if "qwerty" in low:
            return None
        return "il"
    if any(k in low for k in (".us", ".abc", "british", "australian", "canadian", "english")):
        if "azerty" in low or "qwertz" in low:
            return None
        return "us"
    return None


if sys.platform == "darwin":
    _cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    _cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    _carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
    _appserv = ctypes.CDLL(
        "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
    )

    kCGHIDEventTap = 0
    kCGSessionEventTap = 1
    kCGHeadInsertEventTap = 0
    kCGEventTapOptionDefault = 0
    kCGEventSourceStatePrivate = -1
    kCGEventKeyDown = 10
    kCGEventKeyUp = 11
    kCGEventFlagsChanged = 12
    kCGEventLeftMouseDown = 1
    kCGEventRightMouseDown = 3
    kCGEventOtherMouseDown = 25
    kCGEventTapDisabledByTimeout = 0xFFFFFFFE
    kCGEventTapDisabledByUserInput = 0xFFFFFFFF
    kCGKeyboardEventKeycode = 9
    kCGEventSourceUserData = 42
    kCGEventFlagMaskAlphaShift = 1 << 16
    kCGEventFlagMaskShift = 1 << 17
    kCGEventFlagMaskControl = 1 << 18
    kCGEventFlagMaskAlternate = 1 << 19
    kCGEventFlagMaskCommand = 1 << 20
    SHORTCUT_FLAGS = kCGEventFlagMaskControl | kCGEventFlagMaskAlternate | kCGEventFlagMaskCommand
    kCFStringEncodingUTF8 = 0x08000100

    # CoreFoundation helpers
    _cf.CFRelease.argtypes = [ctypes.c_void_p]
    _cf.CFEqual.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _cf.CFEqual.restype = ctypes.c_bool
    _cf.CFBooleanGetValue.argtypes = [ctypes.c_void_p]
    _cf.CFBooleanGetValue.restype = ctypes.c_bool
    _cf.CFDictionaryCreate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_long,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    _cf.CFDictionaryCreate.restype = ctypes.c_void_p
    _cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
    _cf.CFArrayGetCount.restype = ctypes.c_long
    _cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
    _cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
    _cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
    _cf.CFStringGetCString.restype = ctypes.c_bool
    _cf.CFRunLoopGetCurrent.restype = ctypes.c_void_p
    _cf.CFRunLoopRun.restype = None
    _cf.CFRunLoopRunInMode.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_bool]
    _cf.CFRunLoopRunInMode.restype = ctypes.c_int32
    _cf.CFRunLoopStop.argtypes = [ctypes.c_void_p]
    _cf.CFRunLoopAddSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    _cf.CFMachPortCreateRunLoopSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
    _cf.CFMachPortCreateRunLoopSource.restype = ctypes.c_void_p
    kCFRunLoopCommonModes = ctypes.c_void_p.in_dll(_cf, "kCFRunLoopCommonModes")
    kCFRunLoopDefaultMode = ctypes.c_void_p.in_dll(_cf, "kCFRunLoopDefaultMode")
    kCFBooleanTrue = ctypes.c_void_p.in_dll(_cf, "kCFBooleanTrue")

    # ApplicationServices Accessibility permission helpers
    _appserv.AXIsProcessTrusted.argtypes = []
    _appserv.AXIsProcessTrusted.restype = ctypes.c_bool
    _appserv.AXIsProcessTrustedWithOptions.argtypes = [ctypes.c_void_p]
    _appserv.AXIsProcessTrustedWithOptions.restype = ctypes.c_bool
    kAXTrustedCheckOptionPrompt = ctypes.c_void_p.in_dll(
        _appserv, "kAXTrustedCheckOptionPrompt"
    )

    # Carbon TIS helpers
    _carbon.TISCopyCurrentKeyboardInputSource.restype = ctypes.c_void_p
    _carbon.TISCreateInputSourceList.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    _carbon.TISCreateInputSourceList.restype = ctypes.c_void_p
    _carbon.TISGetInputSourceProperty.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _carbon.TISGetInputSourceProperty.restype = ctypes.c_void_p
    _carbon.TISSelectInputSource.argtypes = [ctypes.c_void_p]
    _carbon.TISSelectInputSource.restype = ctypes.c_int32
    kTISPropertyInputSourceID = ctypes.c_void_p.in_dll(_carbon, "kTISPropertyInputSourceID")
    kTISPropertyInputSourceCategory = ctypes.c_void_p.in_dll(_carbon, "kTISPropertyInputSourceCategory")
    kTISCategoryKeyboardInputSource = ctypes.c_void_p.in_dll(_carbon, "kTISCategoryKeyboardInputSource")
    kTISPropertyInputSourceIsSelectCapable = ctypes.c_void_p.in_dll(
        _carbon, "kTISPropertyInputSourceIsSelectCapable"
    )

    # CoreGraphics helpers
    CGEventTapCallBack = ctypes.CFUNCTYPE(
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p
    )
    _cg.CGEventTapCreate.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, CGEventTapCallBack, ctypes.c_void_p
    ]
    _cg.CGEventTapCreate.restype = ctypes.c_void_p
    _cg.CGEventTapEnable.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    _cg.CGEventGetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _cg.CGEventGetIntegerValueField.restype = ctypes.c_int64
    _cg.CGEventSetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64]
    _cg.CGEventGetFlags.argtypes = [ctypes.c_void_p]
    _cg.CGEventGetFlags.restype = ctypes.c_uint64
    _cg.CGEventSetFlags.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    _cg.CGEventSourceCreate.argtypes = [ctypes.c_int32]
    _cg.CGEventSourceCreate.restype = ctypes.c_void_p
    _cg.CGEventCreateKeyboardEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool]
    _cg.CGEventCreateKeyboardEvent.restype = ctypes.c_void_p
    _cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    _cg.CGEventSourceFlagsState.argtypes = [ctypes.c_int32]
    _cg.CGEventSourceFlagsState.restype = ctypes.c_uint64

    def is_accessibility_trusted(prompt: bool = False) -> bool:
        """Check macOS Accessibility permission (optionally opening the system prompt)."""
        if not prompt:
            return bool(_appserv.AXIsProcessTrusted())
        key = ctypes.c_void_p(kAXTrustedCheckOptionPrompt.value)
        val = ctypes.c_void_p(kCFBooleanTrue.value)
        opts = _cf.CFDictionaryCreate(None, ctypes.byref(key), ctypes.byref(val), 1, None, None)
        if not opts:
            return bool(_appserv.AXIsProcessTrusted())
        try:
            return bool(_appserv.AXIsProcessTrustedWithOptions(opts))
        finally:
            _cf.CFRelease(opts)

    def _cfstring_to_py(cf_str: int) -> str:
        if not cf_str:
            return ""
        buf = ctypes.create_string_buffer(256)
        if _cf.CFStringGetCString(cf_str, buf, len(buf), kCFStringEncodingUTF8):
            return buf.value.decode("utf-8", errors="replace")
        return ""

    def _pump_main_runloop() -> None:
        # Process any pending distributed notifications so Carbon TIS reflects live layout changes
        _cf.CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.0, True)

    def _is_selectable_keyboard_source(src: int) -> bool:
        cat = _carbon.TISGetInputSourceProperty(src, kTISPropertyInputSourceCategory)
        if not cat or not _cf.CFEqual(cat, kTISCategoryKeyboardInputSource):
            return False
        sel = _carbon.TISGetInputSourceProperty(src, kTISPropertyInputSourceIsSelectCapable)
        if not sel or not _cf.CFBooleanGetValue(sel):
            return False
        return True

    class MacLayoutManager:
        """Tracks and switches macOS keyboard input sources via Carbon TIS."""

        def get_current_layout(self) -> Optional[str]:
            _pump_main_runloop()
            src = _carbon.TISCopyCurrentKeyboardInputSource()
            if not src:
                return None
            try:
                prop = _carbon.TISGetInputSourceProperty(src, kTISPropertyInputSourceID)
                return parse_mac_input_source_id(_cfstring_to_py(prop))
            finally:
                _cf.CFRelease(src)

        def get_sources(self) -> List[str]:
            _pump_main_runloop()
            arr = _carbon.TISCreateInputSourceList(None, False)
            if not arr:
                return []
            out: List[str] = []
            try:
                n = _cf.CFArrayGetCount(arr)
                for i in range(n):
                    src = _cf.CFArrayGetValueAtIndex(arr, i)
                    if not _is_selectable_keyboard_source(src):
                        continue
                    prop = _carbon.TISGetInputSourceProperty(src, kTISPropertyInputSourceID)
                    code = parse_mac_input_source_id(_cfstring_to_py(prop))
                    if code and code not in out:
                        out.append(code)
            finally:
                _cf.CFRelease(arr)
            return out

        def preferred_switch_method(self) -> str:
            return "carbon_tis"

        def switch_to(
            self,
            target_layout: str,
            send_switch_fn: Callable[[str], None],
            pump_fn: Optional[Callable[[], None]] = None,
            timeout_ms: float = 300.0,
            settle_ms: float = 40.0,
        ) -> bool:
            if self.get_current_layout() == target_layout:
                return True
            arr = _carbon.TISCreateInputSourceList(None, False)
            if not arr:
                return False
            selected = False
            try:
                n = _cf.CFArrayGetCount(arr)
                for i in range(n):
                    src = _cf.CFArrayGetValueAtIndex(arr, i)
                    if not _is_selectable_keyboard_source(src):
                        continue
                    prop = _carbon.TISGetInputSourceProperty(src, kTISPropertyInputSourceID)
                    if parse_mac_input_source_id(_cfstring_to_py(prop)) == target_layout:
                        if _carbon.TISSelectInputSource(src) == 0:
                            selected = True
                            break
            finally:
                _cf.CFRelease(arr)
            if not selected:
                return False
            # Give macOS foreground apps a little extra settle time after TISSelectInputSource
            effective_settle_ms = max(settle_ms, 40.0)
            deadline = time.monotonic() + (timeout_ms / 1000.0)
            while time.monotonic() < deadline:
                if pump_fn:
                    pump_fn()
                time.sleep(0.005)
                if self.get_current_layout() == target_layout:
                    if effective_settle_ms > 0:
                        time.sleep(effective_settle_ms / 1000.0)
                    return True
            return self.get_current_layout() == target_layout

    class MacInputMonitor:
        """macOS CGEventTap global keyboard & mouse listener (Accessibility only)."""

        def __init__(self) -> None:
            self._queue: "queue.Queue[RawKeyEvent]" = queue.Queue()
            self._wake_r, self._wake_w = os.pipe()
            os.set_blocking(self._wake_r, False)
            os.set_blocking(self._wake_w, False)
            self._runloop: Optional[int] = None
            self._tap_failed = False
            self.permission_errors: List[str] = []
            self._ready = threading.Event()
            self._grab_started: Optional[float] = None
            self._grab_lock = threading.Lock()
            self._swallowed_down: Set[int] = set()

            # Check Accessibility upfront so we never silently run with dropped events
            should_prompt = not bool(os.environ.get("CI"))
            if not is_accessibility_trusted(prompt=should_prompt):
                self._tap_failed = True
                self.permission_errors = [
                    "macOS Accessibility permission is required.\n"
                    "  1. Open System Settings -> Privacy & Security -> Accessibility\n"
                    "  2. Enable your terminal app (Terminal / iTerm / etc.)\n"
                    "  3. If macOS asks to 'Quit & Reopen', click it, then run 'autoswitch run' again."
                ]
                self._ready.set()
                return

            self._thread = threading.Thread(target=self._run_tap, daemon=True)
            self._thread.start()
            self._ready.wait(timeout=2.0)

        def _enqueue(self, ev: RawKeyEvent) -> None:
            self._queue.put(ev)
            try:
                os.write(self._wake_w, b"\x01")
            except OSError:
                pass

        def _drain_wake_pipe(self) -> None:
            try:
                while os.read(self._wake_r, 4096):
                    pass
            except OSError:
                pass

        def _run_tap(self) -> None:
            mask = (
                (1 << kCGEventKeyDown)
                | (1 << kCGEventKeyUp)
                | (1 << kCGEventFlagsChanged)
                | (1 << kCGEventLeftMouseDown)
                | (1 << kCGEventRightMouseDown)
                | (1 << kCGEventOtherMouseDown)
            )
            mod_mask_by_key = {
                KEY_LEFTSHIFT: kCGEventFlagMaskShift,
                KEY_RIGHTSHIFT: kCGEventFlagMaskShift,
                KEY_LEFTCTRL: kCGEventFlagMaskControl,
                KEY_RIGHTCTRL: kCGEventFlagMaskControl,
                KEY_LEFTALT: kCGEventFlagMaskAlternate,
                KEY_RIGHTALT: kCGEventFlagMaskAlternate,
                KEY_LEFTMETA: kCGEventFlagMaskCommand,
                KEY_RIGHTMETA: kCGEventFlagMaskCommand,
            }
            tap_ref: List[Optional[int]] = [None]

            def _cb(_proxy, etype, event, _refcon):
                if etype in (kCGEventTapDisabledByTimeout, kCGEventTapDisabledByUserInput):
                    if tap_ref[0]:
                        _cg.CGEventTapEnable(tap_ref[0], True)
                    return event
                if _cg.CGEventGetIntegerValueField(event, kCGEventSourceUserData) == AUTOSWITCH_MAGIC:
                    return event
                now = time.monotonic()
                if etype in (kCGEventLeftMouseDown, kCGEventRightMouseDown, kCGEventOtherMouseDown):
                    btn = {
                        kCGEventLeftMouseDown: BTN_LEFT,
                        kCGEventRightMouseDown: BTN_RIGHT,
                        kCGEventOtherMouseDown: BTN_MIDDLE,
                    }[etype]
                    self._enqueue(RawKeyEvent(btn, 1, True, "MacMouse", now))
                    return event

                mac_code = int(_cg.CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode))
                ev_code = MAC_TO_EVDEV.get(mac_code)
                if ev_code is None:
                    return event
                if etype == kCGEventKeyDown:
                    # While a correction is being typed, swallow real keys so they can't land
                    # between our synthetic backspaces/replay; the daemon re-types them after.
                    # Shortcuts (Cmd/Ctrl/Opt held) pass through: the daemon never re-types them.
                    # Under the lock so ungrab_keyboards() knows every event it can still find
                    # queued afterwards was swallowed.
                    with self._grab_lock:
                        self._enqueue(RawKeyEvent(ev_code, 1, False, "MacKeyboard", now))
                        shortcut = int(_cg.CGEventGetFlags(event)) & SHORTCUT_FLAGS
                        if not shortcut and self._grab_active(now):
                            self._swallowed_down.add(mac_code)
                            return None
                elif etype == kCGEventKeyUp:
                    self._enqueue(RawKeyEvent(ev_code, 0, False, "MacKeyboard", now))
                    # Only swallow the release if we swallowed its press, so apps never see a
                    # press without its release.
                    if mac_code in self._swallowed_down:
                        self._swallowed_down.discard(mac_code)
                        return None
                elif etype == kCGEventFlagsChanged:
                    flag_bit = mod_mask_by_key.get(ev_code)
                    if flag_bit is not None:
                        flags = int(_cg.CGEventGetFlags(event))
                        val = 1 if (flags & flag_bit) else 0
                        self._enqueue(RawKeyEvent(ev_code, val, False, "MacKeyboard", now))
                return event

            cb = CGEventTapCallBack(_cb)
            tap = _cg.CGEventTapCreate(
                kCGSessionEventTap,
                kCGHeadInsertEventTap,
                kCGEventTapOptionDefault,
                mask,
                cb,
                None,
            )
            if not tap:
                self._tap_failed = True
                self.permission_errors = [
                    "macOS Accessibility permission required (System Settings -> Privacy & Security -> Accessibility)"
                ]
                self._ready.set()
                return

            tap_ref[0] = tap
            src = _cf.CFMachPortCreateRunLoopSource(None, tap, 0)
            self._runloop = _cf.CFRunLoopGetCurrent()
            _cf.CFRunLoopAddSource(self._runloop, src, kCFRunLoopCommonModes)
            _cg.CGEventTapEnable(tap, True)
            self._ready.set()
            _cf.CFRunLoopRun()

        def scan(self, force: bool = False) -> None:
            pass

        def _grab_active(self, now: float) -> bool:
            # Fail open: a grab older than GRAB_MAX_S is ignored so a stuck daemon can never
            # eat the keyboard.
            started = self._grab_started
            return started is not None and (now - started) < GRAB_MAX_S

        # Keys typed while grabbed never reach apps; the daemon must re-type them.
        swallows_while_grabbed = True

        def grab_keyboards(self) -> None:
            with self._grab_lock:
                self._grab_started = time.monotonic()

        def ungrab_keyboards(self) -> None:
            with self._grab_lock:
                self._grab_started = None

        @property
        def keyboards(self) -> List[InputDevice]:
            if self._tap_failed:
                return []
            return [InputDevice("cg-event-tap", -1, "macOS CGEventTap", True, False)]

        @property
        def pointers(self) -> List[InputDevice]:
            if self._tap_failed:
                return []
            return [InputDevice("cg-mouse-tap", -1, "macOS Mouse Tap", False, True)]

        def is_capslock_on(self) -> bool:
            flags = int(_cg.CGEventSourceFlagsState(1))
            return bool(flags & kCGEventFlagMaskAlphaShift)

        def read_nonblocking(self) -> List[RawKeyEvent]:
            self._drain_wake_pipe()
            out: List[RawKeyEvent] = []
            while True:
                try:
                    out.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            return out

        def poll(self, extra_fds=None, timeout: float = 0.2) -> Tuple[List[RawKeyEvent], List[int]]:
            extra_list = list(extra_fds) if extra_fds else []
            out = self.read_nonblocking()
            if out:
                ready_extra: List[int] = []
                if extra_list:
                    try:
                        r, _, _ = select.select(extra_list, [], [], 0)
                        ready_extra = [fd for fd in r if fd in extra_list]
                    except OSError:
                        pass
                return out, ready_extra

            watch = [self._wake_r] + extra_list
            try:
                ready, _, _ = select.select(watch, [], [], timeout)
            except (OSError, ValueError):
                return [], []

            out = self.read_nonblocking() if self._wake_r in ready else []
            ready_extra = [fd for fd in ready if fd in extra_list]
            return out, ready_extra

        def close(self) -> None:
            if self._runloop:
                _cf.CFRunLoopStop(self._runloop)
            for fd_attr in ("_wake_r", "_wake_w"):
                fd = getattr(self, fd_attr, -1)
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    setattr(self, fd_attr, -1)

    class MacVirtualKeyboard:
        """macOS CGEventPost keyboard injector using an isolated private event source."""

        def __init__(self, key_delay_ms: float = 3.0) -> None:
            self.key_delay = max(0.0, key_delay_ms / 1000.0)
            self._source = _cg.CGEventSourceCreate(kCGEventSourceStatePrivate)

        def _post(self, mac_code: int, key_down: bool, shift: bool = False) -> None:
            ev = _cg.CGEventCreateKeyboardEvent(self._source or None, mac_code, key_down)
            if not ev:
                return
            try:
                _cg.CGEventSetIntegerValueField(ev, kCGEventSourceUserData, AUTOSWITCH_MAGIC)
                _cg.CGEventSetFlags(ev, kCGEventFlagMaskShift if shift else 0)
                _cg.CGEventPost(kCGSessionEventTap, ev)
            finally:
                _cf.CFRelease(ev)

        def tap(self, evdev_code: int, shift: bool = False, delay: Optional[float] = None) -> None:
            mac_code = EVDEV_TO_MAC.get(evdev_code)
            if mac_code is None:
                return
            d = self.key_delay if delay is None else delay
            self._post(mac_code, True, shift=shift)
            if d > 0:
                time.sleep(d)
            self._post(mac_code, False, shift=shift)
            if d > 0:
                time.sleep(d)

        def send_backspaces(self, count: int) -> None:
            for _ in range(count):
                self.tap(KEY_BACKSPACE)

        def send_switch_layout(self, method: str = "carbon_tis") -> None:
            # Direct Carbon TIS switching happens in MacLayoutManager.switch_to
            pass

        def replay_keystrokes(self, keys: List[KeyStroke]) -> None:
            for ks in keys:
                self.tap(ks.code, shift=ks.shift)

        def close(self) -> None:
            if getattr(self, "_source", None):
                _cf.CFRelease(self._source)
                self._source = None
