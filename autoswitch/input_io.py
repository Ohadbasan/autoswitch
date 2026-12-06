"""Zero-dependency Linux evdev reader (with hotplug + pass-through grab) and uinput virtual keyboard."""

from __future__ import annotations

import errno
try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
import glob
import os
import select
import struct
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from .keycodes import (
    ALL_UINPUT_KEYS,
    BTN_LEFT,
    EV_KEY,
    EV_SYN,
    KEY_A,
    KEY_BACKSPACE,
    KEY_KEYBOARD,
    KEY_LEFTMETA,
    KEY_LEFTSHIFT,
    KEY_SPACE,
    KEY_Z,
    LED_CAPSL,
    SYN_REPORT,
    KeyStroke,
)

VIRTUAL_KBD_NAME = "autoswitch-virtual-keyboard"
# Vendor 0x0FAC is keyd's virtual-device marker (`dev->is_virtual = vendor == 0x0FAC`),
# so keyd ignores autoswitch-virtual-keyboard even under `[ids] *` instead of grabbing
# it and creating a keyd <-> autoswitch feedback deadlock. Product 0x0104 stays distinct
# from keyd's own virtual keyboard (0x0ADE) and pointer (0x1ADE).
VIRTUAL_KBD_VENDOR = 0x0FAC
VIRTUAL_KBD_PRODUCT = 0x0104

# Linux ioctl bit packing
_IOC_NRBITS = 8
_IOC_TYPEBITS = 8
_IOC_SIZEBITS = 14
_IOC_DIRBITS = 2
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS
_IOC_NONE = 0
_IOC_WRITE = 1
_IOC_READ = 2


def _IOC(direction: int, type_: str, nr: int, size: int) -> int:
    return (
        (direction << _IOC_DIRSHIFT)
        | (ord(type_) << _IOC_TYPESHIFT)
        | (nr << _IOC_NRSHIFT)
        | (size << _IOC_SIZESHIFT)
    )


def _IO(type_: str, nr: int) -> int:
    return _IOC(_IOC_NONE, type_, nr, 0)


def _IOW(type_: str, nr: int, size: int) -> int:
    return _IOC(_IOC_WRITE, type_, nr, size)


def _IOR(type_: str, nr: int, size: int) -> int:
    return _IOC(_IOC_READ, type_, nr, size)


# uinput ioctls
UI_DEV_CREATE = _IO("U", 1)
UI_DEV_DESTROY = _IO("U", 2)
UINPUT_SETUP_FMT = "HHHH80sI"
UI_DEV_SETUP = _IOW("U", 3, struct.calcsize(UINPUT_SETUP_FMT))
UI_SET_EVBIT = _IOW("U", 100, 4)
UI_SET_KEYBIT = _IOW("U", 101, 4)

# evdev ioctls
EVIOCGRAB = _IOW("E", 0x90, 4)


def EVIOCGNAME(length: int) -> int:
    return _IOR("E", 0x06, length)


def EVIOCGKEY(length: int) -> int:
    return _IOR("E", 0x18, length)


def EVIOCGLED(length: int) -> int:
    return _IOR("E", 0x19, length)


def EVIOCGBIT(ev: int, length: int) -> int:
    return _IOR("E", 0x20 + ev, length)


INPUT_EVENT_STRUCT = struct.Struct("llHHi")
INPUT_EVENT_SIZE = INPUT_EVENT_STRUCT.size


def _test_bit(bitmap: bytes, bit: int) -> bool:
    byte_idx = bit // 8
    if byte_idx >= len(bitmap):
        return False
    return bool(bitmap[byte_idx] & (1 << (bit % 8)))


def _get_device_name(fd: int) -> str:
    buf = bytearray(256)
    try:
        fcntl.ioctl(fd, EVIOCGNAME(len(buf)), buf)
        return buf.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _any_key_held(fd: int) -> bool:
    buf = bytearray(96)
    try:
        fcntl.ioctl(fd, EVIOCGKEY(len(buf)), buf)
        return any(buf)
    except OSError:
        return False


def _classify_device(fd: int) -> Tuple[bool, bool]:
    ev_bits = bytearray(4)
    try:
        fcntl.ioctl(fd, EVIOCGBIT(0, len(ev_bits)), ev_bits)
    except OSError:
        return False, False
    if not _test_bit(ev_bits, EV_KEY):
        return False, False

    key_bits = bytearray(96)
    try:
        fcntl.ioctl(fd, EVIOCGBIT(EV_KEY, len(key_bits)), key_bits)
    except OSError:
        return False, False

    is_kbd = (
        _test_bit(key_bits, KEY_A)
        and _test_bit(key_bits, KEY_Z)
        and _test_bit(key_bits, KEY_SPACE)
        and _test_bit(key_bits, KEY_BACKSPACE)
    )
    is_ptr = _test_bit(key_bits, BTN_LEFT)
    return is_kbd, is_ptr


@dataclass
class InputDevice:
    path: str
    fd: int
    name: str
    is_keyboard: bool
    is_pointer: bool
    grabbed: bool = False
    grab_busy_until: float = 0.0


def _is_device_grabbed_by_other(fd: int) -> bool:
    """Return True iff another process currently holds an exclusive EVIOCGRAB on fd."""
    if fcntl is None or _any_key_held(fd):
        return False
    try:
        fcntl.ioctl(fd, EVIOCGRAB, 1)
    except OSError as exc:
        return exc.errno == errno.EBUSY
    try:
        fcntl.ioctl(fd, EVIOCGRAB, 0)
    except OSError:
        pass
    return False


def is_virtual_keyboard_grabbed(name: str = VIRTUAL_KBD_NAME) -> bool:
    """Check whether another daemon (e.g. a key remapper) has exclusively grabbed
    autoswitch's own uinput virtual keyboard, which would deadlock pass-through mode."""
    if fcntl is None:
        return False
    for path in sorted(glob.glob("/dev/input/event*")):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        except OSError:
            continue
        try:
            if _get_device_name(fd) == name:
                return _is_device_grabbed_by_other(fd)
        finally:
            try:
                os.close(fd)
            except OSError:
                pass
    return False


@dataclass(frozen=True)
class RawKeyEvent:
    code: int
    value: int  # 0=up, 1=down, 2=repeat
    is_pointer: bool
    device_name: str
    timestamp: float


class EvdevMonitor:
    """Monitors physical keyboards (with pass-through EVIOCGRAB) and mouse clicks."""

    def __init__(self, rescan_interval: float = 2.5, passthrough: bool = True) -> None:
        self._devices: Dict[str, InputDevice] = {}
        self._rescan_interval = rescan_interval
        self._last_scan = 0.0
        self.is_passthrough = passthrough
        self.permission_errors: List[str] = []

    @staticmethod
    def _drain_fd(fd: int) -> None:
        while True:
            try:
                data = os.read(fd, INPUT_EVENT_SIZE * 64)
                if not data:
                    break
            except OSError:
                break

    def _try_grab_device_atomically(self, dev: InputDevice) -> bool:
        """Grab a keyboard ONLY when zero keys are held both immediately before AND
        immediately after EVIOCGRAB. If a key went down in the microsecond before
        EVIOCGRAB (meaning the compositor saw KEY_DOWN and we would steal KEY_UP,
        permanently sticking that key in Wayland/Mutter), immediately ungrab and retry later."""
        if not dev.is_keyboard or dev.grabbed:
            return True
        if _any_key_held(dev.fd):
            return False
        try:
            fcntl.ioctl(dev.fd, EVIOCGRAB, 1)
        except OSError as exc:
            if exc.errno == errno.EBUSY:
                dev.grab_busy_until = time.monotonic() + self._rescan_interval
            return False
        if _any_key_held(dev.fd):
            try:
                fcntl.ioctl(dev.fd, EVIOCGRAB, 0)
            except OSError:
                pass
            return False
        self._drain_fd(dev.fd)
        dev.grabbed = True
        dev.grab_busy_until = 0.0
        return True

    def _grab_device_cleanly(self, dev: InputDevice) -> None:
        if not dev.is_keyboard or dev.grabbed:
            return
        # Wait briefly for any currently held key to release, then grab atomically.
        # If the user is actively typing through the window, NEVER force-grab while a key
        # is held (which would stick that key in Mutter/libinput); defer to poll() instead.
        deadline = time.monotonic() + 0.25
        while time.monotonic() < deadline:
            if self._try_grab_device_atomically(dev):
                return
            if dev.grab_busy_until > time.monotonic():
                return
            time.sleep(0.005)

    @staticmethod
    def is_virtual_keyboard_grabbed() -> bool:
        return is_virtual_keyboard_grabbed()

    def scan(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_scan) < self._rescan_interval:
            return
        self._last_scan = now

        present_paths = set(sorted(glob.glob("/dev/input/event*")))
        for path in list(self._devices.keys()):
            if path not in present_paths:
                self._close_device(path)

        perm_errors: List[str] = []
        for path in sorted(present_paths):
            if path in self._devices:
                continue
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            except PermissionError:
                perm_errors.append(path)
                continue
            except OSError:
                continue

            name = _get_device_name(fd)
            if name == VIRTUAL_KBD_NAME or name.startswith("autoswitch-"):
                os.close(fd)
                continue

            is_kbd, is_ptr = _classify_device(fd)
            if not (is_kbd or is_ptr):
                os.close(fd)
                continue

            dev = InputDevice(
                path=path,
                fd=fd,
                name=name,
                is_keyboard=is_kbd,
                is_pointer=is_ptr,
            )
            if self.is_passthrough and is_kbd:
                self._grab_device_cleanly(dev)
            self._devices[path] = dev

        self.permission_errors = perm_errors

    def _close_device(self, path: str) -> None:
        dev = self._devices.pop(path, None)
        if dev is not None:
            if dev.grabbed:
                try:
                    fcntl.ioctl(dev.fd, EVIOCGRAB, 0)
                except OSError:
                    pass
            try:
                os.close(dev.fd)
            except OSError:
                pass

    def close(self) -> None:
        self.ungrab_keyboards()
        for path in list(self._devices.keys()):
            self._close_device(path)

    def grab_keyboards(self) -> None:
        for dev in self.keyboards:
            if not dev.grabbed:
                try:
                    fcntl.ioctl(dev.fd, EVIOCGRAB, 1)
                    dev.grabbed = True
                except OSError:
                    pass

    def ungrab_keyboards(self) -> None:
        for dev in self.keyboards:
            if dev.grabbed:
                try:
                    fcntl.ioctl(dev.fd, EVIOCGRAB, 0)
                except OSError:
                    pass
                dev.grabbed = False

    @property
    def keyboards(self) -> List[InputDevice]:
        return [d for d in self._devices.values() if d.is_keyboard]

    @property
    def pointers(self) -> List[InputDevice]:
        return [d for d in self._devices.values() if d.is_pointer]

    def is_capslock_on(self) -> bool:
        buf = bytearray(4)
        for dev in self.keyboards:
            try:
                fcntl.ioctl(dev.fd, EVIOCGLED(len(buf)), buf)
                if _test_bit(buf, LED_CAPSL):
                    return True
            except OSError:
                continue
        return False

    def _read_fd(self, dev: InputDevice) -> List[RawKeyEvent]:
        events: List[RawKeyEvent] = []
        while True:
            try:
                data = os.read(dev.fd, INPUT_EVENT_SIZE * 64)
            except BlockingIOError:
                break
            except OSError as exc:
                if exc.errno in (errno.ENODEV, errno.EBADF, errno.EIO):
                    self._close_device(dev.path)
                break
            if not data:
                break
            n = len(data) // INPUT_EVENT_SIZE
            for i in range(n):
                sec, usec, etype, code, value = INPUT_EVENT_STRUCT.unpack_from(
                    data, i * INPUT_EVENT_SIZE
                )
                if etype == EV_KEY:
                    events.append(
                        RawKeyEvent(
                            code=code,
                            value=value,
                            is_pointer=dev.is_pointer and not dev.is_keyboard,
                            device_name=dev.name,
                            timestamp=sec + usec / 1_000_000.0,
                        )
                    )
        return events

    def read_nonblocking(self) -> List[RawKeyEvent]:
        events: List[RawKeyEvent] = []
        for dev in list(self._devices.values()):
            events.extend(self._read_fd(dev))
        return events

    def poll(
        self, extra_fds: Optional[List[int]] = None, timeout: float = 0.2
    ) -> Tuple[List[RawKeyEvent], List[int]]:
        self.scan()
        pending_grab = False
        if self.is_passthrough:
            now = time.monotonic()
            for dev in self.keyboards:
                if not dev.grabbed:
                    if now < dev.grab_busy_until:
                        continue
                    if not self._try_grab_device_atomically(dev):
                        if dev.grab_busy_until <= now:
                            pending_grab = True
                            # Drain events while ungrabbed so Mutter handles them directly
                            # without autoswitch forwarding duplicates through uinput.
                            self._drain_fd(dev.fd)

        fd_map: Dict[int, InputDevice] = {
            d.fd: d
            for d in self._devices.values()
            if (not self.is_passthrough) or (not d.is_keyboard) or d.grabbed
        }
        watch_fds = list(fd_map.keys()) + (extra_fds or [])
        effective_timeout = min(timeout, 0.015) if pending_grab else timeout
        if not watch_fds:
            time.sleep(min(effective_timeout, 0.2))
            return [], []

        try:
            readable, _, _ = select.select(watch_fds, [], [], effective_timeout)
        except (InterruptedError, ValueError):
            return [], []

        events: List[RawKeyEvent] = []
        ready_extra: List[int] = []

        for fd in readable:
            if fd not in fd_map:
                ready_extra.append(fd)
                continue
            events.extend(self._read_fd(fd_map[fd]))
        return events, ready_extra


class VirtualKeyboard:
    """uinput virtual keyboard acting as both pass-through proxy and switch injector."""

    def __init__(self, key_delay_ms: float = 3.0) -> None:
        self.key_delay = max(0.0, key_delay_ms / 1000.0)
        self._fd: Optional[int] = None
        self._registered_keys = set(ALL_UINPUT_KEYS)
        self._held: Set[int] = set()
        self._setup()

    def _setup(self) -> None:
        fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(fd, UI_SET_EVBIT, EV_KEY)
            for code in ALL_UINPUT_KEYS:
                fcntl.ioctl(fd, UI_SET_KEYBIT, code)
            setup = struct.pack(
                UINPUT_SETUP_FMT,
                0x03,  # BUS_USB
                VIRTUAL_KBD_VENDOR,
                VIRTUAL_KBD_PRODUCT,
                1,
                VIRTUAL_KBD_NAME.encode("utf-8"),
                0,
            )
            fcntl.ioctl(fd, UI_DEV_SETUP, setup)
            fcntl.ioctl(fd, UI_DEV_CREATE)
        except Exception:
            os.close(fd)
            raise
        self._fd = fd
        time.sleep(0.15)

    def _emit(self, etype: int, code: int, value: int) -> None:
        if self._fd is None:
            return
        os.write(self._fd, INPUT_EVENT_STRUCT.pack(0, 0, etype, code, value))

    def _sync(self) -> None:
        self._emit(EV_SYN, SYN_REPORT, 0)

    def press(self, code: int) -> None:
        if code not in self._registered_keys:
            return
        self._held.add(code)
        self._emit(EV_KEY, code, 1)
        self._sync()

    def release(self, code: int) -> None:
        if code not in self._registered_keys:
            return
        if code not in self._held:
            return
        self._held.discard(code)
        self._emit(EV_KEY, code, 0)
        self._sync()

    def forward_raw(self, code: int, value: int) -> None:
        """Forward a physical key press/release in pass-through mode.
        Ignores value=2 (kernel repeat) since Wayland/Mutter handles key repeat cleanly."""
        if value == 1:
            self.press(code)
        elif value == 0:
            self.release(code)

    def release_all_held(self) -> List[int]:
        """Release all currently pressed keys on the virtual keyboard and return them."""
        held = list(self._held)
        for code in held:
            self.release(code)
        return held

    def tap(self, code: int, delay: Optional[float] = None) -> None:
        if code not in self._registered_keys:
            return
        d = self.key_delay if delay is None else delay
        self.press(code)
        if d > 0:
            time.sleep(d)
        self.release(code)
        if d > 0:
            time.sleep(d)

    def send_backspaces(self, count: int) -> None:
        for _ in range(count):
            self.tap(KEY_BACKSPACE)

    def send_switch_layout(self, method: str = "super_space") -> None:
        if method == "xf86keyboard":
            self.tap(KEY_KEYBOARD, delay=0.008)
        else:
            self.press(KEY_LEFTMETA)
            time.sleep(0.006)
            self.tap(KEY_SPACE, delay=0.006)
            time.sleep(0.006)
            self.release(KEY_LEFTMETA)
            time.sleep(0.006)

    def replay_keystrokes(self, keys: List[KeyStroke]) -> None:
        shift_held = False
        try:
            for ks in keys:
                if ks.shift and not shift_held:
                    self.press(KEY_LEFTSHIFT)
                    time.sleep(max(self.key_delay, 0.0025))
                    shift_held = True
                elif not ks.shift and shift_held:
                    self.release(KEY_LEFTSHIFT)
                    time.sleep(max(self.key_delay, 0.0025))
                    shift_held = False
                self.tap(ks.code)
        finally:
            if shift_held:
                self.release(KEY_LEFTSHIFT)
                time.sleep(self.key_delay)

    def close(self) -> None:
        if self._fd is not None:
            try:
                self.release_all_held()
            except OSError:
                pass
            try:
                fcntl.ioctl(self._fd, UI_DEV_DESTROY)
            except OSError:
                pass
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def __del__(self) -> None:
        self.close()
