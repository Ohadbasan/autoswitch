"""Linux evdev keycodes and XKB keyboard layout mappings (US and Hebrew SI-1452)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Linux input event types
EV_SYN = 0x00
EV_KEY = 0x01
EV_LED = 0x11

SYN_REPORT = 0
LED_CAPSL = 0x01

# Keycodes from /usr/include/linux/input-event-codes.h
KEY_ESC = 1
KEY_1 = 2
KEY_2 = 3
KEY_3 = 4
KEY_4 = 5
KEY_5 = 6
KEY_6 = 7
KEY_7 = 8
KEY_8 = 9
KEY_9 = 10
KEY_0 = 11
KEY_MINUS = 12
KEY_EQUAL = 13
KEY_BACKSPACE = 14
KEY_TAB = 15
KEY_Q = 16
KEY_W = 17
KEY_E = 18
KEY_R = 19
KEY_T = 20
KEY_Y = 21
KEY_U = 22
KEY_I = 23
KEY_O = 24
KEY_P = 25
KEY_LEFTBRACE = 26
KEY_RIGHTBRACE = 27
KEY_ENTER = 28
KEY_LEFTCTRL = 29
KEY_A = 30
KEY_S = 31
KEY_D = 32
KEY_F = 33
KEY_G = 34
KEY_H = 35
KEY_J = 36
KEY_K = 37
KEY_L = 38
KEY_SEMICOLON = 39
KEY_APOSTROPHE = 40
KEY_GRAVE = 41
KEY_LEFTSHIFT = 42
KEY_BACKSLASH = 43
KEY_Z = 44
KEY_X = 45
KEY_C = 46
KEY_V = 47
KEY_B = 48
KEY_N = 49
KEY_M = 50
KEY_COMMA = 51
KEY_DOT = 52
KEY_SLASH = 53
KEY_RIGHTSHIFT = 54
KEY_LEFTALT = 56
KEY_SPACE = 57
KEY_CAPSLOCK = 58
KEY_SCROLLLOCK = 70
KEY_KPENTER = 96
KEY_RIGHTCTRL = 97
KEY_RIGHTALT = 100
KEY_HOME = 102
KEY_UP = 103
KEY_PAGEUP = 104
KEY_LEFT = 105
KEY_RIGHT = 106
KEY_END = 107
KEY_DOWN = 108
KEY_PAGEDOWN = 109
KEY_INSERT = 110
KEY_DELETE = 111
KEY_PAUSE = 119
KEY_LEFTMETA = 125
KEY_RIGHTMETA = 126
KEY_KEYBOARD = 374  # XF86Keyboard (default GNOME input-source switch key)

# Mouse buttons (clear buffer when user clicks to reposition cursor)
BTN_LEFT = 272
BTN_RIGHT = 273
BTN_MIDDLE = 274
MOUSE_BUTTONS = frozenset({BTN_LEFT, BTN_RIGHT, BTN_MIDDLE})

SHIFT_KEYS = frozenset({KEY_LEFTSHIFT, KEY_RIGHTSHIFT})
CTRL_KEYS = frozenset({KEY_LEFTCTRL, KEY_RIGHTCTRL})
ALT_KEYS = frozenset({KEY_LEFTALT, KEY_RIGHTALT})
META_KEYS = frozenset({KEY_LEFTMETA, KEY_RIGHTMETA})
NON_SHIFT_MODIFIERS = CTRL_KEYS | ALT_KEYS | META_KEYS
# Ctrl and Left-Alt letter shortcuts should work in Latin even when typing in Hebrew;
# Super (WM shortcuts) and Right-Alt (AltGr symbols/nikud) are excluded.
SHORTCUT_SWITCH_MODIFIERS = CTRL_KEYS | frozenset({KEY_LEFTALT})
SHORTCUT_EXCLUDE_MODIFIERS = META_KEYS | frozenset({KEY_RIGHTALT})

# Navigation / editing keys that invalidate our tracked word buffer
RESET_KEYS = frozenset({
    KEY_ESC,
    KEY_TAB,
    KEY_ENTER,
    KEY_KPENTER,
    KEY_HOME,
    KEY_UP,
    KEY_PAGEUP,
    KEY_LEFT,
    KEY_RIGHT,
    KEY_END,
    KEY_DOWN,
    KEY_PAGEDOWN,
    KEY_INSERT,
    KEY_DELETE,
    KEY_KEYBOARD,
})

# Keys that are digits or symbols which immediately mark a token as non-prose/code
DIGIT_KEYS = frozenset({
    KEY_1, KEY_2, KEY_3, KEY_4, KEY_5, KEY_6, KEY_7, KEY_8, KEY_9, KEY_0,
})

# (normal_char, shifted_char) for US QWERTY
LAYOUT_US: Dict[int, Tuple[str, str]] = {
    KEY_GRAVE: ("`", "~"),
    KEY_1: ("1", "!"),
    KEY_2: ("2", "@"),
    KEY_3: ("3", "#"),
    KEY_4: ("4", "$"),
    KEY_5: ("5", "%"),
    KEY_6: ("6", "^"),
    KEY_7: ("7", "&"),
    KEY_8: ("8", "*"),
    KEY_9: ("9", "("),
    KEY_0: ("0", ")"),
    KEY_MINUS: ("-", "_"),
    KEY_EQUAL: ("=", "+"),
    KEY_Q: ("q", "Q"),
    KEY_W: ("w", "W"),
    KEY_E: ("e", "E"),
    KEY_R: ("r", "R"),
    KEY_T: ("t", "T"),
    KEY_Y: ("y", "Y"),
    KEY_U: ("u", "U"),
    KEY_I: ("i", "I"),
    KEY_O: ("o", "O"),
    KEY_P: ("p", "P"),
    KEY_LEFTBRACE: ("[", "{"),
    KEY_RIGHTBRACE: ("]", "}"),
    KEY_A: ("a", "A"),
    KEY_S: ("s", "S"),
    KEY_D: ("d", "D"),
    KEY_F: ("f", "F"),
    KEY_G: ("g", "G"),
    KEY_H: ("h", "H"),
    KEY_J: ("j", "J"),
    KEY_K: ("k", "K"),
    KEY_L: ("l", "L"),
    KEY_SEMICOLON: (";", ":"),
    KEY_APOSTROPHE: ("'", '"'),
    KEY_BACKSLASH: ("\\", "|"),
    KEY_Z: ("z", "Z"),
    KEY_X: ("x", "X"),
    KEY_C: ("c", "C"),
    KEY_V: ("v", "V"),
    KEY_B: ("b", "B"),
    KEY_N: ("n", "N"),
    KEY_M: ("m", "M"),
    KEY_COMMA: (",", "<"),
    KEY_DOT: (".", ">"),
    KEY_SLASH: ("/", "?"),
}

# (normal_char, shifted_char) for Hebrew basic (SI-1452, /usr/share/X11/xkb/symbols/il)
LAYOUT_IL: Dict[int, Tuple[str, str]] = {
    KEY_GRAVE: (";", "~"),
    KEY_1: ("1", "!"),
    KEY_2: ("2", "@"),
    KEY_3: ("3", "#"),
    KEY_4: ("4", "$"),
    KEY_5: ("5", "%"),
    KEY_6: ("6", "^"),
    KEY_7: ("7", "&"),
    KEY_8: ("8", "*"),
    KEY_9: ("9", ")"),
    KEY_0: ("0", "("),
    KEY_MINUS: ("-", "_"),
    KEY_EQUAL: ("=", "+"),
    KEY_Q: ("/", "Q"),
    KEY_W: ("'", "W"),
    KEY_E: ("ק", "E"),
    KEY_R: ("ר", "R"),
    KEY_T: ("א", "T"),
    KEY_Y: ("ט", "Y"),
    KEY_U: ("ו", "U"),
    KEY_I: ("ן", "I"),
    KEY_O: ("ם", "O"),
    KEY_P: ("פ", "P"),
    KEY_LEFTBRACE: ("]", "}"),
    KEY_RIGHTBRACE: ("[", "{"),
    KEY_A: ("ש", "A"),
    KEY_S: ("ד", "S"),
    KEY_D: ("ג", "D"),
    KEY_F: ("כ", "F"),
    KEY_G: ("ע", "G"),
    KEY_H: ("י", "H"),
    KEY_J: ("ח", "J"),
    KEY_K: ("ל", "K"),
    KEY_L: ("ך", "L"),
    KEY_SEMICOLON: ("ף", ":"),
    KEY_APOSTROPHE: (",", '"'),
    KEY_BACKSLASH: ("\\", "|"),
    KEY_Z: ("ז", "Z"),
    KEY_X: ("ס", "X"),
    KEY_C: ("ב", "C"),
    KEY_V: ("ה", "V"),
    KEY_B: ("נ", "B"),
    KEY_N: ("מ", "N"),
    KEY_M: ("צ", "M"),
    KEY_COMMA: ("ת", ">"),
    KEY_DOT: ("ץ", "<"),
    KEY_SLASH: (".", "?"),
}

LAYOUTS: Dict[str, Dict[int, Tuple[str, str]]] = {
    "us": LAYOUT_US,
    "il": LAYOUT_IL,
}

# All printable keycodes we track in a word buffer
PRINTABLE_KEYS = frozenset(LAYOUT_US.keys())


@dataclass(frozen=True)
class KeyStroke:
    code: int
    shift: bool = False


def render_keystrokes(keys: List[KeyStroke], layout: str) -> str:
    """Render a list of physical KeyStrokes under the given XKB layout."""
    mapping = LAYOUTS.get(layout)
    if mapping is None:
        return ""
    out: List[str] = []
    for ks in keys:
        pair = mapping.get(ks.code)
        if pair is not None:
            out.append(pair[1] if ks.shift else pair[0])
    return "".join(out)


def is_universal_trigger(code: int, shift: bool) -> bool:
    """Return True if this key ends a word cleanly in BOTH US and IL layouts
    and is safe to backspace-and-retype after in passive mode."""
    if code == KEY_SPACE:
        return True
    if shift and code in (KEY_1, KEY_SLASH):  # '!' and '?' in both US and IL
        return True
    return False


def is_enter_key(code: int) -> bool:
    return code in (KEY_ENTER, KEY_KPENTER)


def is_layout_sensitive_key(code: int, from_layout: str, to_layout: str = "us") -> bool:
    """Return True if pressing `code` produces a different unshifted character in `from_layout` vs `to_layout`."""
    src_map = LAYOUTS.get(from_layout)
    dst_map = LAYOUTS.get(to_layout)
    if not src_map or not dst_map:
        return False
    src_pair = src_map.get(code)
    dst_pair = dst_map.get(code)
    if not src_pair or not dst_pair:
        return False
    return src_pair[0] != dst_pair[0]


def string_to_keystrokes(text: str, layout: str) -> Optional[List[KeyStroke]]:
    """Reverse-map a string typed under `layout` into physical KeyStrokes (for CLI testing)."""
    mapping = LAYOUTS.get(layout)
    if mapping is None:
        return None
    rev: Dict[str, KeyStroke] = {}
    for code, (lo, hi) in mapping.items():
        rev.setdefault(lo, KeyStroke(code, False))
        rev.setdefault(hi, KeyStroke(code, True))
    result: List[KeyStroke] = []
    for ch in text:
        ks = rev.get(ch)
        if ks is None:
            return None
        result.append(ks)
    return result


# Register full standard keyboard + media/Fn keycodes on uinput (excluding mouse/gamepad BTN_* 256..351)
ALL_UINPUT_KEYS = sorted(
    set(range(1, 249))
    | set(range(352, 536))
    | {KEY_KEYBOARD}
)

KEYCODE_NAMES: Dict[int, str] = {
    v: k
    for k, v in list(globals().items())
    if (k.startswith("KEY_") or k.startswith("BTN_")) and isinstance(v, int)
}


def keycode_name(code: int) -> str:
    """Return a human-readable evdev key name (e.g. 'KEY_A', 'BTN_LEFT')."""
    return KEYCODE_NAMES.get(code, f"KEY_{code}")
