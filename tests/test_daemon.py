"""End-to-end deterministic simulation tests for AutoSwitchDaemon.

Simulates a real focused text editor, GNOME layout state, physical keyboard events
(including fast rollover, intra-batch events, EVIOCGRAB buffering, Backspace editing,
mouse clicks, shortcuts, CapsLock, and double-tap Right Shift), and verifies the exact
final text on screen."""

from __future__ import annotations

import time
import unittest
from collections import deque
from typing import Deque, List, Optional
from unittest.mock import patch

from autoswitch.config import Config
from autoswitch.daemon import AutoSwitchDaemon
from autoswitch.detector import LanguageDetector
from autoswitch.input_io import RawKeyEvent
from autoswitch.keycodes import (
    BTN_LEFT,
    KEY_0,
    KEY_1,
    KEY_4,
    KEY_A,
    KEY_APOSTROPHE,
    KEY_BACKSPACE,
    KEY_C,
    KEY_ENTER,
    KEY_L,
    KEY_LEFT,
    KEY_LEFTALT,
    KEY_LEFTCTRL,
    KEY_LEFTMETA,
    KEY_LEFTSHIFT,
    KEY_PAUSE,
    KEY_RIGHTALT,
    KEY_RIGHTCTRL,
    KEY_RIGHTSHIFT,
    KEY_SCROLLLOCK,
    KEY_SLASH,
    KEY_SPACE,
    KEY_X,
    KEY_Z,
    LAYOUTS,
    NON_SHIFT_MODIFIERS,
    KeyStroke,
    render_keystrokes,
    string_to_keystrokes,
)


class SimulatedDesktop:
    """Simulates focused editor text buffer + GNOME layout + evdev grab + uinput replay."""

    def __init__(self, initial_layout: str = "us") -> None:
        self.layout = initial_layout
        self.sources = ["us", "il"]
        self.text = ""
        self.grabbed = False
        self.capslock = False
        self.shift_down = False
        self.ctrl_down = False
        self._queued_while_poll: Deque[RawKeyEvent] = deque()
        self._queued_during_grab: Deque[RawKeyEvent] = deque()
        self.switch_calls = 0

    def _apply_char(self, code: int, shift: bool) -> None:
        if code == KEY_SPACE:
            self.text += " "
            return
        if code == KEY_BACKSPACE:
            if self.text:
                self.text = self.text[:-1]
            return
        pair = LAYOUTS[self.layout].get(code)
        if pair is not None:
            self.text += pair[1] if shift else pair[0]

    def physical_event(self, code: int, value: int) -> RawKeyEvent:
        """Emit a physical key event; delivers to editor unless keyboard is grabbed."""
        if code in (KEY_LEFTSHIFT, KEY_RIGHTSHIFT):
            self.shift_down = value == 1
        elif code == KEY_LEFTCTRL:
            self.ctrl_down = value == 1
        elif value == 1 and not self.grabbed and not self.ctrl_down:
            self._apply_char(code, self.shift_down)
        return RawKeyEvent(
            code=code,
            value=value,
            is_pointer=(code == BTN_LEFT),
            device_name="SimKeyboard",
            timestamp=time.monotonic(),
        )

    # --- Mock EvdevMonitor interface ---
    def grab_keyboards(self) -> None:
        self.grabbed = True

    def ungrab_keyboards(self) -> None:
        self.grabbed = False

    def is_capslock_on(self) -> bool:
        return self.capslock

    def poll(self, extra_fds=None, timeout: float = 0.01):
        if self._queued_while_poll:
            evs = list(self._queued_while_poll)
            self._queued_while_poll.clear()
            return evs, []
        return [], []

    def read_nonblocking(self) -> List[RawKeyEvent]:
        if self.grabbed and self._queued_during_grab:
            ev = self._queued_during_grab.popleft()
            return [ev]
        if not self.grabbed and self._queued_while_poll:
            evs = list(self._queued_while_poll)
            self._queued_while_poll.clear()
            return evs
        return []

    def close(self) -> None:
        pass

    # --- Mock GnomeLayoutManager interface ---
    def get_sources(self) -> List[str]:
        return list(self.sources)

    def get_current_layout(self) -> str:
        return self.layout

    def preferred_switch_method(self) -> str:
        return "super_space"

    def switch_to(self, target_layout: str, send_switch_fn, pump_fn=None, timeout_ms=300, settle_ms=0) -> bool:
        if self.layout == target_layout:
            return True
        send_switch_fn("super_space")
        if pump_fn:
            pump_fn()
        return self.layout == target_layout

    # --- Mock VirtualKeyboard interface ---
    def send_backspaces(self, count: int) -> None:
        for _ in range(count):
            if self.text:
                self.text = self.text[:-1]

    def send_switch_layout(self, method: str = "super_space") -> None:
        self.switch_calls += 1
        idx = self.sources.index(self.layout)
        self.layout = self.sources[(idx + 1) % len(self.sources)]

    def replay_keystrokes(self, keys: List[KeyStroke]) -> None:
        for ks in keys:
            self._apply_char(ks.code, ks.shift)


def _tap_keystrokes(
    desktop: SimulatedDesktop,
    keys: List[KeyStroke],
    trailing_space: bool = True,
) -> List[RawKeyEvent]:
    """Generate clean physical press+release events for `keys` (+ optional Space)."""
    evs: List[RawKeyEvent] = []
    for ks in keys:
        if ks.shift:
            evs.append(desktop.physical_event(KEY_LEFTSHIFT, 1))
        evs.append(desktop.physical_event(ks.code, 1))
        evs.append(desktop.physical_event(ks.code, 0))
        if ks.shift:
            evs.append(desktop.physical_event(KEY_LEFTSHIFT, 0))
    if trailing_space:
        evs.append(desktop.physical_event(KEY_SPACE, 1))
        evs.append(desktop.physical_event(KEY_SPACE, 0))
    return evs


class TestDaemonEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shared_detector = LanguageDetector(min_word_length=2)

    def _make_daemon(self, initial_layout: str = "us"):
        desktop = SimulatedDesktop(initial_layout=initial_layout)
        cfg = Config(
            enabled=True,
            layouts=["us", "il"],
            min_word_length=2,
            key_delay_ms=0.0,
            pre_delete_settle_ms=0.0,
            switch_settle_ms=0.0,
            switch_timeout_ms=100.0,
        )
        # Fresh copy of ignore set per test
        self.shared_detector.ignore_words = set()
        daemon = AutoSwitchDaemon(
            config=cfg,
            layout_mgr=desktop,
            detector=self.shared_detector,
            monitor=desktop,
            vkbd=desktop,
        )
        return desktop, daemon

    def _type_word(
        self,
        desktop: SimulatedDesktop,
        daemon: AutoSwitchDaemon,
        intended: str,
        intended_layout: str,
        trailing_space: bool = True,
    ) -> None:
        keys = string_to_keystrokes(intended, intended_layout)
        self.assertIsNotNone(keys)
        for ev in _tap_keystrokes(desktop, keys, trailing_space=trailing_space):
            daemon.process_events([ev])

    def test_simple_us_to_il_and_il_to_us(self) -> None:
        desktop, daemon = self._make_daemon("us")
        self._type_word(desktop, daemon, "שלום", "il")
        self.assertEqual(desktop.text, "שלום ")
        self.assertEqual(desktop.layout, "il")

        self._type_word(desktop, daemon, "hello", "us")
        self.assertEqual(desktop.text, "שלום hello ")
        self.assertEqual(desktop.layout, "us")

    def test_fast_typing_intra_batch_rollover_deletes_all(self) -> None:
        """Simulate typing 'hfuk kbxu,' ('יכול לנסות') where 'k' arrives in the SAME
        evdev read batch as Space — verifies ZERO leftover characters from 'hfuk'."""
        desktop, daemon = self._make_daemon("us")
        k1 = string_to_keystrokes("יכול", "il")
        k2 = string_to_keystrokes("לנסות", "il")

        # Type 'hfuk'
        for ev in _tap_keystrokes(desktop, k1, trailing_space=False):
            daemon.process_events([ev])

        # Space down, Space up, AND next letter 'k' (ל) down+up arrive in ONE batch!
        batch = [
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(KEY_SPACE, 0),
            desktop.physical_event(k2[0].code, 1),
            desktop.physical_event(k2[0].code, 0),
        ]
        daemon.process_events(batch)
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.text, "יכול ל")

        # Finish typing 'נסות ' (remaining letters of k2)
        for ev in _tap_keystrokes(desktop, k2[1:], trailing_space=True):
            daemon.process_events([ev])
        self.assertEqual(desktop.text, "יכול לנסות ")
        self.assertEqual(desktop.switch_calls, 1)

    def test_fast_typing_continuous_rollover_still_held_never_aborts(self) -> None:
        """Simulate 150 WPM rollover where finger is STILL holding down the next letter 'k'
        when Space releases — daemon must NOT abort and must delete all chars cleanly."""
        desktop, daemon = self._make_daemon("us")
        k1 = string_to_keystrokes("יכול", "il")
        k2 = string_to_keystrokes("לנסות", "il")

        for ev in _tap_keystrokes(desktop, k1, trailing_space=False):
            daemon.process_events([ev])

        # Space down -> 'k' down (rollover!) -> Space up (while 'k' is STILL held!)
        batch = [
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(k2[0].code, 1),
            desktop.physical_event(KEY_SPACE, 0),
        ]
        daemon.process_events(batch)
        # Release 'k' afterwards and finish 'נסות '
        daemon.process_events([desktop.physical_event(k2[0].code, 0)])
        for ev in _tap_keystrokes(desktop, k2[1:], trailing_space=True):
            daemon.process_events([ev])

        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.text, "יכול לנסות ")

    def test_keys_typed_during_typo_fix_grab_are_retyped_in_order(self) -> None:
        """Fast typing while a typo fix is being typed: keys swallowed by the grab must be
        re-typed after the fix, in order, not dropped."""
        desktop, daemon = self._make_daemon("us")
        for ev in _tap_keystrokes(desktop, string_to_keystrokes("helllo", "us"), trailing_space=False):
            daemon.process_events([ev])
        w, o = string_to_keystrokes("wo", "us")
        desktop._queued_during_grab.extend([
            RawKeyEvent(w.code, 1, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(w.code, 0, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(o.code, 1, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(o.code, 0, False, "SimKeyboard", time.monotonic()),
        ])
        daemon.process_events([
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(KEY_SPACE, 0),
        ])
        self.assertEqual(desktop.text, "hello wo")

    def test_fast_typing_with_key_still_down_holds_and_retypes_next_word(self) -> None:
        """Fast typing: the next word's first key is still physically down when a switch
        fires. On a monitor that swallows keys while grabbed (macOS), the grab must still
        happen so the rest of the next word can't land in the middle of the fix."""
        desktop, daemon = self._make_daemon("il")
        desktop.swallows_while_grabbed = True
        for ev in _tap_keystrokes(desktop, string_to_keystrokes("hello", "us"), trailing_space=False):
            daemon.process_events([ev])
        y, o, u = string_to_keystrokes("you", "us")
        desktop._queued_during_grab.extend([
            RawKeyEvent(y.code, 0, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(o.code, 1, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(o.code, 0, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(u.code, 1, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(u.code, 0, False, "SimKeyboard", time.monotonic()),
        ])
        daemon.process_events([
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(y.code, 1),  # 'y' pressed, still held when the fix starts
            desktop.physical_event(KEY_SPACE, 0),
        ])
        self.assertEqual(desktop.layout, "us")
        self.assertEqual(desktop.text, "hello you")

    def test_keys_typed_during_grab_are_replayed_in_new_layout(self) -> None:
        """Keys pressed while EVIOCGRAB is active during the ~50ms switch must be queued
        and replayed cleanly in the NEW layout right after the converted word."""
        desktop, daemon = self._make_daemon("us")
        k1 = string_to_keystrokes("שלום", "il")
        k2 = string_to_keystrokes("מה", "il")

        for ev in _tap_keystrokes(desktop, k1, trailing_space=False):
            daemon.process_events([ev])

        # Pre-queue physical events that will arrive DURING the grab (grabbed -> not on screen yet!)
        desktop._queued_during_grab.extend([
            RawKeyEvent(k2[0].code, 1, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(k2[0].code, 0, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(k2[1].code, 1, False, "SimKeyboard", time.monotonic()),
            RawKeyEvent(k2[1].code, 0, False, "SimKeyboard", time.monotonic()),
        ])

        daemon.process_events([
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(KEY_SPACE, 0),
        ])
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.text, "שלום מה")

        # Typing Space after 'מה' should keep it in Hebrew without switching back!
        daemon.process_events([
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(KEY_SPACE, 0),
        ])
        self.assertEqual(desktop.text, "שלום מה ")
        self.assertEqual(desktop.layout, "il")

    def test_mid_sentence_bilingual_code_switching(self) -> None:
        """Typing a bilingual sentence without ever manually switching layout:
        'אני עובד על github עכשיו ' and 'I love שלום today '."""
        desktop, daemon = self._make_daemon("il")
        self._type_word(desktop, daemon, "אני", "il")
        self._type_word(desktop, daemon, "עובד", "il")
        self._type_word(desktop, daemon, "על", "il")
        self._type_word(desktop, daemon, "github", "us")
        self._type_word(desktop, daemon, "עכשיו", "il")
        self.assertEqual(desktop.text, "אני עובד על github עכשיו ")
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.switch_calls, 2)

        desktop2, daemon2 = self._make_daemon("us")
        self._type_word(desktop2, daemon2, "I", "us")
        self._type_word(desktop2, daemon2, "love", "us")
        self._type_word(desktop2, daemon2, "שלום", "il")
        self._type_word(desktop2, daemon2, "today", "us")
        self.assertEqual(desktop2.text, "I love שלום today ")
        self.assertEqual(desktop2.layout, "us")
        self.assertEqual(desktop2.switch_calls, 2)

    def test_ambiguous_first_word_back_correction(self) -> None:
        """When an ambiguous first word ('fi'/'do'/'re'/'עם') is followed by a clear word
        in the other language, BOTH words are converted cleanly."""
        cases = [
            ("us", [("כן", "il"), ("בסדר", "il")], "כן בסדר ", "il"),
            ("us", [("גם", "il"), ("שלום", "il")], "גם שלום ", "il"),
            ("us", [("רק", "il"), ("רגע", "il")], "רק רגע ", "il"),
            ("il", [("go", "us"), ("home", "us")], "go home ", "us"),
            ("il", [("i", "us"), ("think", "us")], "i think ", "us"),
            ("il", [("a", "us"), ("good", "us")], "a good ", "us"),
            ("il", [("so", "us"), ("i", "us"), ("think", "us")], "so i think ", "us"),
            ("il", [("do", "us"), ("i", "us"), ("looks", "us")], "do i looks ", "us"),
        ]
        for start_layout, words, expected_text, expected_layout in cases:
            desktop, daemon = self._make_daemon(start_layout)
            for w, w_lay in words:
                self._type_word(desktop, daemon, w, w_lay)
            self.assertEqual(desktop.text, expected_text, f"Failed for {words}")
            self.assertEqual(desktop.layout, expected_layout)

    def test_mid_sentence_bilingual_with_ambiguous_transition(self) -> None:
        """'אני עובד על ' + 'go home ' or 'i think ' (without switching): back-corrects
        the English prefix while preserving 'על' in Hebrew!"""
        desktop, daemon = self._make_daemon("il")
        self._type_word(desktop, daemon, "אני", "il")
        self._type_word(desktop, daemon, "עובד", "il")
        self._type_word(desktop, daemon, "על", "il")
        self._type_word(desktop, daemon, "go", "us")
        self._type_word(desktop, daemon, "home", "us")
        self.assertEqual(desktop.text, "אני עובד על go home ")
        self.assertEqual(desktop.layout, "us")

        desktop2, daemon2 = self._make_daemon("il")
        self._type_word(desktop2, daemon2, "אני", "il")
        self._type_word(desktop2, daemon2, "עובד", "il")
        self._type_word(desktop2, daemon2, "על", "il")
        self._type_word(desktop2, daemon2, "i", "us")
        self._type_word(desktop2, daemon2, "think", "us")
        self.assertEqual(desktop2.text, "אני עובד על i think ")
        self.assertEqual(desktop2.layout, "us")

    def test_backspace_editing_and_poisoned_buffer(self) -> None:
        desktop, daemon = self._make_daemon("us")
        # Type 'akuu' + Backspace + 'o ' -> 'שלום '
        keys = string_to_keystrokes("akuu", "us")
        for ev in _tap_keystrokes(desktop, keys, trailing_space=False):
            daemon.process_events([ev])
        daemon.process_events([
            desktop.physical_event(KEY_BACKSPACE, 1),
            desktop.physical_event(KEY_BACKSPACE, 0),
        ])
        for ev in _tap_keystrokes(desktop, string_to_keystrokes("o", "us"), trailing_space=True):
            daemon.process_events([ev])
        self.assertEqual(desktop.text, "שלום ")

        # Backspace past start of empty word (single quick BS into unknown text) stays poisoned
        desktop2, daemon2 = self._make_daemon("us")
        desktop2.text = "keep "
        daemon2.process_events([
            desktop2.physical_event(KEY_BACKSPACE, 1),
            desktop2.physical_event(KEY_BACKSPACE, 0),
        ])
        for ev in _tap_keystrokes(desktop2, string_to_keystrokes("akuo", "us"), trailing_space=True):
            daemon2.process_events([ev])
        self.assertEqual(desktop2.text, "keepakuo ")
        self.assertEqual(desktop2.layout, "us")

        # Deleting a just-switched word via Backspace ('שזה ') and then typing 'if i type '
        # must cleanly switch 'if' (first word!) with zero leftover 'ןכ'
        desktop3, daemon3 = self._make_daemon("us")
        self._type_word(desktop3, daemon3, "שזה", "il")
        self.assertEqual(desktop3.text, "שזה ")
        self.assertEqual(desktop3.layout, "il")
        for _ in range(4):  # Delete ' ', 'ה', 'ז', 'ש'
            daemon3.process_events([
                desktop3.physical_event(KEY_BACKSPACE, 1),
                desktop3.physical_event(KEY_BACKSPACE, 0),
            ])
        self.assertEqual(desktop3.text, "")
        for w in ["if", "i", "type"]:
            self._type_word(desktop3, daemon3, w, "us")
        self.assertEqual(desktop3.text, "if i type ")
        self.assertEqual(desktop3.layout, "us")

        # Clearing an existing unknown field by pressing Backspace 5 times then typing 'if i type '
        desktop4, daemon4 = self._make_daemon("il")
        desktop4.text = "hello"
        for _ in range(5):
            daemon4.process_events([
                desktop4.physical_event(KEY_BACKSPACE, 1),
                desktop4.physical_event(KEY_BACKSPACE, 0),
            ])
        self.assertEqual(desktop4.text, "")
        for w in ["if", "i", "type"]:
            self._type_word(desktop4, daemon4, w, "us")
        self.assertEqual(desktop4.text, "if i type ")
        self.assertEqual(desktop4.layout, "us")

    def test_punctuation_triggers_exclamation_and_question(self) -> None:
        desktop, daemon = self._make_daemon("us")
        for ev in _tap_keystrokes(desktop, string_to_keystrokes("שלום", "il"), trailing_space=False):
            daemon.process_events([ev])
        # Shift + 1 ('!')
        daemon.process_events([
            desktop.physical_event(KEY_LEFTSHIFT, 1),
            desktop.physical_event(KEY_1, 1),
            desktop.physical_event(KEY_1, 0),
            desktop.physical_event(KEY_LEFTSHIFT, 0),
        ])
        self.assertEqual(desktop.text, "שלום!")
        self.assertEqual(desktop.layout, "il")

    def test_capslock_mouse_and_shortcuts_safety(self) -> None:
        # CapsLock skips auto-switch
        desktop, daemon = self._make_daemon("us")
        desktop.capslock = True
        self._type_word(desktop, daemon, "שלום", "il")
        self.assertEqual(desktop.layout, "us")
        self.assertEqual(desktop.text, "akuo ")

        # Mouse click prevents back-correcting an earlier word from a different position
        desktop2, daemon2 = self._make_daemon("us")
        self._type_word(desktop2, daemon2, "כן", "il")  # stays 'fi '
        daemon2.process_events([desktop2.physical_event(BTN_LEFT, 1), desktop2.physical_event(BTN_LEFT, 0)])
        self._type_word(desktop2, daemon2, "בסדר", "il")
        # 'fi ' was before the mouse click, so ONLY 'בסדר ' gets switched!
        self.assertEqual(desktop2.text, "fi בסדר ")

        # Ctrl+C clears buffer
        desktop3, daemon3 = self._make_daemon("us")
        for ev in _tap_keystrokes(desktop3, string_to_keystrokes("ak", "us"), trailing_space=False):
            daemon3.process_events([ev])
        daemon3.process_events([
            desktop3.physical_event(KEY_LEFTCTRL, 1),
            desktop3.physical_event(KEY_C, 1),
            desktop3.physical_event(KEY_C, 0),
            desktop3.physical_event(KEY_LEFTCTRL, 0),
        ])
        self.assertEqual(daemon3._word_buf, [])

    def test_mid_sentence_acronyms_do_not_false_trigger(self) -> None:
        """Acronyms and abbreviations inside an English sentence ('make me a csv',
        'set the env', 'install the sdk', 'I think tbh it works') must stay English."""
        sentences = [
            "make me a csv",
            "set the env",
            "install the sdk",
            "I think tbh it works",
        ]
        for sent in sentences:
            desktop, daemon = self._make_daemon("us")
            for w in sent.split():
                self._type_word(desktop, daemon, w, "us")
            self.assertEqual(desktop.text, sent + " ", f"False switch in {sent!r}")
            self.assertEqual(desktop.layout, "us")
            self.assertEqual(desktop.switch_calls, 0)

    def test_double_tap_right_shift_toggles_enabled(self) -> None:
        desktop, daemon = self._make_daemon("us")
        self.assertTrue(daemon.enabled)

        # Double-tap Right Shift -> pauses autoswitch
        for _ in range(2):
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTSHIFT, 1),
                desktop.physical_event(KEY_RIGHTSHIFT, 0),
            ])
        self.assertFalse(daemon.enabled)

        # While paused, mistyped words are NOT switched
        self._type_word(desktop, daemon, "שלום", "il")
        self.assertEqual(desktop.text, "akuo ")
        self.assertEqual(desktop.layout, "us")

        # Double-tap Right Shift again -> resumes autoswitch
        for _ in range(2):
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTSHIFT, 1),
                desktop.physical_event(KEY_RIGHTSHIFT, 0),
            ])
        self.assertTrue(daemon.enabled)

        # Now auto-switching works again
        self._type_word(desktop, daemon, "שלום", "il")
        self.assertEqual(desktop.text, "akuo שלום ")
        self.assertEqual(desktop.layout, "il")

    def test_accidental_double_space_passive_and_safety(self) -> None:
        """Passive mode (macOS/Windows) collapses accidental double spaces between words
        (including intra-batch rollover and back-correction), while preserving indentation
        and PEP8 inline comments."""
        desktop, daemon = self._make_daemon("us")
        # Type 'hello  world ' with intra-batch rollover across Space #2 -> 'wo'
        for ev in _tap_keystrokes(desktop, string_to_keystrokes("hello", "us"), trailing_space=True):
            daemon.process_events([ev])
        w_keys = string_to_keystrokes("world", "us")
        batch = [
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(KEY_SPACE, 0),
            desktop.physical_event(w_keys[0].code, 1),
            desktop.physical_event(w_keys[0].code, 0),
            desktop.physical_event(w_keys[1].code, 1),
            desktop.physical_event(w_keys[1].code, 0),
        ]
        daemon.process_events(batch)
        for ev in _tap_keystrokes(desktop, w_keys[2:], trailing_space=True):
            daemon.process_events([ev])
        self.assertEqual(desktop.text, "hello world ")
        self.assertEqual(desktop.layout, "us")

        # Back-correction preserved across accidental double space ('fi  kdnrh ' -> 'כן לגמרי ')
        desktop2, daemon2 = self._make_daemon("us")
        self._type_word(desktop2, daemon2, "כן", "il", trailing_space=True)
        daemon2.process_events([
            desktop2.physical_event(KEY_SPACE, 1),
            desktop2.physical_event(KEY_SPACE, 0),
        ])
        self._type_word(desktop2, daemon2, "לגמרי", "il", trailing_space=True)
        self.assertEqual(desktop2.text, "כן לגמרי ")
        self.assertEqual(desktop2.layout, "il")

        # Leading indentation and PEP8 'x = 1  # comment ' stay untouched
        desktop3, daemon3 = self._make_daemon("us")
        for _ in range(4):
            daemon3.process_events([
                desktop3.physical_event(KEY_SPACE, 1),
                desktop3.physical_event(KEY_SPACE, 0),
            ])
        for tok in ["x", "=", "1"]:
            self._type_word(desktop3, daemon3, tok, "us", trailing_space=True)
        daemon3.process_events([
            desktop3.physical_event(KEY_SPACE, 1),
            desktop3.physical_event(KEY_SPACE, 0),
        ])
        self._type_word(desktop3, daemon3, "#note", "us", trailing_space=True)
        self.assertEqual(desktop3.text, "    x = 1  #note ")


class SimulatedPassthroughDesktop:
    """Simulates Linux pass-through mode (EVIOCGRAB on physical keyboard -> all keys
    reach the focused editor strictly via VirtualKeyboard)."""

    def __init__(self, initial_layout: str = "us") -> None:
        self.layout = initial_layout
        self.sources = ["us", "il"]
        self.text = ""
        self.is_passthrough = True
        self.capslock = False
        self._uinput_held: set[int] = set()
        self.switch_calls = 0
        self.shortcuts_seen: List[tuple] = []

    def _apply_uinput_press(self, code: int) -> None:
        if code in NON_SHIFT_MODIFIERS or code in {KEY_LEFTSHIFT, KEY_RIGHTSHIFT}:
            return
        mods = self._uinput_held & NON_SHIFT_MODIFIERS
        if mods:
            pair = LAYOUTS[self.layout].get(code)
            ch = (pair[1] if (self._uinput_held & {KEY_LEFTSHIFT, KEY_RIGHTSHIFT}) else pair[0]) if pair else str(code)
            self.shortcuts_seen.append((frozenset(mods), bool(self._uinput_held & {KEY_LEFTSHIFT, KEY_RIGHTSHIFT}), ch, self.layout))
            return
        if code == KEY_SPACE:
            self.text += " "
            return
        if code == KEY_BACKSPACE:
            if self.text:
                self.text = self.text[:-1]
            return
        if code in (KEY_ENTER,):
            self.text += "\n"
            return
        pair = LAYOUTS[self.layout].get(code)
        if pair is not None:
            shift = bool(self._uinput_held & {KEY_LEFTSHIFT, KEY_RIGHTSHIFT})
            self.text += pair[1] if shift else pair[0]

    def physical_event(self, code: int, value: int) -> RawKeyEvent:
        # In pass-through mode physical events NEVER reach the editor directly!
        return RawKeyEvent(
            code=code,
            value=value,
            is_pointer=(code == BTN_LEFT),
            device_name="SimPassthroughKbd",
            timestamp=time.monotonic(),
        )

    # --- EvdevMonitor interface ---
    def is_capslock_on(self) -> bool:
        return self.capslock

    def close(self) -> None:
        pass

    # --- GnomeLayoutManager interface ---
    def get_sources(self) -> List[str]:
        return list(self.sources)

    def get_current_layout(self) -> str:
        return self.layout

    def preferred_switch_method(self) -> str:
        return "super_space"

    def switch_to(self, target_layout: str, send_switch_fn, pump_fn=None, timeout_ms=300, settle_ms=0) -> bool:
        if self.layout == target_layout:
            return True
        send_switch_fn("super_space")
        return self.layout == target_layout

    # --- VirtualKeyboard interface ---
    def press(self, code: int) -> None:
        self._uinput_held.add(code)
        self._apply_uinput_press(code)

    def release(self, code: int) -> None:
        self._uinput_held.discard(code)

    def forward_raw(self, code: int, value: int) -> None:
        if value == 1:
            self.press(code)
        elif value == 0:
            self.release(code)

    def release_all_held(self) -> List[int]:
        held = list(self._uinput_held)
        self._uinput_held.clear()
        return held

    def send_backspaces(self, count: int) -> None:
        for _ in range(count):
            if self.text:
                self.text = self.text[:-1]

    def send_switch_layout(self, method: str = "super_space") -> None:
        self.switch_calls += 1
        idx = self.sources.index(self.layout)
        self.layout = self.sources[(idx + 1) % len(self.sources)]

    def replay_keystrokes(self, keys: List[KeyStroke]) -> None:
        for ks in keys:
            if ks.shift:
                self._uinput_held.add(KEY_LEFTSHIFT)
            else:
                self._uinput_held.discard(KEY_LEFTSHIFT)
            self._apply_uinput_press(ks.code)
        self._uinput_held.discard(KEY_LEFTSHIFT)


class TestDaemonPassthrough(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shared_detector = LanguageDetector(min_word_length=2)

    def _make_daemon(self, initial_layout: str = "us"):
        desktop = SimulatedPassthroughDesktop(initial_layout=initial_layout)
        cfg = Config(
            enabled=True,
            layouts=["us", "il"],
            min_word_length=2,
            key_delay_ms=0.0,
            pre_delete_settle_ms=0.0,
            switch_settle_ms=0.0,
            switch_timeout_ms=100.0,
        )
        self.shared_detector.ignore_words = set()
        daemon = AutoSwitchDaemon(
            config=cfg,
            layout_mgr=desktop,
            detector=self.shared_detector,
            monitor=desktop,
            vkbd=desktop,
        )
        return desktop, daemon

    def test_enter_fixes_fi_kdnrh_before_sending(self) -> None:
        """'fi kdnrh' + Enter (chat message without trailing Space) must become 'כן לגמרי\\n'."""
        desktop, daemon = self._make_daemon("us")
        events: List[RawKeyEvent] = []
        for word, sp in [("כן", True), ("לגמרי", False)]:
            events.extend(_tap_keystrokes(desktop, string_to_keystrokes(word, "il"), trailing_space=sp))
        events.append(desktop.physical_event(KEY_ENTER, 1))
        events.append(desktop.physical_event(KEY_ENTER, 0))
        daemon.process_events(events)
        self.assertEqual(desktop.text, "כן לגמרי\n")
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop._uinput_held, set())

    def test_enter_fixes_single_word_messages(self) -> None:
        """Single-word chat messages ('akuo<Enter>' -> 'שלום\\n', 'יקךךם<Enter>' -> 'hello\\n')."""
        desktop, daemon = self._make_daemon("us")
        evs = _tap_keystrokes(desktop, string_to_keystrokes("שלום", "il"), trailing_space=False)
        evs += [desktop.physical_event(KEY_ENTER, 1), desktop.physical_event(KEY_ENTER, 0)]
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "שלום\n")
        self.assertEqual(desktop.layout, "il")

        evs2 = _tap_keystrokes(desktop, string_to_keystrokes("hello", "us"), trailing_space=False)
        evs2 += [desktop.physical_event(KEY_ENTER, 1), desktop.physical_event(KEY_ENTER, 0)]
        daemon.process_events(evs2)
        self.assertEqual(desktop.text, "שלום\nhello\n")
        self.assertEqual(desktop.layout, "us")

    def test_extreme_200wpm_rollover_hakol_mesukan_zero_garble(self) -> None:
        """Reproduces 'vהכלו מכן' bug: typing 'הכל מסוכן ' ('vfk nxufi ') with overlapping
        fingers all arriving in ONE batch must produce exact 'הכל מסוכן ' with zero stray chars."""
        desktop, daemon = self._make_daemon("us")
        k1 = string_to_keystrokes("הכל", "il")     # v, f, k
        k2 = string_to_keystrokes("מסוכן", "il")   # n, x, u, f, i

        # Simulate chaotic 200 WPM overlapping rollover (keys pressed before previous released!)
        batch = [
            desktop.physical_event(k1[0].code, 1),  # v down
            desktop.physical_event(k1[1].code, 1),  # f down
            desktop.physical_event(k1[0].code, 0),  # v up
            desktop.physical_event(k1[2].code, 1),  # k down
            desktop.physical_event(k1[1].code, 0),  # f up
            desktop.physical_event(KEY_SPACE, 1),   # Space down (while k STILL held!)
            desktop.physical_event(k2[0].code, 1),  # n down (before Space up!)
            desktop.physical_event(k1[2].code, 0),  # k up
            desktop.physical_event(k2[1].code, 1),  # x down
            desktop.physical_event(KEY_SPACE, 0),   # Space up
            desktop.physical_event(k2[2].code, 1),  # u down
            desktop.physical_event(k2[0].code, 0),  # n up
            desktop.physical_event(k2[3].code, 1),  # f down
            desktop.physical_event(k2[1].code, 0),  # x up
            desktop.physical_event(k2[4].code, 1),  # i down
            desktop.physical_event(k2[2].code, 0),  # u up
            desktop.physical_event(KEY_SPACE, 1),   # Space down
            desktop.physical_event(k2[3].code, 0),  # f up
            desktop.physical_event(k2[4].code, 0),  # i up
            desktop.physical_event(KEY_SPACE, 0),   # Space up
        ]
        daemon.process_events(batch)
        self.assertEqual(desktop.text, "הכל מסוכן ")
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.switch_calls, 1)
        self.assertEqual(desktop._uinput_held, set())

    def test_shift_enter_preserves_shift_and_fixes_word(self) -> None:
        desktop, daemon = self._make_daemon("us")
        evs = _tap_keystrokes(desktop, string_to_keystrokes("שלום", "il"), trailing_space=False)
        evs += [
            desktop.physical_event(KEY_LEFTSHIFT, 1),
            desktop.physical_event(KEY_ENTER, 1),
            desktop.physical_event(KEY_ENTER, 0),
            desktop.physical_event(KEY_LEFTSHIFT, 0),
        ]
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "שלום\n")
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop._uinput_held, set())

    def test_ctrl_x_l_chord_in_hebrew_switches_to_us_before_shortcut(self) -> None:
        """OpenCode chord Ctrl+x then l while in Hebrew ('il') must switch to 'us' BEFORE
        Ctrl+x reaches the app, so the app sees clean Ctrl+x ('us') and then 'l' ('us')."""
        desktop, daemon = self._make_daemon("il")
        evs = [
            desktop.physical_event(KEY_LEFTCTRL, 1),
            desktop.physical_event(KEY_X, 1),
            desktop.physical_event(KEY_X, 0),
            desktop.physical_event(KEY_LEFTCTRL, 0),
            desktop.physical_event(KEY_L, 1),
            desktop.physical_event(KEY_L, 0),
        ]
        daemon.process_events(evs)
        self.assertEqual(desktop.layout, "us")
        self.assertEqual(desktop.switch_calls, 1)
        self.assertEqual(
            desktop.shortcuts_seen,
            [(frozenset({KEY_LEFTCTRL}), False, "x", "us")],
        )
        self.assertEqual(desktop.text, "l")
        self.assertEqual(desktop._uinput_held, set())

    def test_ctrl_shift_c_preserves_shift_and_switches_to_us(self) -> None:
        desktop, daemon = self._make_daemon("il")
        evs = [
            desktop.physical_event(KEY_LEFTCTRL, 1),
            desktop.physical_event(KEY_LEFTSHIFT, 1),
            desktop.physical_event(KEY_C, 1),
            desktop.physical_event(KEY_C, 0),
            desktop.physical_event(KEY_LEFTSHIFT, 0),
            desktop.physical_event(KEY_LEFTCTRL, 0),
        ]
        daemon.process_events(evs)
        self.assertEqual(desktop.layout, "us")
        self.assertEqual(
            desktop.shortcuts_seen,
            [(frozenset({KEY_LEFTCTRL}), True, "C", "us")],
        )
        self.assertEqual(desktop._uinput_held, set())

    def test_ctrl_a_in_hebrew_sends_latin_and_restores_hebrew(self) -> None:
        """Pressing Ctrl+A while editing Hebrew must deliver Ctrl+a in 'us' so apps handle it,
        then restore 'il' once Ctrl is released so immediate Hebrew editing (e.g. typing 'ני')
        stays in Hebrew instead of producing English."""
        desktop, daemon = self._make_daemon("il")
        evs = [
            desktop.physical_event(KEY_LEFTCTRL, 1),
            desktop.physical_event(KEY_A, 1),
            desktop.physical_event(KEY_A, 0),
            desktop.physical_event(KEY_LEFTCTRL, 0),
        ]
        daemon.process_events(evs)
        self.assertEqual(
            desktop.shortcuts_seen,
            [(frozenset({KEY_LEFTCTRL}), False, "a", "us")],
        )
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop._uinput_held, set())
        # Immediately typing 2-char Hebrew ('ני') must stay in Hebrew!
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("ני", "il"), trailing_space=False))
        self.assertEqual(desktop.text, "ני")
        self.assertEqual(desktop.layout, "il")

        # Holding Ctrl for Ctrl+A followed by Ctrl+X (chord prefix) must NOT restore Hebrew
        desktop2, daemon2 = self._make_daemon("il")
        evs2 = [
            desktop2.physical_event(KEY_LEFTCTRL, 1),
            desktop2.physical_event(KEY_A, 1),
            desktop2.physical_event(KEY_A, 0),
            desktop2.physical_event(KEY_X, 1),
            desktop2.physical_event(KEY_X, 0),
            desktop2.physical_event(KEY_LEFTCTRL, 0),
        ]
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.layout, "us")
        self.assertEqual(desktop2._uinput_held, set())

    def test_non_letter_and_super_and_altgr_shortcuts_do_not_switch(self) -> None:
        """Super+x, Ctrl+Left, Ctrl+Backspace, Ctrl+0, AltGr+4 must stay in Hebrew."""
        desktop, daemon = self._make_daemon("il")
        combos = [
            (KEY_LEFTMETA, KEY_X),
            (KEY_LEFTCTRL, KEY_LEFT),
            (KEY_LEFTCTRL, KEY_BACKSPACE),
            (KEY_LEFTCTRL, KEY_0),
            (KEY_RIGHTALT, KEY_4),
        ]
        for mod, key in combos:
            daemon.process_events([
                desktop.physical_event(mod, 1),
                desktop.physical_event(key, 1),
                desktop.physical_event(key, 0),
                desktop.physical_event(mod, 0),
            ])
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.switch_calls, 0)
        self.assertEqual(desktop._uinput_held, set())

    def test_paused_daemon_does_not_switch_on_shortcut(self) -> None:
        desktop, daemon = self._make_daemon("il")
        daemon.enabled = False
        daemon.process_events([
            desktop.physical_event(KEY_LEFTCTRL, 1),
            desktop.physical_event(KEY_X, 1),
            desktop.physical_event(KEY_X, 0),
            desktop.physical_event(KEY_LEFTCTRL, 0),
        ])
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.switch_calls, 0)

    def test_mid_word_switches_kamuvan_and_thanks_without_space(self) -> None:
        """Typing 'כמובן' ('fnuci') or 'thanks' ('אישמלד') must switch LIVE mid-word
        so the corrected word is already on screen BEFORE pressing Space or Enter."""
        desktop, daemon = self._make_daemon("us")
        evs = _tap_keystrokes(desktop, string_to_keystrokes("כמובן", "il"), trailing_space=False)
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "כמובן")
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.switch_calls, 1)

        # Pressing Space afterwards keeps it cleanly without double-switching
        daemon.process_events([
            desktop.physical_event(KEY_SPACE, 1),
            desktop.physical_event(KEY_SPACE, 0),
        ])
        self.assertEqual(desktop.text, "כמובן ")
        self.assertEqual(desktop.switch_calls, 1)

        # Now type 'thanks' while in Hebrew ('אישמלד') without Space!
        desktop2, daemon2 = self._make_daemon("il")
        evs2 = _tap_keystrokes(desktop2, string_to_keystrokes("thanks", "us"), trailing_space=False)
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "thanks")
        self.assertEqual(desktop2.layout, "us")
        self.assertEqual(desktop2.switch_calls, 1)

        # Typing 3-char 'bob' while in Hebrew ('נםנ') must switch live immediately without Space!
        desktop3, daemon3 = self._make_daemon("il")
        evs3 = _tap_keystrokes(desktop3, string_to_keystrokes("bob", "us"), trailing_space=False)
        daemon3.process_events(evs3)
        self.assertEqual(desktop3.text, "bob")
        self.assertEqual(desktop3.layout, "us")
        self.assertEqual(desktop3.switch_calls, 1)

        # Continuing to type ('by') extends cleanly without double-switching
        evs3_more = _tap_keystrokes(desktop3, string_to_keystrokes("by", "us"), trailing_space=True)
        daemon3.process_events(evs3_more)
        self.assertEqual(desktop3.text, "bobby ")
        self.assertEqual(desktop3.layout, "us")
        self.assertEqual(desktop3.switch_calls, 1)

        # Also works immediately mid-sentence right after Hebrew context
        desktop4, daemon4 = self._make_daemon("il")
        evs4 = _tap_keystrokes(desktop4, string_to_keystrokes("שלום", "il"), trailing_space=True)
        evs4 += _tap_keystrokes(desktop4, string_to_keystrokes("bob", "us"), trailing_space=False)
        daemon4.process_events(evs4)
        self.assertEqual(desktop4.text, "שלום bob")
        self.assertEqual(desktop4.layout, "us")
        self.assertEqual(desktop4.switch_calls, 1)

    def test_mid_word_switches_at_grok_even_after_hebrew(self) -> None:
        """Typing '@ערםל' (even mid-sentence after Hebrew) must switch live to '@grok'."""
        desktop, daemon = self._make_daemon("il")
        evs = _tap_keystrokes(desktop, string_to_keystrokes("היי", "il"), trailing_space=True)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("@grok", "us"), trailing_space=False)
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "היי @grok")
        self.assertEqual(desktop.layout, "us")
        self.assertEqual(desktop.switch_calls, 1)

    def test_mid_word_back_corrects_fi_kdnrh_before_space(self) -> None:
        """Typing 'fi kdnrh' without Space/Enter must back-correct 'fi' -> 'כן' live
        when 'kdnr' triggers mid-word, finishing as 'כן לגמרי'."""
        desktop, daemon = self._make_daemon("us")
        evs = _tap_keystrokes(desktop, string_to_keystrokes("כן", "il"), trailing_space=True)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("לגמרי", "il"), trailing_space=False)
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "כן לגמרי")
        self.assertEqual(desktop.layout, "il")
        self.assertEqual(desktop.switch_calls, 1)

    def test_hebrew_proclitic_hyphen_keeps_prefix_for_english_word(self) -> None:
        """'הדבר המוזר הוא ש-' + 'worker' (typed while still in Hebrew) + ' יכול '
        must produce 'הדבר המוזר הוא ש-worker יכול ' (NOT 'a-worker'!)."""
        desktop, daemon = self._make_daemon("il")
        evs: List[RawKeyEvent] = []
        for w in ["הדבר", "המוזר", "הוא"]:
            evs.extend(_tap_keystrokes(desktop, string_to_keystrokes(w, "il"), trailing_space=True))
        # Type 'ש-' in Hebrew, then 'worker ' (still physically in Hebrew), then 'יכול ' (in US)
        evs.extend(_tap_keystrokes(desktop, string_to_keystrokes("ש-", "il"), trailing_space=False))
        evs.extend(_tap_keystrokes(desktop, string_to_keystrokes("worker", "us"), trailing_space=True))
        evs.extend(_tap_keystrokes(desktop, string_to_keystrokes("יכול", "il"), trailing_space=True))
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "הדבר המוזר הוא ש-worker יכול ")
        self.assertEqual(desktop.layout, "il")

    def test_minor_typo_correction_and_opt_out(self) -> None:
        """Default minor_typo_correction=True fixes 'swtich ', 'helllo ', 'uninstal ';
        setting minor_typo_correction=False disables it completely."""
        desktop, daemon = self._make_daemon("us")
        for w in ["swtich", "helllo", "uninstal", "fierst", "creat", "ebias"]:
            daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop.text, "switch hello uninstall first create bias ")
        self.assertEqual(desktop.layout, "us")

        # Opt out via controller method (same as taskbar menu)
        daemon.set_minor_typo_correction(False)
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop.text, "switch hello uninstall first create bias swtich ")

    def test_customizable_keyboard_toggle_hotkeys(self) -> None:
        """User can customize the keyboard-only toggle key (e.g. double Left Shift,
        double Right Ctrl, Scroll Lock, Pause, or Disabled)."""
        desktop, daemon = self._make_daemon("us")
        daemon.set_toggle_hotkey("double_lshift")
        # Right Shift no longer toggles
        for _ in range(2):
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTSHIFT, 1),
                desktop.physical_event(KEY_RIGHTSHIFT, 0),
            ])
        self.assertTrue(daemon.enabled)
        # Double-tap Left Shift toggles OFF
        for _ in range(2):
            daemon.process_events([
                desktop.physical_event(KEY_LEFTSHIFT, 1),
                desktop.physical_event(KEY_LEFTSHIFT, 0),
            ])
        self.assertFalse(daemon.enabled)

        # Single-key Scroll Lock toggles back ON
        daemon.set_toggle_hotkey("scrolllock")
        daemon.process_events([
            desktop.physical_event(KEY_SCROLLLOCK, 1),
            desktop.physical_event(KEY_SCROLLLOCK, 0),
        ])
        self.assertTrue(daemon.enabled)

        # Single-key Pause toggles OFF
        daemon.set_toggle_hotkey("pause")
        daemon.process_events([
            desktop.physical_event(KEY_PAUSE, 1),
            desktop.physical_event(KEY_PAUSE, 0),
        ])
        self.assertFalse(daemon.enabled)

        # Double-tap Right Ctrl toggles back ON
        daemon.set_toggle_hotkey("double_rctrl")
        for _ in range(2):
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTCTRL, 1),
                desktop.physical_event(KEY_RIGHTCTRL, 0),
            ])
        self.assertTrue(daemon.enabled)

        # Disabled ('none'): neither Shift nor Scroll Lock toggles
        daemon.set_toggle_hotkey("none")
        for _ in range(2):
            daemon.process_events([
                desktop.physical_event(KEY_RIGHTSHIFT, 1),
                desktop.physical_event(KEY_RIGHTSHIFT, 0),
            ])
        self.assertTrue(daemon.enabled)

    def test_hebrew_comma_after_english_word_in_hebrew_sentence(self) -> None:
        """Hebrew -> English word -> Hebrew comma key (KEY_APOSTROPHE = ',' in IL, ''' in US)
        -> Space / Hebrew must fix trailing apostrophe to ',' in both auto-switch and manual Super+Space flows."""
        # Flow A: no manual switch ('אני עובד על worker' + KEY_APOSTROPHE + Space + 'יכול ')
        desktop, daemon = self._make_daemon("il")
        evs: List[RawKeyEvent] = []
        for w in ["אני", "עובד", "על"]:
            evs.extend(_tap_keystrokes(desktop, string_to_keystrokes(w, "il"), trailing_space=True))
        evs.extend(_tap_keystrokes(desktop, string_to_keystrokes("worker", "us"), trailing_space=False))
        evs.extend([desktop.physical_event(KEY_APOSTROPHE, 1), desktop.physical_event(KEY_APOSTROPHE, 0)])
        evs.extend([desktop.physical_event(KEY_SPACE, 1), desktop.physical_event(KEY_SPACE, 0)])
        evs.extend(_tap_keystrokes(desktop, string_to_keystrokes("יכול", "il"), trailing_space=True))
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "אני עובד על worker, יכול ")
        self.assertEqual(desktop.layout, "il")

        # Flow B: Hebrew -> English word -> KEY_APOSTROPHE -> manual Super+Space -> Space -> Hebrew
        desktop2, daemon2 = self._make_daemon("il")
        evs2: List[RawKeyEvent] = []
        for w in ["אני", "עובד", "על"]:
            evs2.extend(_tap_keystrokes(desktop2, string_to_keystrokes(w, "il"), trailing_space=True))
        evs2.extend(_tap_keystrokes(desktop2, string_to_keystrokes("worker", "us"), trailing_space=False))
        evs2.extend([desktop2.physical_event(KEY_APOSTROPHE, 1), desktop2.physical_event(KEY_APOSTROPHE, 0)])
        # User manually hits Super+Space to switch back to Hebrew
        evs2.extend([
            desktop2.physical_event(KEY_LEFTMETA, 1),
            desktop2.physical_event(KEY_SPACE, 1),
            desktop2.physical_event(KEY_SPACE, 0),
            desktop2.physical_event(KEY_LEFTMETA, 0),
        ])
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "אני עובד על worker,")

        # Flow C: safety — single-quoted strings ('hello world'), possessives (users'), gerunds (goin') stay untouched!
        desktop3, daemon3 = self._make_daemon("il")
        evs3 = _tap_keystrokes(desktop3, string_to_keystrokes("שלום", "il"), trailing_space=True)
        evs3 += _tap_keystrokes(desktop3, string_to_keystrokes("'hello", "us"), trailing_space=True)
        evs3 += _tap_keystrokes(desktop3, string_to_keystrokes("world'", "us"), trailing_space=True)
        evs3 += _tap_keystrokes(desktop3, string_to_keystrokes("users'", "us"), trailing_space=True)
        daemon3.process_events(evs3)
        self.assertEqual(desktop3.text, "שלום 'hello world' users' ")

    def test_slash_command_in_hebrew_switches_live_and_on_enter(self) -> None:
        """Typing `/new` while stuck in Hebrew (`.מק'`) must switch live mid-word to `/new`
        before Enter, and also work right after Hebrew context."""
        desktop, daemon = self._make_daemon("il")
        evs = _tap_keystrokes(desktop, string_to_keystrokes("/new", "us"), trailing_space=False)
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "/new")
        self.assertEqual(desktop.layout, "us")

        # Pressing Enter submits `/new\n` cleanly
        daemon.process_events([
            desktop.physical_event(KEY_ENTER, 1),
            desktop.physical_event(KEY_ENTER, 0),
        ])
        self.assertEqual(desktop.text, "/new\n")

        # Also works mid-sentence right after Hebrew words
        desktop2, daemon2 = self._make_daemon("il")
        evs2 = _tap_keystrokes(desktop2, string_to_keystrokes("תריץ", "il"), trailing_space=True)
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("/help", "us"), trailing_space=True)
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "תריץ /help ")
        self.assertEqual(desktop2.layout, "us")

        # Slash commands whose Hebrew core is a real Hebrew word (`.נוע` -> `/bug`) switch live too
        desktop3, daemon3 = self._make_daemon("il")
        daemon3.process_events(_tap_keystrokes(desktop3, string_to_keystrokes("/bug", "us"), trailing_space=False))
        self.assertEqual(desktop3.text, "/bug")
        self.assertEqual(desktop3.layout, "us")

        # Colon emoji shortcodes typed in Hebrew (`:עןעעךק` -> `:giggle`) switch live mid-word too
        desktop4, daemon4 = self._make_daemon("il")
        daemon4.process_events(_tap_keystrokes(desktop4, string_to_keystrokes(":giggle", "us"), trailing_space=False))
        self.assertEqual(desktop4.text, ":giggle")
        self.assertEqual(desktop4.layout, "us")

    def test_contraction_typos_select_all_backspace_and_typo_over_obscure_switch(self) -> None:
        """1) Ctrl+A + Backspace must NOT poison the first word ('somehwere' -> 'somewhere').
        2) Contraction typos like \"shouln'dt\" -> \"shouldn't\" must be fixed in-layout.
        3) High-confidence English 1-swap typos ('abck' -> 'back', 'thsi' -> 'this') must not
           accidentally switch to rare Hebrew words ('שנבל', 'אידן'), while common Hebrew words
           ('tunr' -> 'אומר', 'fnu' -> 'כמו') still switch normally."""
        desktop, daemon = self._make_daemon("us")
        desktop.text = "old draft"
        # Ctrl+A then Backspace clears the field cleanly
        daemon.process_events([
            desktop.physical_event(KEY_LEFTCTRL, 1),
            desktop.physical_event(KEY_A, 1),
            desktop.physical_event(KEY_A, 0),
            desktop.physical_event(KEY_LEFTCTRL, 0),
            desktop.physical_event(KEY_BACKSPACE, 1),
            desktop.physical_event(KEY_BACKSPACE, 0),
        ])
        desktop.text = ""
        for w in ["somehwere", "we", "need", "to", "say", "-", "you", "shouln'dt", "install", "assistnat"]:
            daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop.text, "somewhere we need to say - you shouldn't install assistant ")
        self.assertEqual(desktop.layout, "us")

        # 'abck' and 'thsi' must fix to 'back' / 'this' instead of switching to rare Hebrew
        desktop2, daemon2 = self._make_daemon("us")
        for w in ["go", "abck", "to", "thsi"]:
            daemon2.process_events(_tap_keystrokes(desktop2, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop2.text, "go back to this ")
        self.assertEqual(desktop2.layout, "us")

        # Common Hebrew words typed in US ('tunr' -> 'אומר', 'fnu' -> 'כמו') must STILL switch!
        desktop3, daemon3 = self._make_daemon("us")
        for w in ["אומר", "כמו"]:
            daemon3.process_events(_tap_keystrokes(desktop3, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(desktop3.text, "אומר כמו ")
        self.assertEqual(desktop3.layout, "il")

    def test_joint_sequence_switch_filename_2edit_contraction_and_alt_enter(self) -> None:
        """End-to-end tests for:
        1) Joint multi-word sequence switch ('guss purr ' -> 'עודד פורר ', 'nh pv ' -> 'מי פה ').
        2) Ctrl+L + Backspace + live mid-word switch ('tfkx euabhr' -> 'אכלס קושניר').
        3) Contraction fat-finger insertion, dotted filename typo, and 2-edit long-word typo.
        4) Alt+Enter newline trigger fixing trailing word ('senstence:' -> 'sentence:')."""
        # 1) Joint multi-word sequence switch
        desktop, daemon = self._make_daemon("us")
        for w in ["guss", "purr"]:
            daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop.text, "עודד פורר ")
        self.assertEqual(desktop.layout, "il")

        # 2) Ctrl+L + Backspace + live 'tfkx euabhr' without trailing Space
        desktop2, daemon2 = self._make_daemon("us")
        evs2 = [
            desktop2.physical_event(KEY_LEFTCTRL, 1),
            desktop2.physical_event(KEY_L, 1),
            desktop2.physical_event(KEY_L, 0),
            desktop2.physical_event(KEY_LEFTCTRL, 0),
            desktop2.physical_event(KEY_BACKSPACE, 1),
            desktop2.physical_event(KEY_BACKSPACE, 0),
        ]
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("tfkx", "us"), trailing_space=True)
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("euabhr", "us"), trailing_space=False)
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "אכלס קושניר")
        self.assertEqual(desktop2.layout, "il")

        # 3) Contraction fat-finger + dotted filename + 2-edit long word + 7-char insertion + missing-space split
        desktop3, daemon3 = self._make_daemon("us")
        for w in "autoswitch dfidn't fix agetns.md or cnetralie".split():
            daemon3.process_events(_tap_keystrokes(desktop3, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop3.text, "autoswitch didn't fix agents.md or centralize ")
        self.assertEqual(desktop3.layout, "us")

        desktop3b, daemon3b = self._make_daemon("us")
        for w in "when done make an outreach to users about thisnew feature on giuthub".split():
            daemon3b.process_events(_tap_keystrokes(desktop3b, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(
            desktop3b.text,
            "when done make an outreach to users about this new feature on github ",
        )
        self.assertEqual(desktop3b.layout, "us")

        # 3c) Hebrew long insertion fix ('איחנטרקציה' -> 'אינטרקציה') and zero overcorrection on 'הוטרגת'
        desktop3c, daemon3c = self._make_daemon("il")
        for w in "אני אגיד עוד משהו שכל איחנטרקציה היום הוטרגת ככבר".split():
            daemon3c.process_events(_tap_keystrokes(desktop3c, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(
            desktop3c.text,
            "אני אגיד עוד משהו שכל אינטרקציה היום הוטרגת כבר ",
        )
        self.assertEqual(desktop3c.layout, "il")

        # 3d) Shifted double-consonant ('dillema' -> 'dilemma') + adverb split+spelling ('reallyknowledgable' -> 'really knowledgeable')
        desktop3d, daemon3d = self._make_daemon("us")
        for w in "if there is a dillema explain to me what tit is, otherwise i'm not reallyknowledgable about this am i".split():
            daemon3d.process_events(_tap_keystrokes(desktop3d, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(
            desktop3d.text,
            "if there is a dilemma explain to me what tit is, otherwise i'm not really knowledgeable about this am i ",
        )
        self.assertEqual(desktop3d.layout, "us")

        # 3e) Shift rollover ('correcT:' -> 'correct:', 'THis' -> 'This', 'hellO!' -> 'hello!', 'reallY?' -> 'really?')
        #     + anchored 2-edit ('maintentce' -> 'maintenance') while keeping 'prompt2bot' and 'ui' untouched
        desktop3e, daemon3e = self._make_daemon("us")
        for w in "did not correcT: prompt2bot ui maintentce THis".split():
            daemon3e.process_events(_tap_keystrokes(desktop3e, string_to_keystrokes(w, "us"), trailing_space=True))
        daemon3e.process_events(_tap_keystrokes(desktop3e, string_to_keystrokes("reallY?", "us"), trailing_space=False))
        daemon3e.process_events(self._type_spaces(desktop3e, 1))
        daemon3e.process_events(_tap_keystrokes(desktop3e, string_to_keystrokes("hellO!", "us"), trailing_space=False))
        self.assertEqual(
            desktop3e.text,
            "did not correct: prompt2bot ui maintenance This really? hello!",
        )
        self.assertEqual(desktop3e.layout, "us")

        # 3f) Trailing-apostrophe contraction typo ("tis'" -> "it's") works in prose,
        #     while closing a single-quoted span ("'hello dont'") stays untouched
        desktop3f, daemon3f = self._make_daemon("us")
        for w in "let's see how well tis' doing 'say dont'".split():
            daemon3f.process_events(_tap_keystrokes(desktop3f, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(
            desktop3f.text,
            "let's see how well it's doing 'say dont' ",
        )
        self.assertEqual(desktop3f.layout, "us")

        # 3g) Leading adj-key insertion ('sexpected.', 'tfast'), pure 2-omit ('sentec:'),
        #     spaced contractions ('can t'), high-conf space-shift ('didn ot'), 5-char 'theis',
        #     and Hebrew non-sofit swap ('אינ' -> 'אני')
        desktop3g, daemon3g = self._make_daemon("us")
        for w in "scroll as sexpected. didn ot correct this sentec: in theis message i can t type as tfast".split():
            daemon3g.process_events(_tap_keystrokes(desktop3g, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(
            desktop3g.text,
            "scroll as expected. did not correct this sentence: in this message i can't type as fast ",
        )
        self.assertEqual(desktop3g.layout, "us")

        desktop3h, daemon3h = self._make_daemon("il")
        for w in "אינ אוכל בשעות קבועות".split():
            daemon3h.process_events(_tap_keystrokes(desktop3h, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(desktop3h.text, "אני אוכל בשעות קבועות ")
        self.assertEqual(desktop3h.layout, "il")

        # 3i) Contextual disambiguation (lookbehind & lookahead), internal '[' fat-finger ('p[olymarket'),
        #     split+typo ('thesntence'), and 'eright?'
        desktop3i, daemon3i = self._make_daemon("us")
        for w in "i thnk p[olymarket is great in the beginning onf thesntence thnk you amd the fadt it fadt as".split():
            daemon3i.process_events(_tap_keystrokes(desktop3i, string_to_keystrokes(w, "us"), trailing_space=True))
        daemon3i.process_events(_tap_keystrokes(desktop3i, string_to_keystrokes("eright?", "us"), trailing_space=False))
        self.assertEqual(
            desktop3i.text,
            "i think polymarket is great in the beginning of the sentence thank you and the fact it fast as right?",
        )
        self.assertEqual(desktop3i.layout, "us")

        # 3j) 4-word ambiguous wrong-layout prefix back-correction ('so i do to think' typed in Hebrew)
        desktop3j, daemon3j = self._make_daemon("il")
        for w in ["so", "i", "do", "to", "think"]:
            daemon3j.process_events(_tap_keystrokes(desktop3j, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop3j.text, "so i do to think ")
        self.assertEqual(desktop3j.layout, "us")

        # 3k) 'thse suers' -> 'these users' in full prose sentence
        desktop3k, daemon3k = self._make_daemon("us")
        for w in "i'm seeing some motion last few days, investigate how we got it and if thse suers are actually paying".split():
            daemon3k.process_events(_tap_keystrokes(desktop3k, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(
            desktop3k.text,
            "i'm seeing some motion last few days, investigate how we got it and if these users are actually paying ",
        )
        self.assertEqual(desktop3k.layout, "us")

        # 4) Alt+Enter fixes 'senstence:' cleanly and preserves Alt+Enter shortcut with zero stuck keys
        desktop4, daemon4 = self._make_daemon("us")
        evs4 = _tap_keystrokes(desktop4, string_to_keystrokes("senstence:", "us"), trailing_space=False)
        evs4 += [
            desktop4.physical_event(KEY_LEFTALT, 1),
            desktop4.physical_event(KEY_ENTER, 1),
            desktop4.physical_event(KEY_ENTER, 0),
            desktop4.physical_event(KEY_LEFTALT, 0),
        ]
        daemon4.process_events(evs4)
        self.assertEqual(desktop4.text, "sentence:")
        self.assertEqual(desktop4._uinput_held, set())
        self.assertEqual(desktop4.shortcuts_seen, [(frozenset({KEY_LEFTALT}), False, str(KEY_ENTER), "us")])

    def _type_spaces(self, desktop: SimulatedPassthroughDesktop, count: int) -> List[RawKeyEvent]:
        evs: List[RawKeyEvent] = []
        for _ in range(count):
            evs.append(desktop.physical_event(KEY_SPACE, 1))
            evs.append(desktop.physical_event(KEY_SPACE, 0))
        return evs

    def test_accidental_double_space_prose_hebrew_and_chains(self) -> None:
        """Pass-through mode collapses accidental double spaces in English, Hebrew, after '!',
        with Shift capitalization, after switches/typos, and preserves back-correction,
        joint sequence detection, space-shift typos, rollover, and manual Backspace."""
        # 1) English prose, capitalized next word, after '!', and single-letter word
        desktop, daemon = self._make_daemon("us")
        evs: List[RawKeyEvent] = []
        evs += _tap_keystrokes(desktop, string_to_keystrokes("hello", "us"), trailing_space=True)
        evs += self._type_spaces(desktop, 1)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("world.", "us"), trailing_space=True)
        evs += self._type_spaces(desktop, 1)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("Hello!", "us"), trailing_space=False)
        evs += self._type_spaces(desktop, 2)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("I", "us"), trailing_space=True)
        evs += self._type_spaces(desktop, 1)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("think", "us"), trailing_space=True)
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "hello world. Hello! I think ")
        self.assertEqual(desktop._uinput_held, set())

        # 2) Hebrew prose (including 'ת' on KEY_COMMA) and bilingual 'שלום  world' (KEY_W)
        desktop2, daemon2 = self._make_daemon("il")
        evs2: List[RawKeyEvent] = []
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("שלום", "il"), trailing_space=True)
        evs2 += self._type_spaces(desktop2, 1)
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("תודה", "il"), trailing_space=True)
        evs2 += self._type_spaces(desktop2, 1)
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("world", "us"), trailing_space=True)
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "שלום תודה world ")
        self.assertEqual(desktop2.layout, "us")
        self.assertEqual(desktop2._uinput_held, set())

        # 3) Right after auto-switch ('akuo  guko ') and typo fix ('swtich  now ')
        desktop3, daemon3 = self._make_daemon("us")
        evs3: List[RawKeyEvent] = []
        evs3 += _tap_keystrokes(desktop3, string_to_keystrokes("שלום", "il"), trailing_space=True)
        evs3 += self._type_spaces(desktop3, 1)
        evs3 += _tap_keystrokes(desktop3, string_to_keystrokes("עולם", "il"), trailing_space=True)
        daemon3.process_events(evs3)
        self.assertEqual(desktop3.text, "שלום עולם ")
        self.assertEqual(desktop3.layout, "il")

        desktop4, daemon4 = self._make_daemon("us")
        evs4: List[RawKeyEvent] = []
        evs4 += _tap_keystrokes(desktop4, string_to_keystrokes("swtich", "us"), trailing_space=True)
        evs4 += self._type_spaces(desktop4, 1)
        evs4 += _tap_keystrokes(desktop4, string_to_keystrokes("now", "us"), trailing_space=True)
        daemon4.process_events(evs4)
        self.assertEqual(desktop4.text, "switch now ")

        # 4) Back-correction ('fi  kdnrh '), joint sequence ('guss  purr '), and space-shift ('creat  ebias ')
        for start_lay, w1, l1, w2, l2, expected, exp_lay in [
            ("us", "כן", "il", "לגמרי", "il", "כן לגמרי ", "il"),
            ("us", "guss", "us", "purr", "us", "עודד פורר ", "il"),
            ("us", "creat", "us", "ebias", "us", "create bias ", "us"),
        ]:
            d_c, dm_c = self._make_daemon(start_lay)
            ev_c: List[RawKeyEvent] = []
            ev_c += _tap_keystrokes(d_c, string_to_keystrokes(w1, l1), trailing_space=True)
            ev_c += self._type_spaces(d_c, 1)
            ev_c += _tap_keystrokes(d_c, string_to_keystrokes(w2, l2), trailing_space=True)
            dm_c.process_events(ev_c)
            self.assertEqual(d_c.text, expected)
            self.assertEqual(d_c.layout, exp_lay)
            self.assertEqual(d_c._uinput_held, set())

        # 5) 200 WPM rollover: Space #2 still held when next letter 'w' is pressed
        desktop5, daemon5 = self._make_daemon("us")
        w_keys = string_to_keystrokes("world", "us")
        evs5 = _tap_keystrokes(desktop5, string_to_keystrokes("hello", "us"), trailing_space=True)
        evs5 += [
            desktop5.physical_event(KEY_SPACE, 1),   # Space #2 down
            desktop5.physical_event(w_keys[0].code, 1),  # 'w' down while Space #2 STILL held
            desktop5.physical_event(KEY_SPACE, 0),   # Space #2 up
            desktop5.physical_event(w_keys[0].code, 0),
        ]
        evs5 += _tap_keystrokes(desktop5, w_keys[1:], trailing_space=True)
        daemon5.process_events(evs5)
        self.assertEqual(desktop5.text, "hello world ")
        self.assertEqual(desktop5._uinput_held, set())

        # 6) Manual Backspace right after double space deletes only the 2nd space, keeping chain in sync
        desktop6, daemon6 = self._make_daemon("us")
        evs6 = _tap_keystrokes(desktop6, string_to_keystrokes("כן", "il"), trailing_space=True)
        evs6 += self._type_spaces(desktop6, 1)  # 'fi  '
        evs6 += [desktop6.physical_event(KEY_BACKSPACE, 1), desktop6.physical_event(KEY_BACKSPACE, 0)]  # 'fi '
        evs6 += _tap_keystrokes(desktop6, string_to_keystrokes("לגמרי", "il"), trailing_space=True)
        daemon6.process_events(evs6)
        self.assertEqual(desktop6.text, "כן לגמרי ")

        # Two Backspaces after 'hello  ' delete both spaces and let user edit 'hello'
        desktop7, daemon7 = self._make_daemon("us")
        evs7 = _tap_keystrokes(desktop7, string_to_keystrokes("hello", "us"), trailing_space=True)
        evs7 += self._type_spaces(desktop7, 1)  # 'hello  '
        for _ in range(3):  # delete 2nd space, 1st space, and 'o' -> 'hell'
            evs7 += [desktop7.physical_event(KEY_BACKSPACE, 1), desktop7.physical_event(KEY_BACKSPACE, 0)]
        evs7 += _tap_keystrokes(desktop7, string_to_keystrokes("p", "us"), trailing_space=True)
        daemon7.process_events(evs7)
        self.assertEqual(desktop7.text, "help ")

    def test_intentional_multi_space_code_indentation_and_opt_out_preserved(self) -> None:
        """Never alter leading indentation, 3+ spaces, PEP8 '# comment', aligned operators/numbers/comments,
        list/table markers ('-  item', '1.  item', '|  cell'), Markdown '  \\n', held Space repeat,
        stale pauses (>10s), CapsLock, or when minor_typo_correction=False."""
        # 1) Leading indentation + PEP8 2-space inline comment + 3-space alignment + Markdown '  \n'
        desktop, daemon = self._make_daemon("us")
        evs: List[RawKeyEvent] = []
        evs += self._type_spaces(desktop, 4)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("x", "us"), trailing_space=True)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("=", "us"), trailing_space=True)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("1", "us"), trailing_space=True)
        evs += self._type_spaces(desktop, 1)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("#", "us"), trailing_space=True)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("note", "us"), trailing_space=False)
        evs += self._type_spaces(desktop, 2)
        evs += [desktop.physical_event(KEY_ENTER, 1), desktop.physical_event(KEY_ENTER, 0)]
        evs += _tap_keystrokes(desktop, string_to_keystrokes("foo", "us"), trailing_space=False)
        evs += self._type_spaces(desktop, 3)
        evs += _tap_keystrokes(desktop, string_to_keystrokes("bar", "us"), trailing_space=True)
        daemon.process_events(evs)
        self.assertEqual(desktop.text, "    x = 1  # note  \nfoo   bar ")

        # 2) Aligned operators/numbers/comments and non-letter markers ('-  item', '1.  item', '|  cell')
        for first, second, expected in [
            ("foo", "=", "foo  = "),
            ("col", "42", "col  42 "),
            ("foo", "//", "foo  // "),
            ("-", "item", "-  item "),
            ("1.", "item", "1.  item "),
            ("|", "cell", "|  cell "),
        ]:
            d_s, dm_s = self._make_daemon("us")
            ev_s = _tap_keystrokes(d_s, string_to_keystrokes(first, "us"), trailing_space=True)
            ev_s += self._type_spaces(d_s, 1)
            ev_s += _tap_keystrokes(d_s, string_to_keystrokes(second, "us"), trailing_space=True)
            dm_s.process_events(ev_s)
            self.assertEqual(d_s.text, expected, f"Unexpected collapse on {first!r}  {second!r}")

        # 3) Held Space repeat (val == 2) cancels double-space tracking
        desktop2, daemon2 = self._make_daemon("us")
        evs2 = _tap_keystrokes(desktop2, string_to_keystrokes("hello", "us"), trailing_space=True)
        evs2 += [
            desktop2.physical_event(KEY_SPACE, 1),
            desktop2.physical_event(KEY_SPACE, 2),
            desktop2.physical_event(KEY_SPACE, 0),
        ]
        evs2 += _tap_keystrokes(desktop2, string_to_keystrokes("world", "us"), trailing_space=True)
        daemon2.process_events(evs2)
        self.assertEqual(desktop2.text, "hello  world ")

        # 4) Opt-out (minor_typo_correction=False) disables double-space collapse
        desktop3, daemon3 = self._make_daemon("us")
        daemon3.set_minor_typo_correction(False)
        evs3 = _tap_keystrokes(desktop3, string_to_keystrokes("hello", "us"), trailing_space=True)
        evs3 += self._type_spaces(desktop3, 1)
        evs3 += _tap_keystrokes(desktop3, string_to_keystrokes("world", "us"), trailing_space=True)
        daemon3.process_events(evs3)
        self.assertEqual(desktop3.text, "hello  world ")

    def test_idle_pause_live_correction_and_safety(self) -> None:
        """After a brief ~350ms pause with no Space yet, pass-through mode fixes obvious
        already-passed typos ('toekn', 'sisue', "let;'s", 'a nother') and non-prefix wrong-layout
        words ('cuer' -> 'בוקר', 'גקנוע' -> 'debug'), while never touching valid prefixes,
        names ('valevs'), omissions ('recod', 'uninstal'), or active Backspace editing."""
        # 1) 'toekn' fixes on idle pause without Space, and typing 's ' afterward gives 'tokens '
        desktop, daemon = self._make_daemon("us")
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("toekn", "us"), trailing_space=False))
        self.assertEqual(desktop.text, "toekn")
        self.assertTrue(daemon._try_idle_correction(now=daemon._last_key_time + 0.40))
        self.assertEqual(desktop.text, "token")
        # Continuing the word with 's ' works seamlessly
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("s", "us"), trailing_space=True))
        self.assertEqual(desktop.text, "tokens ")

        # 2) More typos + accidental space split fixed on idle pause without waiting for Space
        for typed, expected in [
            ("sisue", "issue"),
            ("let;'s", "let's"),
            ("a nother", "another"),
            ("fo ryou", "for you"),
            ("t odo", "to do"),
        ]:
            d_i, dm_i = self._make_daemon("us")
            words = typed.split(" ")
            evs = []
            for idx, w in enumerate(words):
                evs += _tap_keystrokes(d_i, string_to_keystrokes(w, "us"), trailing_space=(idx < len(words) - 1))
            dm_i.process_events(evs)
            self.assertTrue(
                dm_i._try_idle_correction(now=dm_i._last_key_time + 0.40),
                f"Expected idle typo fix for {typed!r}",
            )
            self.assertEqual(d_i.text, expected)

        # 3) Non-prefix wrong-layout words switch on idle pause without Space ('cuer' -> 'בוקר', 'גקנוע' -> 'debug')
        d_he, dm_he = self._make_daemon("us")
        dm_he.process_events(_tap_keystrokes(d_he, string_to_keystrokes("בוקר", "il"), trailing_space=False))
        self.assertEqual(d_he.text, "cuer")
        self.assertTrue(dm_he._try_idle_correction(now=dm_he._last_key_time + 0.40))
        self.assertEqual(d_he.text, "בוקר")
        self.assertEqual(d_he.layout, "il")

        d_en, dm_en = self._make_daemon("il")
        dm_en.process_events(_tap_keystrokes(d_en, string_to_keystrokes("debug", "us"), trailing_space=False))
        self.assertTrue(dm_en._try_idle_correction(now=dm_en._last_key_time + 0.40))
        self.assertEqual(d_en.text, "debug")
        self.assertEqual(d_en.layout, "us")

        # 4) 'בבקשה' ('cceav') now switches LIVE mid-word without waiting for Space or idle!
        d_bb, dm_bb = self._make_daemon("us")
        dm_bb.process_events(_tap_keystrokes(d_bb, string_to_keystrokes("בבקשה", "il"), trailing_space=False))
        self.assertEqual(d_bb.text, "בבקשה")
        self.assertEqual(d_bb.layout, "il")

        # 5) Safety: must NOT fire on valid prefixes, names, omissions, or trailing double-letters
        for safe_prefix in ("valevs", "recod", "congressionall", "uninstal", "hel"):
            d_s, dm_s = self._make_daemon("us")
            dm_s.process_events(_tap_keystrokes(d_s, string_to_keystrokes(safe_prefix, "us"), trailing_space=False))
            self.assertFalse(
                dm_s._try_idle_correction(now=dm_s._last_key_time + 0.40),
                f"Unexpected idle correction on {safe_prefix!r}: got {d_s.text!r}",
            )
            self.assertEqual(d_s.text, safe_prefix)

        # 6) Safety: 'e,' and 'e.' during English editing must NEVER false-switch to 'קת'/'קץ'
        d_ed, dm_ed = self._make_daemon("us")
        evs_ed = _tap_keystrokes(d_ed, string_to_keystrokes("e,", "us"), trailing_space=True)
        evs_ed += _tap_keystrokes(d_ed, string_to_keystrokes("e.", "us"), trailing_space=True)
        dm_ed.process_events(evs_ed)
        self.assertEqual(d_ed.text, "e, e. ")
        self.assertEqual(d_ed.layout, "us")

        # 7) End-to-end regressions for captured reports ('wbeing', 'this way ou don't',
        #    'isntantdb otkens?', 'gh topklen is arleady given', 'only olately', 'lately, weh ave more',
        #    "waht's", 'make sopmoe noise', 'use my lknedin')
        for phrase, expected in [
            ("without wbeing annoying", "without being annoying "),
            ("this way ou don't have to", "this way you don't have to "),
            ("need isntantdb otkens?", "need instantdb tokens?"),
            ("gh topklen is arleady given", "gh token is already given "),
            ("added this metadata only olately", "added this metadata only lately "),
            ("lately, weh ave more", "lately, we have more "),
            ("waht's up", "what's up "),
            ("make sopmoe noise baout alice", "make some noise about alice "),
            ("use my lknedin", "use my linkedin "),
            ("secret encyption at rest", "secret encryption at rest "),
            ("don't havewebhook permissions?", "don't have webhook permissions?"),
            ("modals ar ea ppor expeirence on mobile", "modals are a poor experience on mobile "),
            ("i can delte thiss session?", "i can delete this session?"),
            ("shall we srtat now? wlka me htru", "shall we start now? walk me thru "),
            ("can you make sure all myt gh repos are green", "can you make sure all my gh repos are green "),
            ("yes plz. why doesn't it auto dupate", "yes plz. why doesn't it auto update "),
            ("no its for dekstop", "no its for desktop "),
            ("actually grab it from mty meail", "actually grab it from my email "),
            ("is gemiin down", "is gemini down "),
            ("i seea spike of 503", "i see a spike of 503 "),
            ("uri.valevski@gmial.com", "uri.valevski@gmail.com "),
            ("says withdrawas are paused", "says withdrawals are paused "),
            ("plz donj't update me per pr, just higlihgtes", "plz don't update me per pr, just highlights "),
            ("i'm an enterpuenrer", "i'm an entrepreneur "),
            ("i am basicall done", "i am basically done "),
            ("not showing me t he whole", "not showing me the whole "),
            ("switch the face for ascene", "switch the face for a scene "),
            ("m,ake pricing", "make pricing "),
            ("platform neverinnd", "platform nevermind "),
            ("give a constant mesage", "give a constant message "),
            ("si this relevant", "is this relevant "),
            ("ehre with this conveiton", "here with this convention "),
            ("head ci is jnot green", "head ci is not green "),
            ("qr code to sacn", "qr code to scan "),
            ("did we get opur tech", "did we get our tech "),
            ("move it to cluodfalre?", "move it to cloudflare?"),
            ("not really menaingulf", "not really meaningful "),
            ("conversations pass the fitler", "conversations pass the filter "),
            ("there woont be a vote", "there won't be a vote "),
            ("required for osomeone without", "required for someone without "),
            ("basicaly we want", "basically we want "),
            ("pc is sluggish, whyu", "pc is sluggish, why "),
            ("ah re this - cldouflare", "ah re this - cloudflare "),
            ("the swiope card should fit", "the swipe card should fit "),
            ("are you on dssktop", "are you on desktop "),
            ("expose the performers/vemuies", "expose the performers/venues "),
            ("as you se fit.", "as you see fit. "),
            ("what's our status/nexxt step", "what's our status/next step "),
            ("is it possible that suggggeestions", "is it possible that suggestions "),
            ("choices made by mistrake)", "choices made by mistake) "),
            ("no banner ont his", "no banner on this "),
            ("it should behave lke the other", "it should behave like the other "),
            ("it should behave liek the other", "it should behave like the other "),
            ("graphs are more succinet", "graphs are more succinct "),
            ("show me a visual exmplae", "show me a visual example "),
            ("it's imagef with agent fomo", "it's image with agent fomo "),
            ("i should esaiyl bebable to", "i should easily be able to "),
            ("it should detect this and heandle the move", "it should detect this and handle the move "),
            ("i don't understand how il'll get", "i don't understand how i'll get "),
            ("it wasn't clear it succeded", "it wasn't clear it succeeded "),
            ("notifications in tis flow", "notifications in this flow "),
            ("really easy t odo", "really easy to do "),
            ("eys", "yes "),
            ("linkedin didn't wrk", "linkedin didn't work "),
            ("but i ony have", "but i only have "),
            ("spybot and geting", "spybot and getting "),
            ("the sim is sitll active", "the sim is still active "),
            ("account disconnctes somehow", "account disconnects somehow "),
            ("just this accounts' vm", "just this account's vm "),
            ("just put my uisernmam,e", "just put my username "),
            ("in thje profile)", "in the profile) "),
            ("i thought on deksotp maybe", "i thought on desktop maybe "),
            ("i've laso made", "i've also made "),
            ("software-factorty landing page", "software-factory landing page "),
            ("might want to experiemmtn on this", "might want to experiment on this "),
            ("sundso good", "sounds good "),
            ("thanks for paying tattention.", "thanks for paying attention. "),
            ("and we'll tst.", "and we'll test. "),
            ("edit the document by tisrelf,", "edit the document by itself, "),
            ("and i shuld bne able to easily", "and i should be able to easily "),
            ("and ireversisble notice", "and irreversible notice "),
            ("version history the c ontext", "version history the context "),
            ("may iu change the main doc", "may i change the main doc "),
            ("correct stuff there if neded).", "correct stuff there if needed). "),
            ("claire can prpose edits,", "claire can propose edits, "),
            ("that won't be ture.", "that won't be true. "),
        ]:
            d_r, dm_r = self._make_daemon("us")
            words = phrase.split(" ")
            evs_r = []
            for idx, w in enumerate(words):
                evs_r += _tap_keystrokes(
                    d_r,
                    string_to_keystrokes(w, "us"),
                    trailing_space=(idx < len(words) - 1 or not w.endswith("?")),
                )
            dm_r.process_events(evs_r)
            self.assertEqual(d_r.text, expected)
            self.assertEqual(d_r._uinput_held, set())

        # Idle-pause live correction also handles these without waiting for Space
        # (including closed-punctuation omissions like 'corect)' -> 'correct)')
        for typed, expected in [
            ("wbeing", "being"),
            ("isntantdb", "instantdb"),
            ("topklen", "token"),
            ("olately", "lately"),
            ("waht's", "what's"),
            ("sopmoe", "some"),
            ("lknedin", "linkedin"),
            ("corect)", "correct)"),
            ("ppor", "poor"),
            ("dupate", "update"),
            ("dekstop", "desktop"),
            ("meail", "email"),
            ("uri.valevski@gmial.com", "uri.valevski@gmail.com"),
            ("higlihgtes", "highlights"),
            ("enterpuenrer", "entrepreneur"),
            ("jnot", "not"),
            ("sacn", "scan"),
            ("opur", "our"),
            ("jaavscirpt", "javascript"),
            ("fitler", "filter"),
            ("woont", "won't"),
            ("osomeone", "someone"),
            ("dssktop", "desktop"),
            ("status/nexxt", "status/next"),
            ("performers/vemuies", "performers/venues"),
            ("suggggeestions", "suggestions"),
            ("mistrake)", "mistake)"),
            ("exmplae", "example"),
            ("liek", "like"),
            ("heandle", "handle"),
            ("il'll", "i'll"),
            ("malfucntion", "malfunction"),
            ("uisernmam,e", "username"),
            ("sitll", "still"),
            ("thje", "the"),
            ("deksotp", "desktop"),
            ("laso", "also"),
            ("software-factorty", "software-factory"),
        ]:
            d_ir, dm_ir = self._make_daemon("us")
            dm_ir.process_events(_tap_keystrokes(d_ir, string_to_keystrokes(typed, "us"), trailing_space=False))
            self.assertTrue(
                dm_ir._try_idle_correction(now=dm_ir._last_key_time + 0.40),
                f"Expected idle correction for {typed!r}",
            )
            self.assertEqual(d_ir.text, expected)

        # Pausing on 'myt' (prefix of 'myth') must NOT fire idle correction before Space
        d_myt, dm_myt = self._make_daemon("us")
        dm_myt.process_events(_tap_keystrokes(d_myt, string_to_keystrokes("myt", "us"), trailing_space=False))
        self.assertFalse(dm_myt._try_idle_correction(now=dm_myt._last_key_time + 0.40))
        self.assertEqual(d_myt.text, "myt")

        # Kernel auto-repeat (val == 2) in pass-through mode must poison the current word so
        # autoswitch NEVER miscounts Backspaces and eats the preceding word ('that ' -> 'th').
        d_rep, dm_rep = self._make_daemon("us")
        evs_rep = []
        for w in ("is", "it", "possible", "that"):
            evs_rep += _tap_keystrokes(d_rep, string_to_keystrokes(w, "us"), trailing_space=True)
        for ch in "sug":
            ks_r = string_to_keystrokes(ch, "us")[0]
            evs_rep += [d_rep.physical_event(ks_r.code, 1), d_rep.physical_event(ks_r.code, 0)]
        ks_g = string_to_keystrokes("g", "us")[0]
        evs_rep += [
            d_rep.physical_event(ks_g.code, 1),
            d_rep.physical_event(ks_g.code, 2),
            d_rep.physical_event(ks_g.code, 2),
            d_rep.physical_event(ks_g.code, 0),
        ]
        for ch in "estions":
            ks_r = string_to_keystrokes(ch, "us")[0]
            evs_rep += [d_rep.physical_event(ks_r.code, 1), d_rep.physical_event(ks_r.code, 0)]
        evs_rep += [d_rep.physical_event(KEY_SPACE, 1), d_rep.physical_event(KEY_SPACE, 0)]
        # Next word after Space must recover and auto-fix normally
        evs_rep += _tap_keystrokes(d_rep, string_to_keystrokes("fitler", "us"), trailing_space=True)
        dm_rep.process_events(evs_rep)
        self.assertEqual(d_rep.text, "is it possible that suggestions filter ")
        self.assertEqual(d_rep.layout, "us")

        # Hebrew end-to-end: 'זה גם מתקןם' -> 'זה גם מתקן ', 'אני ראוה שהמצב' -> 'אני רואה שהמצב ',
        # 'ואין צוךר במאת<Enter>' -> 'ואין צורך באמת\n', 'במאת לא ' -> 'באמת לא ',
        # while 'במאת האחוזים ' stays untouched.
        d_he, dm_he = self._make_daemon("il")
        for w in ["זה", "גם", "מתקןם", "אני", "ראוה", "שהמצב", "שאת", "תכעסבי", "זיוןני", "מוח", "בהלחה"]:
            dm_he.process_events(_tap_keystrokes(d_he, string_to_keystrokes(w, "il"), trailing_space=True))
        self.assertEqual(d_he.text, "זה גם מתקן אני רואה שהמצב שאת תכעסי זיוני מוח בהצלחה ")
        self.assertEqual(d_he.layout, "il")

        d_bm, dm_bm = self._make_daemon("il")
        evs_bm = _tap_keystrokes(d_bm, string_to_keystrokes("ואין", "il"), trailing_space=True)
        evs_bm += _tap_keystrokes(d_bm, string_to_keystrokes("צוךר", "il"), trailing_space=True)
        evs_bm += _tap_keystrokes(d_bm, string_to_keystrokes("במאת", "il"), trailing_space=False)
        evs_bm += [d_bm.physical_event(KEY_ENTER, 1), d_bm.physical_event(KEY_ENTER, 0)]
        evs_bm += _tap_keystrokes(d_bm, string_to_keystrokes("במאת", "il"), trailing_space=True)
        evs_bm += _tap_keystrokes(d_bm, string_to_keystrokes("לא", "il"), trailing_space=True)
        evs_bm += _tap_keystrokes(d_bm, string_to_keystrokes("במאת", "il"), trailing_space=True)
        evs_bm += _tap_keystrokes(d_bm, string_to_keystrokes("האחוזים", "il"), trailing_space=True)
        dm_bm.process_events(evs_bm)
        self.assertEqual(d_bm.text, "ואין צורך באמת\nבאמת לא במאת האחוזים ")
        self.assertEqual(d_bm.layout, "il")

        # Wrong-layout + minor-typo prefix back-correction: 'חדוא אישא ' ('jsut that ') -> 'just that ',
        # while standalone 'חדוא ' (calculus) stays Hebrew and 'כמו אישא ' stays 'כמו that '.
        d_jt, dm_jt = self._make_daemon("il")
        dm_jt.process_events(
            _tap_keystrokes(d_jt, string_to_keystrokes("jsut", "us"), trailing_space=True)
            + _tap_keystrokes(d_jt, string_to_keystrokes("that", "us"), trailing_space=True)
        )
        self.assertEqual(d_jt.text, "just that ")
        self.assertEqual(d_jt.layout, "us")

        d_hd, dm_hd = self._make_daemon("il")
        dm_hd.process_events(
            _tap_keystrokes(d_hd, string_to_keystrokes("כמו", "il"), trailing_space=True)
            + _tap_keystrokes(d_hd, string_to_keystrokes("that", "us"), trailing_space=True)
        )
        self.assertEqual(d_hd.text, "כמו that ")
        self.assertEqual(d_hd.layout, "us")

        # Hebrew laughter 'jj tuehh' -> 'חח אוקיי' via mid-word back-correction, while standalone
        # 'jj ' stays 'jj ' (Jujutsu CLI / Vim) and emoji shortcodes (':shru<Enter>') never switch to ':דירו'.
        d_jj, dm_jj = self._make_daemon("us")
        dm_jj.process_events(
            _tap_keystrokes(d_jj, string_to_keystrokes("jj", "us"), trailing_space=True)
            + _tap_keystrokes(d_jj, string_to_keystrokes("tuehh", "us"), trailing_space=False)
        )
        self.assertEqual(d_jj.text, "חח אוקיי")
        self.assertEqual(d_jj.layout, "il")

        d_em, dm_em = self._make_daemon("us")
        evs_em = _tap_keystrokes(d_em, string_to_keystrokes("won't", "us"), trailing_space=True)
        evs_em += _tap_keystrokes(d_em, string_to_keystrokes(":shru", "us"), trailing_space=False)
        evs_em += [d_em.physical_event(KEY_ENTER, 1), d_em.physical_event(KEY_ENTER, 0)]
        dm_em.process_events(evs_em)
        self.assertEqual(d_em.text, "won't :shru\n")
        self.assertEqual(d_em.layout, "us")

        # Idle-pause final-2-char swap ('מה אתה רוהצ' -> 'מה אתה רוצה') & lookbehind context
        # ('מה את אוצה' -> 'מה את רוצה'), while deep word prefixes ('האתמ', 'מיינ', 'veyr', 'shti')
        # and short context prefixes ('i se', 'can ou') stay untouched on idle pause.
        d_rh, dm_rh = self._make_daemon("il")
        dm_rh.process_events(
            _tap_keystrokes(d_rh, string_to_keystrokes("מה", "il"), trailing_space=True)
            + _tap_keystrokes(d_rh, string_to_keystrokes("אתה", "il"), trailing_space=True)
            + _tap_keystrokes(d_rh, string_to_keystrokes("רוהצ", "il"), trailing_space=False)
        )
        self.assertTrue(dm_rh._try_idle_correction(now=dm_rh._last_key_time + 0.40))
        self.assertEqual(d_rh.text, "מה אתה רוצה")

        d_oz, dm_oz = self._make_daemon("il")
        dm_oz.process_events(
            _tap_keystrokes(d_oz, string_to_keystrokes("מה", "il"), trailing_space=True)
            + _tap_keystrokes(d_oz, string_to_keystrokes("את", "il"), trailing_space=True)
            + _tap_keystrokes(d_oz, string_to_keystrokes("אוצה", "il"), trailing_space=False)
        )
        self.assertTrue(dm_oz._try_idle_correction(now=dm_oz._last_key_time + 0.40))
        self.assertEqual(d_oz.text, "מה את רוצה")

        for safe_deep, lay in [("האתמ", "il"), ("מיינ", "il"), ("perido", "us"), ("fiedl", "us")]:
            d_dp, dm_dp = self._make_daemon(lay)
            dm_dp.process_events(
                _tap_keystrokes(d_dp, string_to_keystrokes(safe_deep, lay), trailing_space=False)
            )
            self.assertFalse(
                dm_dp._try_idle_correction(now=dm_dp._last_key_time + 0.40),
                f"Unexpected idle final-swap on deep prefix {safe_deep!r}",
            )
            self.assertEqual(d_dp.text, safe_deep)

        for p_short, w_short in [("i", "se"), ("can", "ou")]:
            d_sc, dm_sc = self._make_daemon("us")
            dm_sc.process_events(
                _tap_keystrokes(d_sc, string_to_keystrokes(p_short, "us"), trailing_space=True)
                + _tap_keystrokes(d_sc, string_to_keystrokes(w_short, "us"), trailing_space=False)
            )
            self.assertFalse(dm_sc._try_idle_correction(now=dm_sc._last_key_time + 0.40))
            self.assertEqual(d_sc.text, f"{p_short} {w_short}")

        # End-to-end regressions for 'ncie' -> 'nice', 'missedone ' -> 'missed one ',
        # 'messagef ' -> 'message ', and 'keybod?' -> 'keyboard?'.
        for phrase, expected in [
            ("it's so ncie to use just tpye", "it's so nice to use just type "),
            ("ah it missedone", "ah it missed one "),
            ("not on the last messagef", "not on the last message "),
            ("did you try the android keybod?", "did you try the android keyboard?"),
        ]:
            d_r2, dm_r2 = self._make_daemon("us")
            words = phrase.split(" ")
            evs_r2 = []
            for idx, w in enumerate(words):
                tr = (idx < len(words) - 1) or not phrase.endswith("?")
                evs_r2 += _tap_keystrokes(d_r2, string_to_keystrokes(w, "us"), trailing_space=tr)
            dm_r2.process_events(evs_r2)
            self.assertEqual(d_r2.text, expected)

        # Kernel val==2 repeat shorter than GNOME compositor repeat delay (251ms < 440ms) must NOT
        # poison 'nbmur gctx ' -> 'מנצור עבאס ', whereas holding past 440ms MUST still poison.
        d_nb, dm_nb = self._make_daemon("us")
        dm_nb._repeat_delay_s = 0.44
        ks_n = string_to_keystrokes("n", "us")[0]
        evs_nb = [
            RawKeyEvent(code=ks_n.code, value=1, timestamp=100.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=ks_n.code, value=2, timestamp=100.251, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=ks_n.code, value=0, timestamp=100.266, is_pointer=False, device_name="sim"),
        ]
        for ch in "bmur":
            kch = string_to_keystrokes(ch, "us")[0]
            evs_nb += [d_nb.physical_event(kch.code, 1), d_nb.physical_event(kch.code, 0)]
        evs_nb += [d_nb.physical_event(KEY_SPACE, 1), d_nb.physical_event(KEY_SPACE, 0)]
        evs_nb += _tap_keystrokes(d_nb, string_to_keystrokes("gctx", "us"), trailing_space=True)
        dm_nb.process_events(evs_nb)
        self.assertEqual(d_nb.text, "מנצור עבאס ")
        self.assertEqual(d_nb.layout, "il")

        d_lh, dm_lh = self._make_daemon("us")
        dm_lh._repeat_delay_s = 0.44
        evs_lh = _tap_keystrokes(d_lh, string_to_keystrokes("that", "us"), trailing_space=True)
        ks_g2 = string_to_keystrokes("g", "us")[0]
        evs_lh += [
            RawKeyEvent(code=ks_g2.code, value=1, timestamp=200.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=ks_g2.code, value=2, timestamp=200.460, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=ks_g2.code, value=0, timestamp=200.520, is_pointer=False, device_name="sim"),
        ]
        dm_lh.process_events(evs_lh)
        self.assertTrue(dm_lh._buf_poisoned)

        # Elongated wrong-layout word with back-correction: 'tv xcccv ' -> 'אה סבבבה '
        d_el, dm_el = self._make_daemon("us")
        dm_el.process_events(
            _tap_keystrokes(d_el, string_to_keystrokes("tv", "us"), trailing_space=True)
            + _tap_keystrokes(d_el, string_to_keystrokes("xcccv", "us"), trailing_space=True)
        )
        self.assertEqual(d_el.text, "אה סבבבה ")
        self.assertEqual(d_el.layout, "il")

        # Enter-graze trailing apostrophe ('using'<Enter> within 150ms -> 'using\n'),
        # while a single-quoted span ("'using'<Enter>") stays untouched.
        d_eg, dm_eg = self._make_daemon("us")
        evs_eg = _tap_keystrokes(d_eg, string_to_keystrokes("using'", "us"), trailing_space=False)
        evs_eg += [d_eg.physical_event(KEY_ENTER, 1), d_eg.physical_event(KEY_ENTER, 0)]
        dm_eg.process_events(evs_eg)
        self.assertEqual(d_eg.text, "using\n")

        d_egq, dm_egq = self._make_daemon("us")
        evs_egq = _tap_keystrokes(d_egq, string_to_keystrokes("'hello", "us"), trailing_space=True)
        evs_egq += _tap_keystrokes(d_egq, string_to_keystrokes("using'", "us"), trailing_space=False)
        evs_egq += [d_egq.physical_event(KEY_ENTER, 1), d_egq.physical_event(KEY_ENTER, 0)]
        dm_egq.process_events(evs_egq)
        self.assertEqual(d_egq.text, "'hello using'\n")

        # Report #1: Hebrew 3-letter rollover ('שאתה שם קוד בפופריל ') -> 'שאתה שם קוד בפרופיל '
        d_pr, dm_pr = self._make_daemon("il")
        for w_pr in ("שאתה", "שם", "קוד", "בפופריל"):
            dm_pr.process_events(_tap_keystrokes(d_pr, string_to_keystrokes(w_pr, "il"), trailing_space=True))
        self.assertEqual(d_pr.text, "שאתה שם קוד בפרופיל ")
        self.assertEqual(d_pr.layout, "il")

        # Report #2: 'employee afthuk hfuk' (US layout) -> 'employee שכאילו יכול' via mid-word back-correction
        d_af, dm_af = self._make_daemon("us")
        dm_af.process_events(
            _tap_keystrokes(d_af, string_to_keystrokes("employee", "us"), trailing_space=True)
            + _tap_keystrokes(d_af, string_to_keystrokes("afthuk", "us"), trailing_space=True)
            + _tap_keystrokes(d_af, string_to_keystrokes("hfuk", "us"), trailing_space=False)
        )
        self.assertEqual(d_af.text, "employee שכאילו יכול")
        self.assertEqual(d_af.layout, "il")

        # Report #3: standalone 'טמקא' switches to 'ynet' on Enter AND on idle pause,
        # while mid-sentence Hebrew 'ראיתי טמקא ' keeps 'טמקא'.
        d_yn1, dm_yn1 = self._make_daemon("il")
        evs_yn1 = _tap_keystrokes(d_yn1, string_to_keystrokes("טמקא", "il"), trailing_space=False)
        evs_yn1 += [d_yn1.physical_event(KEY_ENTER, 1), d_yn1.physical_event(KEY_ENTER, 0)]
        dm_yn1.process_events(evs_yn1)
        self.assertEqual(d_yn1.text, "ynet\n")
        self.assertEqual(d_yn1.layout, "us")

        d_yn2, dm_yn2 = self._make_daemon("il")
        dm_yn2.process_events(_tap_keystrokes(d_yn2, string_to_keystrokes("טמקא", "il"), trailing_space=False))
        self.assertTrue(dm_yn2._try_idle_correction(now=dm_yn2._last_key_time + 0.40))
        self.assertEqual(d_yn2.text, "ynet")
        self.assertEqual(d_yn2.layout, "us")

        d_yn3, dm_yn3 = self._make_daemon("il")
        dm_yn3.process_events(
            _tap_keystrokes(d_yn3, string_to_keystrokes("ראיתי", "il"), trailing_space=True)
            + _tap_keystrokes(d_yn3, string_to_keystrokes("טמקא", "il"), trailing_space=True)
        )
        self.assertEqual(d_yn3.text, "ראיתי טמקא ")
        self.assertEqual(d_yn3.layout, "il")

        # Report #2: idle pause fixes 'paying tattention.' -> 'paying attention.' without Space/Enter
        d_ta, dm_ta = self._make_daemon("us")
        dm_ta.process_events(
            _tap_keystrokes(d_ta, string_to_keystrokes("paying", "us"), trailing_space=True)
            + _tap_keystrokes(d_ta, string_to_keystrokes("tattention.", "us"), trailing_space=False)
        )
        self.assertTrue(dm_ta._try_idle_correction(now=dm_ta._last_key_time + 0.40))
        self.assertEqual(d_ta.text, "paying attention.")

        # Report #3: "etcx' " at ctx=0 in US must NOT false-switch to Hebrew 'קאבס, '
        d_ex, dm_ex = self._make_daemon("us")
        dm_ex.process_events(_tap_keystrokes(d_ex, string_to_keystrokes("etcx'", "us"), trailing_space=True))
        self.assertEqual(d_ex.text, "etcx' ")
        self.assertEqual(d_ex.layout, "us")

        # Report #5: 'pgnnhho ' switches US->IL and fixes double-tap typo -> 'פעמיים '
        d_pg, dm_pg = self._make_daemon("us")
        dm_pg.process_events(_tap_keystrokes(d_pg, string_to_keystrokes("pgnnhho", "us"), trailing_space=True))
        self.assertEqual(d_pg.text, "פעמיים ")
        self.assertEqual(d_pg.layout, "il")

        # Report #11: idle pause on 'the c ontext.' merges into 'the context.' (never 'the c context.')
        d_co, dm_co = self._make_daemon("us")
        dm_co.process_events(
            _tap_keystrokes(d_co, string_to_keystrokes("the", "us"), trailing_space=True)
            + _tap_keystrokes(d_co, string_to_keystrokes("c", "us"), trailing_space=True)
            + _tap_keystrokes(d_co, string_to_keystrokes("ontext.", "us"), trailing_space=False)
        )
        self.assertTrue(dm_co._try_idle_correction(now=dm_co._last_key_time + 0.40))
        self.assertEqual(d_co.text, "the context.")

    def test_late_shift_symbol_rollover_and_safety(self) -> None:
        """Hardware-timed inverted Shift+symbol chord (e.g. pressing KEY_0 6ms before RightShift
        while KEY_0 is still held, then releasing Shift unused) fixes 'issue0' -> 'issue)' in
        pass-through mode, while never touching 'var0A', sequential 'var0' + delayed Shift,
        Shift+Enter, or Hebrew letter keys."""
        # 1) Exact Report #4 replay: "(could be a general issue0" with KEY_0 6ms before RightShift
        d, dm = self._make_daemon("us")
        evs = _tap_keystrokes(d, string_to_keystrokes("(could", "us"), trailing_space=True)
        for w in ("be", "a", "general"):
            evs += _tap_keystrokes(d, string_to_keystrokes(w, "us"), trailing_space=True)
        evs += _tap_keystrokes(d, string_to_keystrokes("issue", "us"), trailing_space=False)
        evs += [
            RawKeyEvent(code=KEY_0, value=1, timestamp=57.592, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=1, timestamp=57.598, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_0, value=0, timestamp=57.689, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=0, timestamp=57.697, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_ENTER, value=1, timestamp=57.855, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_ENTER, value=0, timestamp=57.945, is_pointer=False, device_name="sim"),
        ]
        dm.process_events(evs)
        self.assertEqual(d.text, "(could be a general issue)\n")
        self.assertTrue(dm.enabled)

        # 2) Shift released slightly before symbol key also fixes ('hello1' -> 'hello!')
        d2, dm2 = self._make_daemon("us")
        evs2 = _tap_keystrokes(d2, string_to_keystrokes("hello", "us"), trailing_space=False)
        evs2 += [
            RawKeyEvent(code=KEY_1, value=1, timestamp=10.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_LEFTSHIFT, value=1, timestamp=10.012, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_LEFTSHIFT, value=0, timestamp=10.060, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_1, value=0, timestamp=10.080, is_pointer=False, device_name="sim"),
        ]
        dm2.process_events(evs2)
        self.assertEqual(d2.text, "hello!")

        # 3) Safety: 'var0' followed immediately by Shift+A ('var0A') — Shift WAS used for 'A'!
        d3, dm3 = self._make_daemon("us")
        evs3 = _tap_keystrokes(d3, string_to_keystrokes("var", "us"), trailing_space=False)
        evs3 += [
            RawKeyEvent(code=KEY_0, value=1, timestamp=20.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=1, timestamp=20.008, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_A, value=1, timestamp=20.050, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_0, value=0, timestamp=20.060, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_A, value=0, timestamp=20.090, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=0, timestamp=20.110, is_pointer=False, device_name="sim"),
        ]
        dm3.process_events(evs3)
        self.assertEqual(d3.text, "var0A")

        # 4) Safety: 'var0' then KEY_0 released then Shift tapped 100ms later -> stays 'var0'
        d4, dm4 = self._make_daemon("us")
        evs4 = _tap_keystrokes(d4, string_to_keystrokes("var", "us"), trailing_space=False)
        evs4 += [
            RawKeyEvent(code=KEY_0, value=1, timestamp=30.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_0, value=0, timestamp=30.050, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=1, timestamp=30.150, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=0, timestamp=30.200, is_pointer=False, device_name="sim"),
        ]
        dm4.process_events(evs4)
        self.assertEqual(d4.text, "var0")

        # 5) Safety: 'var0' + Shift + Shift+Enter while Shift still held -> stays 'var0\n'
        d5, dm5 = self._make_daemon("us")
        evs5 = _tap_keystrokes(d5, string_to_keystrokes("var", "us"), trailing_space=False)
        evs5 += [
            RawKeyEvent(code=KEY_0, value=1, timestamp=40.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=1, timestamp=40.006, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_0, value=0, timestamp=40.050, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_ENTER, value=1, timestamp=40.070, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_ENTER, value=0, timestamp=40.110, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=0, timestamp=40.130, is_pointer=False, device_name="sim"),
        ]
        dm5.process_events(evs5)
        self.assertEqual(d5.text, "var0\n")

        # 6) Safety: Hebrew letter key KEY_COMMA ('ת') with late Shift stays 'ת' (never becomes '>')
        d6, dm6 = self._make_daemon("il")
        ks_tav = string_to_keystrokes("ת", "il")[0]
        evs6 = [
            RawKeyEvent(code=ks_tav.code, value=1, timestamp=50.000, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=1, timestamp=50.006, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=ks_tav.code, value=0, timestamp=50.060, is_pointer=False, device_name="sim"),
            RawKeyEvent(code=KEY_RIGHTSHIFT, value=0, timestamp=50.080, is_pointer=False, device_name="sim"),
        ]
        dm6.process_events(evs6)
        self.assertEqual(d6.text, "ת")

        # Poisoned buffer after Backspace must NEVER unpoison mid-word (Report #18 regression:
        # typing 'hjere' starting <0.45s after BS must stay poisoned through the whole word
        # rather than recording only the tail 're' once 0.45s elapses mid-word).
        d_ps, dm_ps = self._make_daemon("us")
        d_ps.text = "keep "
        dm_ps.process_events([
            d_ps.physical_event(KEY_BACKSPACE, 1),
            d_ps.physical_event(KEY_BACKSPACE, 0),
        ])
        self.assertTrue(dm_ps._buf_poisoned)
        # First 3 letters typed quickly (<0.45s after BS) stay poisoned
        dm_ps.process_events(_tap_keystrokes(d_ps, string_to_keystrokes("hje", "us"), trailing_space=False))
        self.assertTrue(dm_ps._buf_poisoned)
        self.assertEqual(dm_ps._word_buf, [])
        # Simulate >0.5s elapsing before the remaining letters 're': must STILL stay poisoned!
        dm_ps._last_bs_time -= 0.60
        dm_ps.process_events(_tap_keystrokes(d_ps, string_to_keystrokes("re", "us"), trailing_space=False))
        self.assertTrue(dm_ps._buf_poisoned)
        self.assertEqual(dm_ps._word_buf, [])

        # 5) Stale double space (>10s pause) does not collapse unexpectedly
        desktop4, daemon4 = self._make_daemon("us")
        daemon4.process_events(
            _tap_keystrokes(desktop4, string_to_keystrokes("hello", "us"), trailing_space=True)
            + self._type_spaces(desktop4, 1)
        )
        daemon4._extra_space_at -= 15.0
        daemon4.process_events(
            _tap_keystrokes(desktop4, string_to_keystrokes("world", "us"), trailing_space=True)
        )
        self.assertEqual(desktop4.text, "hello  world ")

    def test_typo_undo_suppresses_recorrection_in_session(self) -> None:
        """If the user undoes a minor typo fix (Backspace >= 2 into the word, Ctrl+Backspace,
        Ctrl+Z, or repositioning/clicking back to re-type the original word), never fight them
        by re-correcting it. Backspacing 1 space for punctuation or backspacing inside the NEXT
        word must NOT suppress."""
        # 1) Backspace into corrected word ('swtich ' -> 'switch ' -> Backspace x7 -> 'swtich ') suppresses it
        desktop, daemon = self._make_daemon("us")
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop.text, "switch ")
        bs_evs = []
        for _ in range(7):
            bs_evs.append(desktop.physical_event(KEY_BACKSPACE, 1))
            bs_evs.append(desktop.physical_event(KEY_BACKSPACE, 0))
        daemon.process_events(bs_evs)
        self.assertEqual(desktop.text, "")
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop.text, "swtich ")
        # Later in the session (after other words), 'swtich' remains suppressed
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("and", "us"), trailing_space=True))
        daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop.text, "swtich and swtich ")

        # 2) Ctrl+Z immediately after typo fix suppresses it
        desktop2, daemon2 = self._make_daemon("us")
        daemon2.process_events(_tap_keystrokes(desktop2, string_to_keystrokes("hellp", "us"), trailing_space=True))
        self.assertEqual(desktop2.text, "help ")
        daemon2.process_events([
            desktop2.physical_event(KEY_LEFTCTRL, 1),
            desktop2.physical_event(KEY_Z, 1),
            desktop2.physical_event(KEY_Z, 0),
            desktop2.physical_event(KEY_LEFTCTRL, 0),
        ])
        desktop2.text = ""
        daemon2.process_events(_tap_keystrokes(desktop2, string_to_keystrokes("hellp", "us"), trailing_space=True))
        self.assertEqual(desktop2.text, "hellp ")

        # 3) Immediate re-type without Backspace (e.g., mouse-selected & overwritten) suppresses it
        desktop3, daemon3 = self._make_daemon("us")
        daemon3.process_events(_tap_keystrokes(desktop3, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop3.text, "switch ")
        daemon3.process_events([
            desktop3.physical_event(BTN_LEFT, 1),
            desktop3.physical_event(BTN_LEFT, 0),
        ])
        desktop3.text = ""
        daemon3.process_events(_tap_keystrokes(desktop3, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop3.text, "swtich ")

        # 3b) Clicking back AFTER typing other words still suppresses the recently fixed word
        desktop3b, daemon3b = self._make_daemon("us")
        daemon3b.process_events(_tap_keystrokes(desktop3b, string_to_keystrokes("swtich", "us"), trailing_space=True))
        daemon3b.process_events(_tap_keystrokes(desktop3b, string_to_keystrokes("hello", "us"), trailing_space=True))
        self.assertEqual(desktop3b.text, "switch hello ")
        daemon3b.process_events([
            desktop3b.physical_event(BTN_LEFT, 1),
            desktop3b.physical_event(BTN_LEFT, 0),
        ])
        desktop3b.text = ""
        daemon3b.process_events(_tap_keystrokes(desktop3b, string_to_keystrokes("swtich", "us"), trailing_space=True))
        self.assertEqual(desktop3b.text, "swtich ")

        # 4) Backspacing inside the NEXT word must NOT suppress the previous fixed word
        desktop4, daemon4 = self._make_daemon("us")
        daemon4.process_events(_tap_keystrokes(desktop4, string_to_keystrokes("teh", "us"), trailing_space=True))
        self.assertEqual(desktop4.text, "the ")
        evs4 = _tap_keystrokes(desktop4, string_to_keystrokes("caz", "us"), trailing_space=False)
        for _ in range(2):
            evs4.append(desktop4.physical_event(KEY_BACKSPACE, 1))
            evs4.append(desktop4.physical_event(KEY_BACKSPACE, 0))
        evs4 += _tap_keystrokes(desktop4, string_to_keystrokes("at", "us"), trailing_space=True)
        evs4 += _tap_keystrokes(desktop4, string_to_keystrokes("teh", "us"), trailing_space=True)
        daemon4.process_events(evs4)
        self.assertEqual(desktop4.text, "the cat the ")

        # 5) Single Backspace to attach punctuation (', ') must NOT suppress 'teh'
        desktop5, daemon5 = self._make_daemon("us")
        daemon5.process_events(_tap_keystrokes(desktop5, string_to_keystrokes("teh", "us"), trailing_space=True))
        self.assertEqual(desktop5.text, "the ")
        evs5 = [
            desktop5.physical_event(KEY_BACKSPACE, 1),
            desktop5.physical_event(KEY_BACKSPACE, 0),
        ]
        evs5 += _tap_keystrokes(desktop5, string_to_keystrokes(",", "us"), trailing_space=True)
        evs5 += _tap_keystrokes(desktop5, string_to_keystrokes("teh", "us"), trailing_space=True)
        daemon5.process_events(evs5)
        self.assertEqual(desktop5.text, "the, the ")

        # 6) Transliterated Hebrew names in English ('elad:', 'itay', 'liad') are never altered
        desktop6, daemon6 = self._make_daemon("us")
        for w in ("elad:", "itay", "liad", "beseder"):
            daemon6.process_events(_tap_keystrokes(desktop6, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop6.text, "elad: itay liad beseder ")

    def test_linux_notifications_are_transient_and_replace_in_place(self) -> None:
        """Linux enable/disable notifications must pass transient=True and reuse replaces_id
        so GNOME Shell never accumulates stale notifications in the notification tray."""
        import sys
        import types

        _, daemon = self._make_daemon("us")
        calls = []

        class _FakeResult:
            def __init__(self, nid: int) -> None:
                self._nid = nid

            def unpack(self):
                return (self._nid,)

        class _FakeBus:
            def call_sync(self, bus_name, obj_path, iface, method, params, reply_type, flags, timeout, cancellable):
                unpacked = params.unpack()
                calls.append(unpacked)
                replaces_id = unpacked[1]
                return _FakeResult(replaces_id if replaces_id else 77)

        def _fake_gi_modules():
            def _unpack(val):
                if isinstance(val, _FakeVariant):
                    return _unpack(val._value)
                if isinstance(val, tuple):
                    return tuple(_unpack(v) for v in val)
                if isinstance(val, list):
                    return [_unpack(v) for v in val]
                if isinstance(val, dict):
                    return {k: _unpack(v) for k, v in val.items()}
                return val

            class _FakeVariant:
                def __init__(self, fmt: str, value) -> None:
                    self._fmt = fmt
                    self._value = value

                def unpack(self):
                    return _unpack(self._value)

            class _FakeVariantType:
                @staticmethod
                def new(sig: str):
                    return sig

            class _FakeGLib:
                Variant = _FakeVariant
                VariantType = _FakeVariantType

            class _FakeGio:
                class BusType:
                    SESSION = 2

                class DBusCallFlags:
                    NONE = 0

            gi_mod = types.ModuleType("gi")
            repo_mod = types.ModuleType("gi.repository")
            repo_mod.Gio = _FakeGio
            repo_mod.GLib = _FakeGLib
            gi_mod.repository = repo_mod
            return {"gi": gi_mod, "gi.repository": repo_mod}

        try:
            from gi.repository import Gio as _RealGio, GLib as _RealGLib  # noqa: F401
            gi_patch = patch.dict(sys.modules, {})
        except Exception:
            gi_patch = patch.dict(sys.modules, _fake_gi_modules())

        daemon._notify_bus = _FakeBus()
        with patch("autoswitch.daemon.sys.platform", "linux"), gi_patch:
            self.assertTrue(daemon._send_linux_dbus_notification("Paused"))
            self.assertTrue(daemon._send_linux_dbus_notification("Active"))

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1], 0)
        self.assertEqual(calls[0][4], "Paused")
        self.assertTrue(calls[0][6]["transient"])
        self.assertEqual(calls[0][6]["x-canonical-private-synchronous"], "autoswitch")
        # Second notification replaces the first in-place via its returned ID
        self.assertEqual(calls[1][1], 77)
        self.assertEqual(calls[1][4], "Active")
        self.assertTrue(calls[1][6]["transient"])

        # Fallback to notify-send also includes transient hint
        popen_cmds = []
        with patch.object(daemon, "_send_linux_dbus_notification", return_value=False), \
             patch("autoswitch.daemon.shutil.which", side_effect=lambda name: "/usr/bin/notify-send" if name == "notify-send" else None), \
             patch("autoswitch.daemon.subprocess.Popen", side_effect=lambda cmd, **kw: popen_cmds.append(cmd)):
            daemon._send_notification("Paused")
        self.assertEqual(len(popen_cmds), 1)
        self.assertIn("boolean:transient:true", popen_cmds[0])
        self.assertIn("string:x-canonical-private-synchronous:autoswitch", popen_cmds[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
