"""Main autoswitch daemon: monitors keystrokes, detects wrong layout, deletes, switches, retypes."""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Set, Tuple

from .config import Config, control_socket_path
from .detector import LanguageDetector
from .input_io import RawKeyEvent
from .platform_factory import create_platform_backends
from .keycodes import (
    KEY_BACKSPACE,
    KEY_RIGHTSHIFT,
    KEY_SPACE,
    MOUSE_BUTTONS,
    NON_SHIFT_MODIFIERS,
    PRINTABLE_KEYS,
    RESET_KEYS,
    SHIFT_KEYS,
    KeyStroke,
    is_universal_trigger,
    render_keystrokes,
)

log = logging.getLogger("autoswitch")


@dataclass
class CompletedWord:
    keys: List[KeyStroke]
    trigger: Optional[KeyStroke]
    layout: str
    text: str
    timestamp: float
    # True only if this word was typed uninterrupted (eligible for 1-word back-correction)
    back_correctable: bool = True


@dataclass
class AutoSwitchRecord:
    keys: List[KeyStroke]
    trigger: Optional[KeyStroke]
    from_layout: str
    to_layout: str
    from_text: str
    to_text: str
    reason: str
    timestamp: float


class AutoSwitchDaemon:
    def __init__(
        self,
        config: Config,
        layout_mgr=None,
        detector: Optional[LanguageDetector] = None,
        monitor=None,
        vkbd=None,
    ) -> None:
        self.config = config
        self.enabled = config.enabled
        self.running = False

        if layout_mgr is None or monitor is None or vkbd is None:
            p_layout, p_monitor, p_vkbd = create_platform_backends(config)
            self.layout_mgr = layout_mgr if layout_mgr is not None else p_layout
            self.monitor = monitor if monitor is not None else p_monitor
            self.vkbd = vkbd if vkbd is not None else p_vkbd
            self._owns_vkbd = vkbd is None
        else:
            self.layout_mgr = layout_mgr
            self.monitor = monitor
            self.vkbd = vkbd
            self._owns_vkbd = False
        self.detector = detector if detector is not None else LanguageDetector(min_word_length=config.min_word_length)
        self._ipc_sock: Optional[socket.socket] = None

        # Modifier, held-key & word-buffer state
        self._held_shift: Set[int] = set()
        self._held_mods: Set[int] = set()
        self._held_keys: Set[int] = set()
        self._word_buf: List[KeyStroke] = []
        self._buf_poisoned = False
        self._poison_bs_count = 0
        self._last_bs_time = 0.0

        # Right-Shift double-tap state
        self._rshift_down_at = 0.0
        self._rshift_clean = False
        self._last_rshift_tap = 0.0

        # History for Undo / Manual switch / Multi-word Back-correction / Status
        self._last_completed: Optional[CompletedWord] = None
        self._word_chain: Deque[CompletedWord] = deque(maxlen=3)
        self._last_auto: Optional[AutoSwitchRecord] = None
        self._recent_switches: Deque[dict] = deque(maxlen=15)
        self._switch_count = 0
        self._started_at = time.time()

    def _setup_ipc(self) -> None:
        if not hasattr(socket, "AF_UNIX"):
            return
        sock_path = control_socket_path()
        try:
            sock_path.unlink()
        except FileNotFoundError:
            pass
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.bind(str(sock_path))
            try:
                os.chmod(sock_path, 0o600)
            except OSError:
                pass
            sock.listen(5)
            sock.setblocking(False)
            self._ipc_sock = sock
        except OSError:
            self._ipc_sock = None

    def _cleanup(self) -> None:
        self.monitor.close()
        if self.vkbd is not None and self._owns_vkbd:
            self.vkbd.close()
            self.vkbd = None
        if self._ipc_sock is not None:
            try:
                self._ipc_sock.close()
            except OSError:
                pass
            self._ipc_sock = None
        try:
            control_socket_path().unlink()
        except FileNotFoundError:
            pass

    def _clear_buffer(self, clear_history: bool = True) -> None:
        self._word_buf.clear()
        self._buf_poisoned = False
        self._poison_bs_count = 0
        if clear_history:
            self._last_completed = None
            self._word_chain.clear()
            self._last_auto = None

    def _update_key_state(self, ev: RawKeyEvent) -> None:
        code, val = ev.code, ev.value
        if code in MOUSE_BUTTONS:
            return
        if val == 1:
            self._held_keys.add(code)
            if code in SHIFT_KEYS:
                self._held_shift.add(code)
            elif code in NON_SHIFT_MODIFIERS:
                self._held_mods.add(code)
        elif val == 0:
            self._held_keys.discard(code)
            if code in SHIFT_KEYS:
                self._held_shift.discard(code)
            elif code in NON_SHIFT_MODIFIERS:
                self._held_mods.discard(code)

    def _consume_rollover_event(
        self, ev: RawKeyEvent, rollover_keys: List[KeyStroke]
    ) -> bool:
        """Process an event arriving between trigger press and grab/backspace.
        Returns False only if the user explicitly aborted with a shortcut, click, or nav key."""
        self._update_key_state(ev)
        if ev.code in MOUSE_BUTTONS and ev.value == 1:
            return False
        if ev.value == 1:
            if ev.code in NON_SHIFT_MODIFIERS or self._held_mods:
                return False
            if ev.code in RESET_KEYS:
                return False
            if ev.code == KEY_BACKSPACE:
                if rollover_keys:
                    rollover_keys.pop()
                else:
                    return False
            elif ev.code in PRINTABLE_KEYS or ev.code == KEY_SPACE:
                rollover_keys.append(KeyStroke(ev.code, bool(self._held_shift)))
        return True

    def _collect_rollover_and_settle(
        self,
        trigger: Optional[KeyStroke],
        pending_batch: Optional[Deque[RawKeyEvent]],
    ) -> Tuple[bool, List[KeyStroke], bool]:
        """Drain any events already read in the same evdev batch, wait for trigger/Shift
        release + brief pre-delete settle, and determine whether all physical keys are up
        (safe for EVIOCGRAB). Never aborts simply because a fast typist rolled over onto
        the next letter!
        Returns (should_proceed, rollover_keys, can_grab)."""
        rollover_keys: List[KeyStroke] = []

        # 1. Consume any events already read in the same OS read batch right after trigger
        if pending_batch is not None:
            while pending_batch:
                ev = pending_batch.popleft()
                if not self._consume_rollover_event(ev, rollover_keys):
                    return False, rollover_keys, False

        # 2. Wait briefly for trigger key (e.g. Space) and Shift to be released
        wait_keys: Set[int] = set(self._held_shift)
        if trigger is not None and trigger.code in self._held_keys:
            wait_keys.add(trigger.code)

        if wait_keys:
            deadline = time.monotonic() + 0.09
            while (self._held_keys & wait_keys) and time.monotonic() < deadline:
                events, _ = self.monitor.poll(timeout=0.004)
                for ev in events:
                    if not self._consume_rollover_event(ev, rollover_keys):
                        return False, rollover_keys, False

        # 3. If a rollover letter is still physically down, give it a tiny ~45ms window
        #    so we can grab cleanly; if still down (150 WPM continuous rollover), proceed
        #    WITHOUT grabbing rather than aborting and leaving text undeleted!
        if self._held_keys and not (self._held_keys & NON_SHIFT_MODIFIERS):
            deadline = time.monotonic() + 0.045
            while self._held_keys and time.monotonic() < deadline:
                events, _ = self.monitor.poll(timeout=0.004)
                for ev in events:
                    if not self._consume_rollover_event(ev, rollover_keys):
                        return False, rollover_keys, False

        # 4. Brief pre-delete settle so Mutter/IBus finishes delivering trigger + rollover
        #    to the focused app before our first Backspace arrives
        settle_s = max(0.0, self.config.pre_delete_settle_ms / 1000.0)
        if settle_s > 0:
            settle_end = time.monotonic() + settle_s
            while time.monotonic() < settle_end:
                events = self.monitor.read_nonblocking()
                for ev in events:
                    if not self._consume_rollover_event(ev, rollover_keys):
                        return False, rollover_keys, False
                time.sleep(min(0.003, max(0.0, settle_end - time.monotonic())))

        # Final non-blocking drain right before grabbing/deleting
        for ev in self.monitor.read_nonblocking():
            if not self._consume_rollover_event(ev, rollover_keys):
                return False, rollover_keys, False

        # Never inject while Shift/Ctrl/Alt/Super is still physically held
        if self._held_shift or self._held_mods:
            return False, rollover_keys, False

        can_grab = not bool(self._held_keys)
        return True, rollover_keys, can_grab

    def _perform_replace(
        self,
        keys: List[KeyStroke],
        trigger: Optional[KeyStroke],
        target_layout: str,
        pending_batch: Optional[Deque[RawKeyEvent]] = None,
    ) -> Tuple[bool, List[KeyStroke]]:
        """Atomically delete mistyped chars (+ any rollover chars), switch GNOME layout,
        and replay keys + rollover keys + any keys typed during the grab."""
        if self.vkbd is None:
            return False, []

        ok_to_proceed, rollover_keys, can_grab = self._collect_rollover_and_settle(
            trigger, pending_batch
        )
        if not ok_to_proceed:
            log.debug("Skipped switch: aborted during pre-switch settle")
            return False, []

        grabbed_events: List[RawKeyEvent] = []

        def _pump_grabbed() -> None:
            if not can_grab:
                return
            evs = self.monitor.read_nonblocking()
            if evs:
                grabbed_events.extend(evs)

        switched = False
        if can_grab:
            self.monitor.grab_keyboards()
        try:
            _pump_grabbed()
            # Drain any last event that arrived just before grab took effect
            if can_grab and grabbed_events:
                pre_grab = list(grabbed_events)
                grabbed_events.clear()
                for ev in pre_grab:
                    self._consume_rollover_event(ev, rollover_keys)

            total_chars = len(keys) + (1 if trigger is not None else 0) + len(rollover_keys)
            self.vkbd.send_backspaces(total_chars)
            _pump_grabbed()

            switched = self.layout_mgr.switch_to(
                target_layout,
                self.vkbd.send_switch_layout,
                pump_fn=_pump_grabbed,
                timeout_ms=self.config.switch_timeout_ms,
                settle_ms=self.config.switch_settle_ms,
            )
            if not switched:
                log.warning(
                    "Layout switch to %s not confirmed within %.0fms; restoring text",
                    target_layout,
                    self.config.switch_timeout_ms,
                )

            _pump_grabbed()
            replay = list(keys)
            if trigger is not None:
                replay.append(trigger)
            replay.extend(rollover_keys)
            self.vkbd.replay_keystrokes(replay)
            _pump_grabbed()
        finally:
            if can_grab:
                self.monitor.ungrab_keyboards()

        # Replay any physical keys typed DURING the ~50ms grab, now cleanly in the NEW layout!
        trailing_keys: List[KeyStroke] = list(rollover_keys)
        if grabbed_events:
            grab_shift: Set[int] = set()
            grab_mods: Set[int] = set()
            for ev in grabbed_events:
                self._update_key_state(ev)
                if ev.code in SHIFT_KEYS:
                    if ev.value == 1:
                        grab_shift.add(ev.code)
                    elif ev.value == 0:
                        grab_shift.discard(ev.code)
                    continue
                if ev.code in NON_SHIFT_MODIFIERS:
                    if ev.value == 1:
                        grab_mods.add(ev.code)
                    elif ev.value == 0:
                        grab_mods.discard(ev.code)
                    continue
                if ev.value == 1 and not grab_mods:
                    ks = KeyStroke(ev.code, bool(grab_shift))
                    self.vkbd.replay_keystrokes([ks])
                    if ev.code in PRINTABLE_KEYS and not is_universal_trigger(ev.code, ks.shift):
                        trailing_keys.append(ks)
                    elif ev.code == KEY_SPACE or ev.code in RESET_KEYS or is_universal_trigger(ev.code, ks.shift):
                        trailing_keys.clear()
                    elif ev.code == KEY_BACKSPACE and trailing_keys:
                        trailing_keys.pop()

        return switched, trailing_keys

    def _on_word_boundary(
        self,
        trigger: KeyStroke,
        pending_batch: Optional[Deque[RawKeyEvent]] = None,
    ) -> None:
        keys = list(self._word_buf)
        poisoned = self._buf_poisoned
        prior_chain = list(self._word_chain)
        self._word_buf.clear()
        self._buf_poisoned = False

        if poisoned or not keys:
            self._last_completed = None
            self._word_chain.clear()
            self._last_auto = None
            return

        current_layout = self.layout_mgr.get_current_layout()
        if not current_layout:
            return

        now = time.monotonic()
        rendered = render_keystrokes(keys, current_layout)
        completed = CompletedWord(
            keys=keys,
            trigger=trigger,
            layout=current_layout,
            text=rendered,
            timestamp=now,
            back_correctable=(trigger.code == KEY_SPACE),
        )
        self._last_completed = completed
        self._last_auto = None

        if not self.enabled:
            self._word_chain.clear()
            return
        if self.monitor.is_capslock_on():
            log.debug("CapsLock is ON; skipping auto-switch for %r", rendered)
            self._word_chain.clear()
            return

        gnome_sources = self.layout_mgr.get_sources()
        available = [l for l in gnome_sources if l in self.config.layouts]

        # Count recent uninterrupted words in the current layout that are NOT ambiguous
        # prefix words (Bayesian sentence-continuity context)
        other_layouts = [l for l in available if l != current_layout]
        context_words = 0
        ref_ctx_time = now
        for pw in reversed(prior_chain):
            if pw.layout == current_layout and (ref_ctx_time - pw.timestamp) <= 10.0:
                ambiguous = any(
                    self.detector.should_back_correct(pw.keys, current_layout, ol)
                    for ol in other_layouts
                )
                if not ambiguous:
                    context_words += 1
                ref_ctx_time = pw.timestamp
            else:
                break

        decision = self.detector.detect(
            keys, current_layout, available, context_words=context_words
        )
        if decision is None:
            log.debug("Keep [%s]: %r", current_layout, rendered)
            if completed.back_correctable:
                self._word_chain.append(completed)
            else:
                self._word_chain.clear()
            return

        # Walk backward across up to 3 uninterrupted Space-separated prefix words
        # (e.g. 'ן ךםםלד' -> 'i looks', 'דם ן איןמל' -> 'so i think', 'fi cxsr' -> 'כן בסדר'),
        # stopping immediately at any genuine bilingual word (e.g. 'על' before 'github').
        prefix_words: List[CompletedWord] = []
        ref_time = now
        for prev_word in reversed(prior_chain):
            if (
                prev_word.back_correctable
                and prev_word.layout == decision.from_layout
                and prev_word.trigger is not None
                and prev_word.trigger.code == KEY_SPACE
                and (ref_time - prev_word.timestamp) <= 6.0
                and self.detector.should_back_correct(
                    prev_word.keys, decision.from_layout, decision.to_layout
                )
            ):
                prefix_words.append(prev_word)
                ref_time = prev_word.timestamp
            else:
                break
        prefix_words.reverse()

        replace_keys: List[KeyStroke] = []
        from_parts: List[str] = []
        to_parts: List[str] = []
        for pw in prefix_words:
            replace_keys.extend(pw.keys)
            if pw.trigger is not None:
                replace_keys.append(pw.trigger)
            from_parts.append(pw.text)
            to_parts.append(render_keystrokes(pw.keys, decision.to_layout))
        replace_keys.extend(keys)
        from_parts.append(decision.from_text)
        to_parts.append(decision.to_text)
        from_text = " ".join(from_parts)
        to_text = " ".join(to_parts)

        self._word_chain.clear()

        log.info(
            "Auto-switch [%s -> %s] (%s): %r -> %r",
            decision.from_layout,
            decision.to_layout,
            decision.reason,
            from_text,
            to_text,
        )
        ok, trailing_keys = self._perform_replace(
            replace_keys, trigger, decision.to_layout, pending_batch=pending_batch
        )
        if trailing_keys:
            for ks in trailing_keys:
                if ks.code in PRINTABLE_KEYS and not is_universal_trigger(ks.code, ks.shift):
                    self._word_buf.append(ks)
                else:
                    self._word_buf.clear()

        if ok:
            self._switch_count += 1
            rec = AutoSwitchRecord(
                keys=replace_keys,
                trigger=trigger,
                from_layout=decision.from_layout,
                to_layout=decision.to_layout,
                from_text=from_text,
                to_text=to_text,
                reason=decision.reason,
                timestamp=time.monotonic(),
            )
            self._last_auto = rec
            switched_completed = CompletedWord(
                keys=replace_keys,
                trigger=trigger,
                layout=decision.to_layout,
                text=to_text,
                timestamp=rec.timestamp,
                back_correctable=False,
            )
            self._last_completed = switched_completed
            if trigger.code == KEY_SPACE:
                self._word_chain.append(switched_completed)
            self._recent_switches.appendleft(
                {
                    "time": time.strftime("%H:%M:%S"),
                    "from": decision.from_layout,
                    "to": decision.to_layout,
                    "from_text": from_text,
                    "to_text": to_text,
                    "reason": decision.reason,
                }
            )

    def _notify(self, message: str) -> None:
        if not self._owns_vkbd:
            # Skip desktop notifications during simulated unit tests
            return
        notify_bin = shutil.which("notify-send")
        if notify_bin:
            try:
                subprocess.Popen(
                    [
                        notify_bin,
                        "-t",
                        "1500",
                        "-h",
                        "string:x-canonical-private-synchronous:autoswitch",
                        "autoswitch",
                        message,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                pass

    def _toggle_enabled(self) -> None:
        self.enabled = not self.enabled
        self.config.enabled = self.enabled
        if self._owns_vkbd:
            self.config.save()
        self._clear_buffer(clear_history=True)
        state = "Active" if self.enabled else "Paused"
        log.info("Auto-switching %s (double-tap Right Shift)", state.upper())
        self._notify(state)

    def _on_manual_hotkey(self) -> None:
        """Double-tap Right Shift: toggle autoswitch ON / OFF."""
        self._toggle_enabled()

    def _handle_event(
        self,
        ev: RawKeyEvent,
        pending_batch: Optional[Deque[RawKeyEvent]] = None,
    ) -> None:
        code = ev.code
        val = ev.value
        self._update_key_state(ev)

        if code in MOUSE_BUTTONS:
            if val == 1:
                self._clear_buffer(clear_history=True)
            return

        if code in SHIFT_KEYS:
            if val == 1:
                if code == KEY_RIGHTSHIFT and not self._held_mods:
                    self._rshift_down_at = time.monotonic()
                    self._rshift_clean = True
                else:
                    self._rshift_clean = False
            elif val == 0:
                if (
                    code == KEY_RIGHTSHIFT
                    and self.config.manual_hotkey_enabled
                    and self._rshift_clean
                    and not self._held_mods
                ):
                    now = time.monotonic()
                    tap_dur_ms = (now - self._rshift_down_at) * 1000.0
                    if tap_dur_ms <= 260.0:
                        if (now - self._last_rshift_tap) * 1000.0 <= self.config.manual_hotkey_window_ms:
                            self._last_rshift_tap = 0.0
                            self._rshift_clean = False
                            self._on_manual_hotkey()
                        else:
                            self._last_rshift_tap = now
                    else:
                        self._last_rshift_tap = 0.0
                self._rshift_clean = False
            return

        if val == 1:
            self._rshift_clean = False

        if code in NON_SHIFT_MODIFIERS:
            return

        if val == 0:
            return

        if self._held_mods:
            self._clear_buffer(clear_history=True)
            return

        if code in RESET_KEYS:
            self._clear_buffer(clear_history=True)
            return

        if code == KEY_BACKSPACE:
            self._last_auto = None
            self._last_completed = None
            if self._word_buf:
                self._word_buf.pop()
            elif self._word_chain:
                # Backspace deleted the trailing Space of the previous word; restore it
                prev = self._word_chain.pop()
                # Keep only the final word segment after any internal Space
                last_space = -1
                for idx, ks in enumerate(prev.keys):
                    if ks.code == KEY_SPACE:
                        last_space = idx
                self._word_buf = list(prev.keys[last_space + 1 :])
                self._buf_poisoned = False
                self._poison_bs_count = 0
            else:
                self._buf_poisoned = True
                self._poison_bs_count += 2 if val == 2 else 1
                self._last_bs_time = time.monotonic()
            return

        shift = bool(self._held_shift)

        if is_universal_trigger(code, shift):
            if val == 1:
                self._on_word_boundary(KeyStroke(code, shift), pending_batch=pending_batch)
            else:
                self._clear_buffer(clear_history=True)
            return

        if code in PRINTABLE_KEYS:
            self._last_auto = None
            if self._buf_poisoned and not self._word_buf:
                # If the user cleared text via repeated/held Backspace or paused after
                # backspacing before starting a new sentence, treat this as a fresh word.
                if (
                    self._poison_bs_count >= 4
                    or (time.monotonic() - self._last_bs_time) >= 0.45
                ):
                    self._buf_poisoned = False
                    self._poison_bs_count = 0
            if not self._buf_poisoned:
                if len(self._word_buf) < 48:
                    self._word_buf.append(KeyStroke(code, shift))
                else:
                    self._buf_poisoned = True
            return

    def process_events(self, events: List[RawKeyEvent]) -> None:
        """Process a batch of raw input events while preserving intra-batch rollover."""
        pending = deque(events)
        while pending:
            ev = pending.popleft()
            self._handle_event(ev, pending_batch=pending)

    def _handle_ipc(self) -> None:
        if self._ipc_sock is None:
            return
        try:
            conn, _ = self._ipc_sock.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(1.0)
            try:
                raw = conn.recv(4096).decode("utf-8", errors="replace").strip()
            except OSError:
                return
            cmd = raw.split()[0] if raw else "status"
            resp = self._dispatch_ipc(cmd)
            try:
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
            except OSError:
                pass

    def _dispatch_ipc(self, cmd: str) -> dict:
        if cmd == "toggle":
            self.enabled = not self.enabled
            self.config.enabled = self.enabled
            self.config.save()
            log.info("Auto-switching %s", "ENABLED" if self.enabled else "PAUSED")
        elif cmd == "pause":
            self.enabled = False
            self.config.enabled = False
            self.config.save()
            log.info("Auto-switching PAUSED")
        elif cmd == "resume":
            self.enabled = True
            self.config.enabled = True
            self.config.save()
            log.info("Auto-switching ENABLED")
        elif cmd == "reload":
            self.config = Config.load()
            self.enabled = self.config.enabled
            self.detector.min_word_length = max(2, self.config.min_word_length)
            self.detector.reload_user_lists()
            log.info("Reloaded config and word lists")

        return {
            "running": True,
            "enabled": self.enabled,
            "pid": os.getpid(),
            "uptime_s": int(time.time() - self._started_at),
            "current_layout": self.layout_mgr.get_current_layout(),
            "gnome_sources": self.layout_mgr.get_sources(),
            "switch_method": self.layout_mgr.preferred_switch_method(),
            "model": self.detector.model_info,
            "keyboards": [d.name for d in self.monitor.keyboards],
            "pointers": [d.name for d in self.monitor.pointers],
            "permission_errors": len(self.monitor.permission_errors),
            "switch_count": self._switch_count,
            "recent_switches": list(self._recent_switches),
        }

    def run(self) -> None:
        self.monitor.scan(force=True)
        if not self.monitor.keyboards:
            if self.monitor.permission_errors:
                raise PermissionError(
                    "Input permission denied: "
                    + "; ".join(self.monitor.permission_errors[:3])
                )
            log.warning("No physical keyboards found yet; will keep watching for hotplug.")

        self._setup_ipc()
        self.running = True

        def _stop(signum, _frame):
            log.info("Received signal %d, shutting down...", signum)
            self.running = False

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)

        log.info(
            "autoswitch started | layout=%s | sources=%s | switch=%s | model=%s | keyboards=%s",
            self.layout_mgr.get_current_layout(),
            self.layout_mgr.get_sources(),
            self.layout_mgr.preferred_switch_method(),
            self.detector.model_info,
            [d.name for d in self.monitor.keyboards],
        )

        try:
            while self.running:
                extra = [self._ipc_sock.fileno()] if self._ipc_sock else []
                events, ready_extra = self.monitor.poll(extra_fds=extra, timeout=0.25)
                if events:
                    self.process_events(events)
                if ready_extra:
                    self._handle_ipc()
        finally:
            self._cleanup()
            log.info("autoswitch stopped.")
