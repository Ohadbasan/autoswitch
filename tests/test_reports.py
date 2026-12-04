"""Tests for the rolling flight recorder, double-tap Right Ctrl capture, and local reports CLI."""

from __future__ import annotations

import io
import os
import stat
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from autoswitch import cli
from autoswitch.config import Config
from autoswitch.daemon import AutoSwitchDaemon
from autoswitch.detector import LanguageDetector
from autoswitch.keycodes import (
    KEY_C,
    KEY_PAUSE,
    KEY_RIGHTCTRL,
    KEY_RIGHTSHIFT,
    KEY_SPACE,
    string_to_keystrokes,
)
from autoswitch.reports import (
    FlightRecorder,
    annotate_report,
    append_report,
    clear_reports,
    format_report_detail,
    format_report_summary_line,
    load_reports,
)
from tests.test_daemon import SimulatedPassthroughDesktop, _tap_keystrokes


class TestIssueReporting(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = LanguageDetector(min_word_length=2)

    def _make_daemon(
        self, initial_layout: str = "us", reports_file: Path | None = None
    ) -> tuple[SimulatedPassthroughDesktop, AutoSwitchDaemon]:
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
        daemon = AutoSwitchDaemon(
            cfg,
            layout_mgr=desktop,
            detector=self.detector,
            monitor=desktop,
            vkbd=desktop,
        )
        daemon._reports_path = reports_file
        return desktop, daemon

    def test_double_tap_right_ctrl_captures_report_with_decisions_and_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            desktop, daemon = self._make_daemon("us", reports_file=rpath)

            # Type an English word (KEEP) followed by mistyped Hebrew word (SWITCH)
            evs = _tap_keystrokes(desktop, string_to_keystrokes("hello", "us"), trailing_space=True)
            evs += _tap_keystrokes(desktop, string_to_keystrokes("akuo", "us"), trailing_space=True)
            daemon.process_events(evs)
            self.assertEqual(desktop.text, "hello שלום ")

            # Double-tap Right Ctrl to capture the issue locally
            for _ in range(2):
                daemon.process_events([
                    desktop.physical_event(KEY_RIGHTCTRL, 1),
                    desktop.physical_event(KEY_RIGHTCTRL, 0),
                ])

            # Daemon must still be enabled (toggle key is double_rshift, not double_rctrl)
            self.assertTrue(daemon.enabled)

            reports = load_reports(rpath)
            self.assertEqual(len(reports), 1)
            rep = reports[0]
            self.assertEqual(rep["id"], 1)
            self.assertEqual(rep["source"], "Double-tap Right Ctrl")
            self.assertEqual(rep["initial_layout"], "us")
            self.assertEqual(rep["current_layout"], "il")

            # Trailing Right Ctrl tap events must be stripped from captured timeline
            self.assertTrue(rep["events"])
            self.assertNotEqual(rep["events"][-1]["code"], KEY_RIGHTCTRL)

            # Both KEEP ('hello') and switch ('akuo' -> 'שלום') must be recorded with model scores
            kinds = [d["kind"] for d in rep["decisions"]]
            self.assertIn("keep", kinds)
            self.assertTrue(any(k in ("switch", "mid_word_switch") for k in kinds))
            keep_dec = next(d for d in rep["decisions"] if d["kind"] == "keep")
            self.assertEqual(keep_dec["from_text"], "hello")
            self.assertIn("scores", keep_dec)
            self.assertIn("us", keep_dec["scores"])
            self.assertIn("il", keep_dec["scores"])

            # Summary should show the recent multi-word phrase, not just a single word
            self.assertIn("hello שלום", rep["summary"])

            # Report file should be private (0o600) on POSIX systems
            if os.name == "posix":
                mode = stat.S_IMODE(os.stat(rpath).st_mode)
                self.assertEqual(mode, 0o600)

            # Replayability: replaying captured raw events from initial_layout reproduces the output
            desktop_replay, daemon_replay = self._make_daemon(
                rep["initial_layout"], reports_file=Path(tmp) / "replay.jsonl"
            )
            replay_evs = [
                desktop_replay.physical_event(e["code"], e["val"])
                for e in rep["events"]
            ]
            daemon_replay.process_events(replay_evs)
            self.assertEqual(desktop_replay.text, desktop.text)
            self.assertEqual(desktop_replay.layout, desktop.layout)

    def test_right_ctrl_chord_does_not_trigger_report_capture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            desktop, daemon = self._make_daemon("us", reports_file=rpath)

            # Pressing RightCtrl+C twice must NEVER count as double-tap Right Ctrl
            for _ in range(2):
                daemon.process_events([
                    desktop.physical_event(KEY_RIGHTCTRL, 1),
                    desktop.physical_event(KEY_C, 1),
                    desktop.physical_event(KEY_C, 0),
                    desktop.physical_event(KEY_RIGHTCTRL, 0),
                ])

            self.assertEqual(load_reports(rpath), [])

    def test_single_key_report_hotkey_disabled_and_collision_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            desktop, daemon = self._make_daemon("us", reports_file=rpath)

            # Configure single-key Pause as report hotkey
            daemon.set_report_hotkey("pause")
            daemon.process_events([
                desktop.physical_event(KEY_PAUSE, 1),
                desktop.physical_event(KEY_PAUSE, 0),
            ])
            self.assertEqual(len(load_reports(rpath)), 1)
            # Pause key must be swallowed, never forwarded to the focused app
            self.assertEqual(desktop.text, "")

            # If toggle_hotkey collides with report_hotkey, toggle wins and no extra report is saved
            daemon.set_toggle_hotkey("pause")
            daemon.process_events([
                desktop.physical_event(KEY_PAUSE, 1),
                desktop.physical_event(KEY_PAUSE, 0),
            ])
            self.assertFalse(daemon.enabled)
            self.assertEqual(len(load_reports(rpath)), 1)

            # Disabled report hotkey ('none') captures nothing
            daemon.set_toggle_hotkey("double_rshift")
            daemon.set_report_hotkey("none")
            for _ in range(2):
                daemon.process_events([
                    desktop.physical_event(KEY_RIGHTCTRL, 1),
                    desktop.physical_event(KEY_RIGHTCTRL, 0),
                ])
            self.assertEqual(len(load_reports(rpath)), 1)

    def test_flight_recorder_window_and_storage_helpers(self) -> None:
        rec = FlightRecorder(window_s=10.0)
        rec.record_event(KEY_C, 1, "us", False, [], timestamp=100.0)
        rec.record_event(KEY_SPACE, 1, "us", False, [], timestamp=115.0)
        snap = rec.build_snapshot(
            source="test",
            note="",
            current_layout="us",
            state={"word_buf_keys": [], "word_buf_rendered": {}},
            now=120.0,
        )
        # Event at t=100.0 is outside the 10s window (cutoff=110.0)
        self.assertEqual(len(snap["events"]), 1)
        self.assertEqual(snap["events"][0]["code"], KEY_SPACE)
        self.assertEqual(snap["events"][0]["dt_ms"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            r1 = append_report(snap, path=rpath)
            r2 = append_report(snap, path=rpath)
            self.assertEqual(r1["id"], 1)
            self.assertEqual(r2["id"], 2)

            updated = annotate_report("missed switch here", path=rpath)
            self.assertIsNotNone(updated)
            assert updated is not None
            self.assertEqual(updated["id"], 2)
            self.assertEqual(updated["note"], "missed switch here")

            updated1 = annotate_report("first note", report_id=1, path=rpath)
            assert updated1 is not None
            self.assertEqual(updated1["note"], "first note")

            loaded = load_reports(rpath)
            self.assertEqual(loaded[0]["note"], "first note")
            self.assertEqual(loaded[1]["note"], "missed switch here")

            # Formatters run cleanly without error
            self.assertIn("#2", format_report_summary_line(loaded[1]))
            self.assertIn("missed switch here", format_report_detail(loaded[1]))

            # Partial clear (--up-to) preserves newer reports
            removed_partial = clear_reports(path=rpath, up_to_id=1)
            self.assertEqual(removed_partial, 1)
            remaining = load_reports(rpath)
            self.assertEqual([r["id"] for r in remaining], [2])

            removed = clear_reports(path=rpath)
            self.assertEqual(removed, 1)
            self.assertEqual(load_reports(rpath), [])

    def test_cli_reports_list_show_note_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "reports.jsonl"
            for summary in ("[us] kept 'foo'", "[us] kept 'bar'"):
                append_report(
                    {
                        "captured_at": "2026-12-03T12:00:00",
                        "source": "Double-tap Right Ctrl",
                        "note": "",
                        "summary": summary,
                        "initial_layout": "us",
                        "current_layout": "us",
                        "window_s": 20.0,
                        "state": {},
                        "decisions": [],
                        "events": [],
                    },
                    path=rpath,
                )

            with patch("autoswitch.cli.reports_path", return_value=rpath), patch(
                "autoswitch.reports.reports_path", return_value=rpath
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["reports"])
                self.assertEqual(rc, 0)
                self.assertIn("#1", buf.getvalue())
                self.assertIn("kept 'foo'", buf.getvalue())

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["reports", "note", "should", "have", "switched", "--id", "1"])
                self.assertEqual(rc, 0)
                self.assertIn("should have switched", buf.getvalue())

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["reports", "show", "1"])
                self.assertEqual(rc, 0)
                self.assertIn("Report #1", buf.getvalue())
                self.assertIn("should have switched", buf.getvalue())

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["reports", "clear", "--up-to", "1"])
                self.assertEqual(rc, 0)
                self.assertIn("Cleared 1 report(s) up to #1 (1 remaining).", buf.getvalue())
                self.assertEqual([r["id"] for r in load_reports(rpath)], [2])

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["reports", "clear"])
                self.assertEqual(rc, 0)
                self.assertIn("Cleared 1", buf.getvalue())
                self.assertEqual(load_reports(rpath), [])


if __name__ == "__main__":
    unittest.main()
