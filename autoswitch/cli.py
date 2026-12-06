"""Command-line interface for autoswitch."""

from __future__ import annotations

import argparse
import json
import logging
import socket
import subprocess
import sys
from typing import Optional

from .config import (
    TOGGLE_HOTKEY_OPTIONS,
    Config,
    add_ignore_word,
    config_dir,
    control_socket_path,
    reports_path,
    toggle_hotkey_label,
)
from .detector import LanguageDetector
from .keycodes import string_to_keystrokes
from .reports import (
    annotate_report,
    clear_reports,
    format_report_detail,
    format_report_summary_line,
    load_reports,
)


def _send_ipc(cmd: str) -> Optional[dict]:
    sock_path = control_socket_path()
    if not sock_path.exists():
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(2.0)
            s.connect(str(sock_path))
            s.sendall((cmd + "\n").encode("utf-8"))
            data = b""
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                data += chunk
        return json.loads(data.decode("utf-8"))
    except Exception:
        return None


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = Config.load()
    if getattr(args, "no_typos", False):
        cfg.minor_typo_correction = False
    if getattr(args, "no_tray", False):
        cfg.tray_enabled = False
    verbose = args.verbose or cfg.verbose
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    from .daemon import AutoSwitchDaemon

    daemon = AutoSwitchDaemon(cfg)
    try:
        daemon.run()
    except (PermissionError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_test(args: argparse.Namespace) -> int:
    cfg = Config.load()
    det = LanguageDetector(min_word_length=cfg.min_word_length)
    words = args.text.split()
    for word in words:
        # Infer layout if not explicitly provided
        layout = args.layout
        if layout is None:
            has_heb = any("\u05d0" <= c <= "\u05ea" for c in word)
            layout = "il" if has_heb else "us"
        keys = string_to_keystrokes(word, layout)
        if keys is None:
            print(f"  {word!r:16s} [{layout}] -> (unmappable chars)")
            continue
        decision = det.detect(keys, layout, cfg.layouts)
        if decision is None:
            print(f"  {word!r:16s} [{layout}] -> KEEP")
        else:
            print(
                f"  {word!r:16s} [{decision.from_layout} -> {decision.to_layout}] "
                f"-> {decision.to_text!r} ({decision.reason})"
            )
    return 0


def _cmd_status(_args: argparse.Namespace) -> int:
    resp = _send_ipc("status")
    if resp is None:
        print("autoswitch is NOT running.")
        print("Start with: autoswitch start   (or run in foreground: autoswitch run -v)")
        return 1
    state = "ACTIVE" if resp["enabled"] else "PAUSED"
    typos = "ON" if resp.get("minor_typo_correction", True) else "OFF"
    hotkey = toggle_hotkey_label(str(resp.get("toggle_hotkey", "double_rshift")))
    report_hk = toggle_hotkey_label(str(resp.get("report_hotkey", "double_rctrl")))
    saved_reports = len(load_reports())
    print(f"Status:       {state} (pid {resp['pid']}, uptime {resp['uptime_s']}s)")
    print(f"Layout:       {resp['current_layout']} (sources: {', '.join(resp['gnome_sources'])})")
    print(f"Switch key:   {resp['switch_method']}")
    print(f"Toggle key:   {hotkey}")
    print(f"Report key:   {report_hk}")
    print(f"Typo fixes:   {typos}")
    print(f"Model:        {resp.get('model', 'unknown')}")
    print(f"Keyboards:    {', '.join(resp['keyboards']) or 'none'}")
    print(f"Switches:     {resp['switch_count']}")
    if saved_reports:
        print(f"Reports:      {saved_reports} saved ({reports_path()})")
    if resp["recent_switches"]:
        print("Recent:")
        for sw in resp["recent_switches"][:8]:
            print(
                f"  {sw['time']}  [{sw['from']}->{sw['to']}]  "
                f"{sw['from_text']!r} -> {sw['to_text']!r} ({sw['reason']})"
            )
    return 0


def _cmd_ipc(cmd: str) -> int:
    resp = _send_ipc(cmd)
    if resp is None:
        print("autoswitch daemon is not running.", file=sys.stderr)
        return 1
    state = "ACTIVE" if resp["enabled"] else "PAUSED"
    print(f"autoswitch: {state}")
    return 0


def _cmd_typos(args: argparse.Namespace) -> int:
    enabled = args.state == "on"
    cfg = Config.load()
    cfg.minor_typo_correction = enabled
    cfg.save()
    _send_ipc(f"typos {args.state}")
    print(f"Minor typo fixes: {'ON' if enabled else 'OFF'}")
    return 0


def _cmd_hotkey(args: argparse.Namespace) -> int:
    if args.hotkey == "list":
        cfg = Config.load()
        for hk_id, label in TOGGLE_HOTKEY_OPTIONS:
            mark = "*" if hk_id == cfg.toggle_hotkey else " "
            print(f"  {mark} {hk_id:15s} {label}")
        return 0
    cfg = Config.load()
    cfg.toggle_hotkey = args.hotkey
    cfg.manual_hotkey_enabled = args.hotkey != "none"
    cfg.save()
    _send_ipc(f"hotkey {args.hotkey}")
    print(f"Toggle key set to: {toggle_hotkey_label(args.hotkey)} ({args.hotkey})")
    return 0


def _cmd_report_hotkey(args: argparse.Namespace) -> int:
    if args.hotkey == "list":
        cfg = Config.load()
        for hk_id, label in TOGGLE_HOTKEY_OPTIONS:
            mark = "*" if hk_id == cfg.report_hotkey else " "
            print(f"  {mark} {hk_id:15s} {label}")
        return 0
    cfg = Config.load()
    cfg.report_hotkey = args.hotkey
    cfg.save()
    _send_ipc(f"report_hotkey {args.hotkey}")
    print(f"Report key set to: {toggle_hotkey_label(args.hotkey)} ({args.hotkey})")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    note = " ".join(args.note).strip()
    ipc_cmd = f"report {note}" if note else "report"
    resp = _send_ipc(ipc_cmd)
    if resp is None:
        print("autoswitch daemon is not running.", file=sys.stderr)
        return 1
    rep = resp.get("report") or {}
    rid = rep.get("id", "?")
    summary = rep.get("summary", "")
    print(f"Saved issue #{rid}: {summary}")
    if rep.get("note"):
        print(f"  Note: {rep['note']}")
    print(f"  File: {reports_path()}")
    return 0


def _cmd_reports(args: argparse.Namespace) -> int:
    action = getattr(args, "reports_action", None) or "list"
    if action == "list":
        items = load_reports()
        if not items:
            print(f"No saved reports in {reports_path()}")
            return 0
        print(f"Saved reports ({len(items)}) in {reports_path()}:")
        for r in items:
            print(format_report_summary_line(r))
        return 0
    if action == "show":
        items = load_reports()
        if not items:
            print("No saved reports.")
            return 1
        target_id = getattr(args, "id", None)
        if target_id is None:
            chosen = items[-1]
        else:
            chosen = next((r for r in items if r.get("id") == target_id), None)
        if chosen is None:
            print(f"Report #{target_id} not found.", file=sys.stderr)
            return 1
        print(format_report_detail(chosen))
        return 0
    if action == "note":
        note_text = " ".join(args.text).strip()
        target_id = getattr(args, "id", None)
        updated = annotate_report(note_text, report_id=target_id)
        if updated is None:
            print("No matching saved report found.", file=sys.stderr)
            return 1
        print(f"Updated report #{updated['id']} note: {updated['note']!r}")
        return 0
    if action == "clear":
        up_to = getattr(args, "up_to", None)
        removed = clear_reports(up_to_id=up_to)
        if up_to is not None:
            remaining = len(load_reports())
            print(f"Cleared {removed} report(s) up to #{up_to} ({remaining} remaining).")
        else:
            print(f"Cleared {removed} report(s).")
        return 0
    return 1


def _cmd_ignore(args: argparse.Namespace) -> int:
    for w in args.words:
        add_ignore_word(w)
        print(f"Added {w!r} to {config_dir() / 'ignore.txt'}")
    _send_ipc("reload")
    return 0


def _cmd_systemd(action: str) -> int:
    if not sys.platform.startswith("linux"):
        print(
            f"'autoswitch {action}' manages the Linux systemd service.\n"
            "On macOS/Windows, run in the foreground with: autoswitch run",
            file=sys.stderr,
        )
        return 1
    if action == "logs":
        return subprocess.call(["journalctl", "--user", "-u", "autoswitch.service", "-f", "-n", "40"])
    rc = subprocess.call(["systemctl", "--user", action, "autoswitch.service"])
    if rc == 0 and action in ("start", "restart"):
        print("autoswitch service is running.")
    elif rc == 0 and action == "stop":
        print("autoswitch service stopped.")
    return rc


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="autoswitch",
        description="Automatic keyboard layout switcher for Linux (Wayland/GNOME).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run the daemon in the foreground")
    p_run.add_argument("-v", "--verbose", action="store_true", help="Verbose debug logging")
    p_run.add_argument("--no-typos", action="store_true", help="Disable minor single-char typo fixes")
    p_run.add_argument("--no-tray", action="store_true", help="Run without taskbar / menu bar icon")

    p_test = sub.add_parser("test", help="Dry-run test the language detector on words")
    p_test.add_argument("text", help="Text to test (quote multiple words)")
    p_test.add_argument("-l", "--layout", choices=["us", "il"], default=None, help="Assume typed under this layout")

    sub.add_parser("status", help="Show running daemon status and recent switches")
    sub.add_parser("toggle", help="Pause or resume auto-switching")
    sub.add_parser("pause", help="Pause auto-switching")
    sub.add_parser("resume", help="Resume auto-switching")
    sub.add_parser("reload", help="Reload config and custom word lists")

    p_typos = sub.add_parser("typos", help="Enable or disable minor single-char typo fixes (opt-out)")
    p_typos.add_argument("state", choices=["on", "off"], help="Turn minor typo fixes on or off")

    hotkey_choices = [k for k, _ in TOGGLE_HOTKEY_OPTIONS] + ["list"]
    p_hk = sub.add_parser("hotkey", help="Customize the keyboard-only toggle key")
    p_hk.add_argument("hotkey", choices=hotkey_choices, help="Keyboard toggle key ID (or 'list')")

    p_rhk = sub.add_parser("report-hotkey", help="Customize the keyboard-only issue-capture key")
    p_rhk.add_argument("hotkey", choices=hotkey_choices, help="Keyboard report key ID (or 'list')")

    p_rep = sub.add_parser("report", help="Capture the last ~20s flight recorder as a local issue report")
    p_rep.add_argument("note", nargs="*", help="Optional note describing the issue")

    p_reps = sub.add_parser("reports", help="List, inspect, annotate, or clear saved local issue reports")
    rep_sub = p_reps.add_subparsers(dest="reports_action")
    rep_sub.add_parser("list", help="List saved issue reports")
    p_rep_show = rep_sub.add_parser("show", help="Show full details of a saved report (default: latest)")
    p_rep_show.add_argument("id", nargs="?", type=int, default=None, help="Report ID (defaults to latest)")
    p_rep_note = rep_sub.add_parser("note", help="Attach a note to the latest (or specified) report")
    p_rep_note.add_argument("text", nargs="+", help="Note text")
    p_rep_note.add_argument("--id", type=int, default=None, help="Report ID (defaults to latest)")
    p_rep_clear = rep_sub.add_parser("clear", help="Delete saved issue reports (all, or --up-to ID)")
    p_rep_clear.add_argument(
        "--up-to",
        type=int,
        default=None,
        help="Only remove reports with ID <= this value (preserves newer reports)",
    )

    p_ign = sub.add_parser("ignore", help="Never auto-switch the given word(s)")
    p_ign.add_argument("words", nargs="+", help="Word(s) to ignore")

    sub.add_parser("start", help="Start systemd user service")
    sub.add_parser("stop", help="Stop systemd user service")
    sub.add_parser("restart", help="Restart systemd user service")
    sub.add_parser("logs", help="Follow systemd user service logs")

    args = parser.parse_args(argv)
    cmd = args.command
    if cmd == "run":
        return _cmd_run(args)
    if cmd == "test":
        return _cmd_test(args)
    if cmd == "status":
        return _cmd_status(args)
    if cmd in ("toggle", "pause", "resume", "reload"):
        return _cmd_ipc(cmd)
    if cmd == "typos":
        return _cmd_typos(args)
    if cmd == "hotkey":
        return _cmd_hotkey(args)
    if cmd == "report-hotkey":
        return _cmd_report_hotkey(args)
    if cmd == "report":
        return _cmd_report(args)
    if cmd == "reports":
        return _cmd_reports(args)
    if cmd == "ignore":
        return _cmd_ignore(args)
    if cmd in ("start", "stop", "restart", "logs"):
        return _cmd_systemd(cmd)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
