"""Command-line interface for autoswitch."""

from __future__ import annotations

import argparse
import json
import logging
import socket
import subprocess
import sys
from typing import Optional

from .config import Config, add_ignore_word, config_dir, control_socket_path
from .detector import LanguageDetector
from .keycodes import string_to_keystrokes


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
    except PermissionError as exc:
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
    print(f"Status:       {state} (pid {resp['pid']}, uptime {resp['uptime_s']}s)")
    print(f"Layout:       {resp['current_layout']} (sources: {', '.join(resp['gnome_sources'])})")
    print(f"Switch key:   {resp['switch_method']}")
    print(f"Model:        {resp.get('model', 'unknown')}")
    print(f"Keyboards:    {', '.join(resp['keyboards']) or 'none'}")
    print(f"Switches:     {resp['switch_count']}")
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

    p_test = sub.add_parser("test", help="Dry-run test the language detector on words")
    p_test.add_argument("text", help="Text to test (quote multiple words)")
    p_test.add_argument("-l", "--layout", choices=["us", "il"], default=None, help="Assume typed under this layout")

    sub.add_parser("status", help="Show running daemon status and recent switches")
    sub.add_parser("toggle", help="Pause or resume auto-switching")
    sub.add_parser("pause", help="Pause auto-switching")
    sub.add_parser("resume", help="Resume auto-switching")
    sub.add_parser("reload", help="Reload config and custom word lists")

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
    if cmd == "ignore":
        return _cmd_ignore(args)
    if cmd in ("start", "stop", "restart", "logs"):
        return _cmd_systemd(cmd)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
