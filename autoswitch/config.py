"""Configuration, persistent ignore/extra word lists, and runtime paths."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Set


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    p = Path(base) / "autoswitch"
    p.mkdir(parents=True, exist_ok=True)
    return p


def runtime_dir() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/autoswitch-{os.getuid()}"
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


def control_socket_path() -> Path:
    return runtime_dir() / "autoswitch.sock"


def reports_path() -> Path:
    return config_dir() / "reports.jsonl"


# Keyboard-only toggle hotkeys (shown in taskbar/tray menu and selectable via config/CLI)
TOGGLE_HOTKEY_OPTIONS: list[tuple[str, str]] = [
    ("double_rshift", "Double-tap Right Shift"),
    ("double_lshift", "Double-tap Left Shift"),
    ("double_rctrl", "Double-tap Right Ctrl"),
    ("double_lctrl", "Double-tap Left Ctrl"),
    ("double_ralt", "Double-tap Right Alt"),
    ("scrolllock", "Scroll Lock"),
    ("pause", "Pause / Break"),
    ("none", "Disabled (Tray only)"),
]
VALID_TOGGLE_HOTKEYS = {k for k, _ in TOGGLE_HOTKEY_OPTIONS}


def toggle_hotkey_label(hotkey_id: str) -> str:
    for k, label in TOGGLE_HOTKEY_OPTIONS:
        if k == hotkey_id:
            return label
    return hotkey_id


@dataclass
class Config:
    enabled: bool = True
    # Layouts to auto-switch between (matched against OS layout codes)
    layouts: list[str] = field(default_factory=lambda: ["us", "il"])
    # Minimum word length to auto-switch (2 is smart-gated; set to 3 to be even more conservative)
    min_word_length: int = 2
    # Live mid-word auto-switching in pass-through mode (switches as soon as prefix is unambiguous)
    mid_word_switch: bool = True
    # Brief idle-pause live correction in pass-through mode (ms; 0 to disable)
    idle_correction_ms: int = 350
    # Automatically switch to Latin ('us') before forwarding Ctrl/Alt letter shortcuts when in Hebrew
    switch_on_shortcut: bool = True
    # Opt-out: minimal single-char typo correction (repetition, adjacent swap, or omission)
    minor_typo_correction: bool = True
    # Customizable keyboard-only toggle hotkey (see TOGGLE_HOTKEY_OPTIONS)
    toggle_hotkey: str = "double_rshift"
    # Customizable keyboard-only issue-capture hotkey (saves rolling flight-recorder snapshot locally)
    report_hotkey: str = "double_rctrl"
    # Legacy flag kept for backwards compatibility with older config.json files
    manual_hotkey_enabled: bool = True
    manual_hotkey_window_ms: int = 380
    # Show taskbar / menu bar icon (Linux SNI, macOS NSStatusBar, Windows tray)
    tray_enabled: bool = True
    # Timing tuning (ms) for virtual keystroke injection
    key_delay_ms: float = 3.5
    pre_delete_settle_ms: float = 12.0
    switch_settle_ms: float = 25.0
    switch_timeout_ms: float = 300.0
    # Beep/log verbosity
    verbose: bool = False

    @classmethod
    def load(cls) -> "Config":
        path = config_dir() / "config.json"
        if not path.is_file():
            cfg = cls()
            cfg.save()
            return cfg
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return cls()
        cfg = cls()
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        if cfg.toggle_hotkey not in VALID_TOGGLE_HOTKEYS:
            cfg.toggle_hotkey = "double_rshift"
        if cfg.report_hotkey not in VALID_TOGGLE_HOTKEYS:
            cfg.report_hotkey = "double_rctrl"
        if not cfg.manual_hotkey_enabled and "toggle_hotkey" not in data:
            cfg.toggle_hotkey = "none"
        return cfg

    def save(self) -> None:
        path = config_dir() / "config.json"
        data = {
            "enabled": self.enabled,
            "layouts": self.layouts,
            "min_word_length": self.min_word_length,
            "mid_word_switch": self.mid_word_switch,
            "idle_correction_ms": self.idle_correction_ms,
            "switch_on_shortcut": self.switch_on_shortcut,
            "minor_typo_correction": self.minor_typo_correction,
            "toggle_hotkey": self.toggle_hotkey,
            "report_hotkey": self.report_hotkey,
            "manual_hotkey_enabled": self.toggle_hotkey != "none",
            "manual_hotkey_window_ms": self.manual_hotkey_window_ms,
            "tray_enabled": self.tray_enabled,
            "key_delay_ms": self.key_delay_ms,
            "pre_delete_settle_ms": self.pre_delete_settle_ms,
            "switch_settle_ms": self.switch_settle_ms,
            "switch_timeout_ms": self.switch_timeout_ms,
            "verbose": self.verbose,
        }
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _load_wordlist(filename: str) -> Set[str]:
    path = config_dir() / filename
    if not path.is_file():
        return set()
    words: Set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if w and not w.startswith("#"):
            words.add(w.lower())
    return words


def load_ignore_words() -> Set[str]:
    return _load_wordlist("ignore.txt")


def add_ignore_word(word: str) -> None:
    word = word.strip().lower()
    if not word:
        return
    existing = load_ignore_words()
    if word in existing:
        return
    path = config_dir() / "ignore.txt"
    with path.open("a", encoding="utf-8") as f:
        f.write(word + "\n")


def load_extra_words(layout: str) -> Set[str]:
    return _load_wordlist(f"{layout}_extra.txt")
