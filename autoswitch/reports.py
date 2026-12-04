"""In-memory rolling flight recorder and local JSONL issue report storage."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Set, Tuple

from .config import reports_path
from .keycodes import KeyStroke, keycode_name, render_keystrokes

MAX_RAW_EVENTS = 480
MAX_DECISIONS = 80
CAPTURE_WINDOW_S = 60.0


@dataclass(frozen=True)
class RecordedEvent:
    timestamp: float
    code: int
    value: int
    layout: Optional[str]
    shift: bool
    mods: Tuple[int, ...]
    is_pointer: bool = False


@dataclass
class RecordedDecision:
    timestamp: float
    wall_time: str
    kind: str
    from_layout: str
    to_layout: str
    from_text: str
    to_text: str
    reason: str
    context_words: int = 0
    word_keys: Optional[List[Tuple[int, bool]]] = None
    trigger: Optional[Tuple[int, bool]] = None
    extra: Optional[Dict[str, Any]] = None


class FlightRecorder:
    """Purely in-memory ring buffer of recent keystrokes and autoswitch decisions.

    Nothing is written to disk until the user explicitly triggers an issue capture.
    """

    def __init__(
        self,
        max_events: int = MAX_RAW_EVENTS,
        max_decisions: int = MAX_DECISIONS,
        window_s: float = CAPTURE_WINDOW_S,
    ) -> None:
        self.window_s = window_s
        self._events: Deque[RecordedEvent] = deque(maxlen=max_events)
        self._decisions: Deque[RecordedDecision] = deque(maxlen=max_decisions)

    def record_event(
        self,
        code: int,
        value: int,
        layout: Optional[str],
        shift: bool,
        mods: Iterable[int],
        timestamp: Optional[float] = None,
        is_pointer: bool = False,
    ) -> None:
        ts = time.monotonic() if timestamp is None else timestamp
        self._events.append(
            RecordedEvent(
                timestamp=ts,
                code=code,
                value=value,
                layout=layout,
                shift=shift,
                mods=tuple(sorted(mods)),
                is_pointer=is_pointer,
            )
        )

    def record_decision(
        self,
        kind: str,
        from_layout: str,
        to_layout: str,
        from_text: str,
        to_text: str,
        reason: str,
        *,
        context_words: int = 0,
        word_keys: Optional[List[KeyStroke]] = None,
        trigger: Optional[KeyStroke] = None,
        extra: Optional[Dict[str, Any]] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        ts = time.monotonic() if timestamp is None else timestamp
        self._decisions.append(
            RecordedDecision(
                timestamp=ts,
                wall_time=time.strftime("%H:%M:%S"),
                kind=kind,
                from_layout=from_layout,
                to_layout=to_layout,
                from_text=from_text,
                to_text=to_text,
                reason=reason,
                context_words=context_words,
                word_keys=[(ks.code, ks.shift) for ks in word_keys] if word_keys else None,
                trigger=(trigger.code, trigger.shift) if trigger is not None else None,
                extra=dict(extra) if extra else None,
            )
        )

    def build_snapshot(
        self,
        *,
        source: str,
        note: str,
        current_layout: Optional[str],
        state: Dict[str, Any],
        score_keys_fn: Optional[Callable[[List[KeyStroke]], Dict[str, Dict[str, Any]]]] = None,
        strip_trailing_key: Optional[int] = None,
        strip_max_events: int = 4,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        now_ts = time.monotonic() if now is None else now
        cutoff = now_ts - self.window_s

        recent_events = [e for e in self._events if e.timestamp >= cutoff]
        if strip_trailing_key is not None and recent_events:
            stripped = 0
            while (
                recent_events
                and stripped < strip_max_events
                and recent_events[-1].code == strip_trailing_key
            ):
                recent_events.pop()
                stripped += 1

        recent_decisions = [d for d in self._decisions if d.timestamp >= cutoff]

        t0_candidates: List[float] = []
        if recent_events:
            t0_candidates.append(recent_events[0].timestamp)
        if recent_decisions:
            t0_candidates.append(recent_decisions[0].timestamp)
        t0 = min(t0_candidates) if t0_candidates else now_ts

        initial_layout = current_layout
        for ev in recent_events:
            if ev.layout:
                initial_layout = ev.layout
                break

        events_out: List[Dict[str, Any]] = []
        for ev in recent_events:
            item: Dict[str, Any] = {
                "dt_ms": int(round((ev.timestamp - t0) * 1000.0)),
                "code": ev.code,
                "name": keycode_name(ev.code),
                "val": ev.value,
                "layout": ev.layout,
                "shift": ev.shift,
                "mods": [keycode_name(m) for m in ev.mods],
            }
            if ev.is_pointer:
                item["is_pointer"] = True
            events_out.append(item)

        decisions_out: List[Dict[str, Any]] = []
        for dec in recent_decisions:
            d_item: Dict[str, Any] = {
                "dt_ms": int(round((dec.timestamp - t0) * 1000.0)),
                "time": dec.wall_time,
                "kind": dec.kind,
                "from_layout": dec.from_layout,
                "to_layout": dec.to_layout,
                "from_text": dec.from_text,
                "to_text": dec.to_text,
                "reason": dec.reason,
                "context_words": dec.context_words,
            }
            if dec.trigger is not None:
                d_item["trigger"] = {
                    "code": dec.trigger[0],
                    "name": keycode_name(dec.trigger[0]),
                    "shift": dec.trigger[1],
                }
            if dec.word_keys:
                d_item["word_keys"] = [[c, s] for c, s in dec.word_keys]
                if score_keys_fn is not None:
                    try:
                        ks_list = [KeyStroke(c, s) for c, s in dec.word_keys]
                        scores = score_keys_fn(ks_list)
                        if scores:
                            d_item["scores"] = scores
                    except Exception:
                        pass
            if dec.extra:
                d_item["extra"] = dec.extra
            decisions_out.append(d_item)

        # Also score the active in-progress word buffer if present
        buf_keys_raw = state.get("word_buf_keys") or []
        if buf_keys_raw and score_keys_fn is not None:
            try:
                ks_buf = [KeyStroke(int(c), bool(s)) for c, s in buf_keys_raw]
                buf_scores = score_keys_fn(ks_buf)
                if buf_scores:
                    state = dict(state)
                    state["word_buf_scores"] = buf_scores
            except Exception:
                pass

        summary = _build_summary(decisions_out, state, current_layout)

        return {
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": source,
            "note": note.strip(),
            "summary": summary,
            "initial_layout": initial_layout,
            "current_layout": current_layout,
            "window_s": self.window_s,
            "state": state,
            "decisions": decisions_out,
            "events": events_out,
        }


def _recent_phrase_preview(
    decisions: List[Dict[str, Any]],
    state: Dict[str, Any],
    current_layout: Optional[str],
    max_words: int = 8,
    max_chars: int = 64,
) -> str:
    """Reconstruct a concise preview of the recent typed phrase from captured decisions + active buffer."""
    words: List[str] = []
    prev_kind = ""
    for dec in decisions:
        kind = str(dec.get("kind", ""))
        if kind in ("shortcut_switch", "double_space_fix", "hebrew_comma", "typo_undo"):
            continue
        extra = dec.get("extra") or {}
        ft = str(dec.get("from_text") or "").strip()
        tt = str(dec.get("to_text") or "").strip()
        tok = tt or ft
        if not tok:
            continue
        if kind == "keep" and prev_kind in ("mid_word_switch", "idle_typo_fix", "idle_switch") and words:
            if tok == words[-1] or tok.startswith(words[-1]):
                words[-1] = tok
                prev_kind = kind
                continue
        if extra.get("replaced_prev_word") and words:
            words.pop()
        elif kind in ("switch", "mid_word_switch", "seq_switch") and " " in ft and words:
            ft_parts = ft.split()
            n_back = len(ft_parts) - 1
            if n_back > 0 and len(words) >= n_back and words[-n_back:] == ft_parts[:n_back]:
                del words[-n_back:]
        words.extend(tok.split())
        prev_kind = kind

    buf_rendered = state.get("word_buf_rendered") or {}
    buf_txt = ""
    if current_layout and buf_rendered.get(current_layout):
        buf_txt = str(buf_rendered[current_layout]).strip()
    elif buf_rendered:
        buf_txt = str(next(iter(buf_rendered.values()))).strip()
    if buf_txt:
        if prev_kind in ("mid_word_switch", "idle_typo_fix", "idle_switch") and words and buf_txt.startswith(words[-1]):
            words[-1] = buf_txt
        else:
            words.append(buf_txt)

    if not words:
        return ""
    clipped = len(words) > max_words
    tail = words[-max_words:]
    joined = " ".join(tail)
    while len(joined) > max_chars and len(tail) > 1:
        tail = tail[1:]
        clipped = True
        joined = " ".join(tail)
    if len(joined) > max_chars:
        joined = joined[-(max_chars - 1) :]
        clipped = True
    return ("…" + joined) if clipped else joined


def _build_summary(
    decisions: List[Dict[str, Any]],
    state: Dict[str, Any],
    current_layout: Optional[str],
) -> str:
    phrase = _recent_phrase_preview(decisions, state, current_layout)
    # Prefer the most recent action/decision (switch, typo, keep, etc.) alongside recent phrase context
    if decisions:
        last = decisions[-1]
        kind = last["kind"]
        fl = last["from_layout"]
        tl = last["to_layout"]
        ft = last["from_text"]
        tt = last["to_text"]
        reason = last["reason"]
        if kind in (
            "switch",
            "mid_word_switch",
            "idle_switch",
            "typo_fix",
            "idle_typo_fix",
            "hebrew_comma",
            "double_space_fix",
            "shortcut_switch",
        ):
            arrow = f"{fl}->{tl}" if fl != tl else fl
            if phrase and phrase != tt:
                return f'[{arrow}] "{phrase}" ({ft!r} -> {tt!r})'
            return f"[{arrow}] {ft!r} -> {tt!r} ({kind}: {reason})"
        if kind == "keep":
            if phrase and phrase != ft:
                return f'[{fl}] "{phrase}"'
            return f"[{fl}] kept {ft!r}"
        if phrase:
            return f'[{fl}] "{phrase}" ({kind}: {reason})'
        return f"[{fl}] {kind}: {ft!r} ({reason})"

    buf_rendered = state.get("word_buf_rendered") or {}
    if current_layout and buf_rendered.get(current_layout):
        return f"[{current_layout}] buffer {buf_rendered[current_layout]!r}"
    if buf_rendered:
        first_lay, first_txt = next(iter(buf_rendered.items()))
        return f"[{first_lay}] buffer {first_txt!r}"
    return f"[{current_layout or '?'}] no recent words"


def load_reports(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    target = reports_path() if path is None else path
    if not target.is_file():
        return []
    items: List[Dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                items.append(obj)
        except json.JSONDecodeError:
            continue
    return items


def _write_reports_atomic(reports: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reports)
    tmp.write_text(content, encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def append_report(snapshot: Dict[str, Any], path: Optional[Path] = None) -> Dict[str, Any]:
    target = reports_path() if path is None else path
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = load_reports(target)
    next_id = max((int(r.get("id", 0)) for r in existing), default=0) + 1
    record = {"id": next_id, **snapshot}
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return record


def annotate_report(
    note: str,
    report_id: Optional[int] = None,
    path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    target = reports_path() if path is None else path
    reports = load_reports(target)
    if not reports:
        return None
    chosen: Optional[Dict[str, Any]] = None
    if report_id is None:
        chosen = reports[-1]
    else:
        for r in reports:
            if r.get("id") == report_id:
                chosen = r
                break
    if chosen is None:
        return None
    chosen["note"] = note.strip()
    _write_reports_atomic(reports, target)
    return chosen


def clear_reports(
    path: Optional[Path] = None,
    up_to_id: Optional[int] = None,
) -> int:
    target = reports_path() if path is None else path
    existing = load_reports(target)
    if up_to_id is None:
        count = len(existing)
        try:
            target.unlink()
        except FileNotFoundError:
            pass
        return count

    remaining = [r for r in existing if int(r.get("id", 0)) > up_to_id]
    removed = len(existing) - len(remaining)
    if not remaining:
        try:
            target.unlink()
        except FileNotFoundError:
            pass
    elif removed > 0:
        _write_reports_atomic(remaining, target)
    return removed


def format_report_summary_line(report: Dict[str, Any]) -> str:
    rid = report.get("id", "?")
    ts = str(report.get("captured_at", ""))[-8:]
    summary = str(report.get("summary", ""))
    note = str(report.get("note", "")).strip()
    n_ev = len(report.get("events") or [])
    n_dec = len(report.get("decisions") or [])
    line = f"  #{rid:<3} {ts}  {summary}  ({n_dec} dec, {n_ev} ev)"
    if note:
        line += f"  note: {note!r}"
    return line


def format_report_detail(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"Report #{report.get('id', '?')}  ({report.get('captured_at', '')})")
    lines.append(f"  Source:   {report.get('source', '')}")
    lines.append(f"  Summary:  {report.get('summary', '')}")
    if report.get("note"):
        lines.append(f"  Note:     {report['note']}")
    lines.append(
        f"  Layout:   initial={report.get('initial_layout')} -> current={report.get('current_layout')}"
    )
    st = report.get("state") or {}
    buf_rend = st.get("word_buf_rendered") or {}
    if buf_rend:
        lines.append(
            f"  Buffer:   {buf_rend}  (poisoned={st.get('buf_poisoned', False)})"
        )
    decisions = report.get("decisions") or []
    if decisions:
        lines.append("  Decisions:")
        for d in decisions:
            fl = d.get("from_layout", "?")
            tl = d.get("to_layout", "?")
            arrow = f"{fl}->{tl}" if fl != tl else fl
            lines.append(
                f"    +{d.get('dt_ms', 0):>5}ms  [{arrow}] {d.get('kind')}: "
                f"{d.get('from_text')!r} -> {d.get('to_text')!r} "
                f"({d.get('reason')}, ctx={d.get('context_words', 0)})"
            )
            scores = d.get("scores") or {}
            if scores:
                parts = [
                    f"{lay}={sc.get('text')!r}(lm={sc.get('lm'):.2f}, z={sc.get('zipf'):.2f}, tot={sc.get('total'):.2f})"
                    for lay, sc in scores.items()
                ]
                lines.append("             scores: " + " | ".join(parts))
    events = report.get("events") or []
    if events:
        down_keys = [
            f"{e.get('name')}@{e.get('dt_ms')}ms[{e.get('layout')}]"
            for e in events
            if e.get("val") == 1
        ]
        lines.append(f"  Keydowns ({len(down_keys)} of {len(events)} raw events):")
        lines.append("    " + " ".join(down_keys))
    return "\n".join(lines)
