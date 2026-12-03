# autoswitch — Agent Guidelines

## Local Issue Report Triage Workflow

When the user says they captured/added autoswitch reports (triggered via double-tap Right Ctrl, stored in `~/.config/autoswitch/reports.jsonl`):

1. **Inspect reports:**
   - Run `autoswitch reports` and `autoswitch reports show <id>` (or read `~/.config/autoswitch/reports.jsonl`) to inspect the captured raw keystroke timeline, decisions (`keep`, `switch`, `mid_word_switch`, `typo_fix`, etc.), and `CharGRU-LM` / `wordfreq` scores.
2. **Fix safely (zero false positives):**
   - Distinguish clean, high-confidence fixes from ambiguous/multi-edit typos that should intentionally stay untouched to avoid false corrections.
   - Add both positive regression tests and negative safety tests in `tests/` (replaying captured sequences when helpful).
3. **Verify:**
   - Run the full test suite:
     ```bash
     .runtime-venv/bin/python -m unittest discover -s tests -v
     ```
4. **Apply & clean up:**
   - Restart the running user daemon so changes take effect immediately:
     ```bash
     autoswitch restart
     ```
   - Clear **only** the processed reports using the highest ID you actually inspected so any newer reports captured while fixing are preserved:
     ```bash
     autoswitch reports clear --up-to <max_inspected_id>
     ```
   - Commit and push changes to `origin/main` when appropriate.
