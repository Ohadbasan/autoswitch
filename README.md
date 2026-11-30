# autoswitch

Never switch your keyboard language again.

**Live demo & docs:** [autoswitch.uriv.me](https://autoswitch.uriv.me)

`autoswitch` runs 100% locally in the background and uses a **0.5ms neural character language model (`CharGRU-LM`) + `wordfreq`** (zero hard-coded word lists) to detect when you're typing on the wrong keyboard layout (`us` ↔ `il`). On word boundary, it deletes the mistyped characters, switches your OS layout, and replays the exact physical keystrokes — including mid-sentence bilingual switching and multi-word prefix back-correction.

## Features

- **Model-based language identification (zero hard-coded word lists):**
  - Pre-trained PyTorch Character-level GRU Language Models (`models/char_lm_en.npz`, `models/char_lm_he.npz`, 668 KB total) running in pure NumPy at **~0.5ms/word**.
  - Combined with `wordfreq` real multi-corpus Zipf probabilities (Wikipedia, Reddit, Twitter, OpenSubtitles, News, Books, Web).
  - Naturally learns slang, capitalization, layout-specific punctuation (`,`↔`ת`, `.`↔`ץ`, `/`↔`.`, `'`↔`,`, `q`↔`/`, `w`↔`'`), Hebrew final-letter distributions, and typos/OOV names.
- **Mid-sentence & multi-word prefix switching:**
  - Seamlessly handles bilingual sentences like `אני עובד על github עכשיו` or `I love שלום today`.
  - Automatically back-corrects ambiguous/short prefixes once the next word confirms the switch (e.g. `ן ךםםלד` → `i looks`, `cut bcsue` → `בוא נבדוק`, `דם ן איןמל` → `so i think`).
- **Fast-typing & rollover safe:** Tracks intra-batch rollover keys and briefly holds `EVIOCGRAB` on Linux (~50ms) so fast typing never collides with Backspaces or layout switches.
- **Cross-platform (Linux, macOS, Windows):**
  - **Linux (GNOME Wayland):** Native `evdev` + `uinput` + live `IBus` (with USB/Bluetooth keyboard hotplugging).
  - **macOS:** Native `CoreGraphics` `CGEventTap` + Carbon `TIS` direct input-source switching (`ctypes`, zero extra deps).
  - **Windows:** Native Win32 `WH_KEYBOARD_LL` + `SendInput` + direct `WM_INPUTLANGCHANGEREQUEST` (`ctypes`, zero extra deps).
- **Double-tap Right Shift:** Instantly toggles `autoswitch` on / off (pause / resume, with a brief desktop notification on Linux).

## Install

### Linux (Ubuntu / GNOME Wayland)
```bash
git clone https://github.com/uriva/autoswitch.git
cd autoswitch
./install.sh
```
This sets up a local Python venv (`numpy` + `wordfreq`), installs `~/.local/bin/autoswitch`, adds a `70-autoswitch.rules` udev rule (no logout needed, daemon runs unprivileged), and enables `autoswitch.service`.

### macOS
```bash
git clone https://github.com/uriva/autoswitch.git
cd autoswitch
./install.sh
autoswitch run
```
Grant Accessibility permission to your terminal in **System Settings → Privacy & Security → Accessibility**. If macOS asks to **Quit & Reopen** Terminal, reopen it and run `autoswitch run` again (keep that Terminal window open or minimized while using it). Make sure your Hebrew input source is standard **Hebrew** or **Hebrew - PC** (not Hebrew - QWERTY).

### Windows
```powershell
git clone https://github.com/uriva/autoswitch.git
cd autoswitch
pip install numpy wordfreq
python -m autoswitch run
```
No administrator privileges required.

## CLI Commands

```bash
autoswitch status             # Live daemon status, keyboards, and recent switches
autoswitch toggle             # Pause or resume auto-switching
autoswitch ignore <word>      # Never auto-switch a specific word
autoswitch test "akuo ,usv/"  # Dry-run test model scores offline
autoswitch logs               # Follow systemd user service logs (Linux)
autoswitch restart            # Restart systemd user service (Linux)
```

## Development & Tests

```bash
python3 -m unittest discover -s tests -v
```

### Retraining the Neural Models
```bash
pip install torch numpy wordfreq
python3 -m autoswitch.train_model
```

## Uninstall

### Linux
```bash
cd autoswitch
./uninstall.sh          # stops service, removes systemd unit, CLI wrapper, and udev rule
./uninstall.sh --purge  # also removes ~/.config/autoswitch and .runtime-venv
```
Then optionally `rm -rf autoswitch` to remove the cloned repo.

### macOS
```bash
cd autoswitch
./uninstall.sh --purge
```
Optionally revoke Accessibility permission for your terminal in **System Settings → Privacy & Security → Accessibility**, and delete the cloned `autoswitch` folder.

### Windows
Stop `python -m autoswitch run` (`Ctrl+C`), optionally `pip uninstall numpy wordfreq`, and delete the cloned `autoswitch` folder (plus `%USERPROFILE%\.config\autoswitch` if present).

## Landing Page

The minimal landing page at [autoswitch.uriv.me](https://autoswitch.uriv.me) lives in `site/` and deploys to Cloudflare Workers via `wrangler.jsonc`:

```bash
npx wrangler deploy
```

## License

MIT — see [LICENSE](LICENSE).
