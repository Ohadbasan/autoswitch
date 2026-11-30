#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${HOME}/.local/bin"
VENV_DIR="${PROJECT_DIR}/.runtime-venv"
OS="$(uname -s)"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 not found." >&2
  if [[ "${OS}" == "Darwin" ]]; then
    echo "Install Python 3 via Homebrew (brew install python3) or https://python.org" >&2
  fi
  exit 1
fi

echo "==> Setting up Python runtime environment (${VENV_DIR})"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  if [[ "${OS}" == "Linux" ]]; then
    # Linux needs --system-site-packages so PyGObject (gi / IBus) is available
    if command -v uv >/dev/null 2>&1; then
      uv venv "${VENV_DIR}" --python "$(command -v python3)" --system-site-packages
      uv pip install --python "${VENV_DIR}/bin/python" numpy wordfreq
    else
      python3 -m venv --system-site-packages "${VENV_DIR}"
      "${VENV_DIR}/bin/pip" install --quiet numpy wordfreq
    fi
  else
    # macOS / other Unix: clean isolated venv (no system site-packages needed)
    if command -v uv >/dev/null 2>&1; then
      uv venv "${VENV_DIR}"
      uv pip install --python "${VENV_DIR}/bin/python" numpy wordfreq
    else
      python3 -m venv "${VENV_DIR}"
      "${VENV_DIR}/bin/pip" install --quiet numpy wordfreq
    fi
  fi
fi

echo "==> Installing autoswitch CLI to ${BIN_DIR}/autoswitch"
mkdir -p "${BIN_DIR}"
cat > "${BIN_DIR}/autoswitch" <<EOF
#!/usr/bin/env bash
export PYTHONPATH="${PROJECT_DIR}\${PYTHONPATH:+:\$PYTHONPATH}"
exec "${VENV_DIR}/bin/python" -m autoswitch "\$@"
EOF
chmod +x "${BIN_DIR}/autoswitch"

if [[ "${OS}" == "Linux" ]]; then
  SYSTEMD_DIR="${HOME}/.config/systemd/user"
  UDEV_RULE="/etc/udev/rules.d/70-autoswitch.rules"

  echo "==> Installing systemd user service to ${SYSTEMD_DIR}/autoswitch.service"
  mkdir -p "${SYSTEMD_DIR}"
  cat > "${SYSTEMD_DIR}/autoswitch.service" <<EOF
[Unit]
Description=Automatic keyboard layout switcher (autoswitch)
After=graphical-session.target
PartOf=graphical-session.target

[Service]
Type=simple
ExecStart=${BIN_DIR}/autoswitch run
Restart=on-failure
RestartSec=2

[Install]
WantedBy=graphical-session.target
EOF

  echo "==> Granting local user input/uinput access via udev (${UDEV_RULE})"
  echo "    (Needs sudo once so autoswitch can read keyboards without running as root.)"
  sudo tee "${UDEV_RULE}" > /dev/null <<'EOF'
# Allow the active desktop session user to read keyboards/mice and use uinput for autoswitch
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_MOUSE}=="1", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_TOUCHPAD}=="1", TAG+="uaccess"
SUBSYSTEM=="misc", KERNEL=="uinput", TAG+="uaccess"
EOF

  sudo udevadm control --reload-rules
  sudo udevadm trigger --subsystem-match=input --action=change
  sudo udevadm trigger --subsystem-match=misc --sysname-match=uinput --action=change

  echo "==> Enabling and starting autoswitch.service"
  systemctl --user daemon-reload
  systemctl --user enable --now autoswitch.service
  sleep 0.6
  "${BIN_DIR}/autoswitch" status || true
elif [[ "${OS}" == "Darwin" ]]; then
  # macOS does not include ~/.local/bin in PATH by default; symlink into Homebrew bin if writable
  LINKED_PATH=""
  if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
    for candidate in /opt/homebrew/bin /usr/local/bin; do
      if [[ -d "${candidate}" && -w "${candidate}" && ":${PATH}:" == *":${candidate}:"* ]]; then
        ln -sf "${BIN_DIR}/autoswitch" "${candidate}/autoswitch"
        LINKED_PATH="${candidate}/autoswitch"
        echo "==> Linked ${LINKED_PATH} -> ${BIN_DIR}/autoswitch"
        break
      fi
    done
  fi

  echo ""
  echo "Installed! On macOS:"
  echo "  1. Grant Accessibility permission to your terminal (System Settings -> Privacy & Security -> Accessibility)."
  if [[ -n "${LINKED_PATH}" || ":${PATH}:" == *":${BIN_DIR}:"* ]]; then
    echo "  2. Run: autoswitch run"
  else
    echo "  2. Run: ${BIN_DIR}/autoswitch run"
    echo "     (Or add to ~/.zshrc: export PATH=\"\$HOME/.local/bin:\$PATH\")"
  fi
else
  echo "Installed CLI at ${BIN_DIR}/autoswitch. Run: ${BIN_DIR}/autoswitch run"
fi

echo ""
echo "Try typing 'akuo ' in English layout or 'יקךךם ' in Hebrew layout."
echo "Double-tap Right Shift anytime to toggle autoswitch on or off."
