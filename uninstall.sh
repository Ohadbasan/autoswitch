#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PURGE=false
if [[ "${1:-}" == "--purge" ]]; then
  PURGE=true
fi

OS="$(uname -s)"

if [[ "${OS}" == "Linux" ]]; then
  echo "==> Stopping and disabling autoswitch.service"
  systemctl --user disable --now autoswitch.service 2>/dev/null || true
  rm -f "${HOME}/.config/systemd/user/autoswitch.service"
  systemctl --user daemon-reload 2>/dev/null || true

  UDEV_RULE="/etc/udev/rules.d/70-autoswitch.rules"
  if [[ -f "${UDEV_RULE}" ]]; then
    echo "==> Removing udev rule (${UDEV_RULE})"
    sudo rm -f "${UDEV_RULE}"
    sudo udevadm control --reload-rules
    sudo udevadm trigger --subsystem-match=input --action=change
    sudo udevadm trigger --subsystem-match=misc --sysname-match=uinput --action=change
  fi
fi

echo "==> Removing CLI wrapper and runtime socket"
for candidate in /opt/homebrew/bin/autoswitch /usr/local/bin/autoswitch; do
  if [[ -L "${candidate}" && "$(readlink "${candidate}")" == "${HOME}/.local/bin/autoswitch" ]]; then
    rm -f "${candidate}"
  fi
done
rm -f "${HOME}/.local/bin/autoswitch"
rm -f "${XDG_RUNTIME_DIR:-/tmp/autoswitch-$(id -u)}/autoswitch.sock"

if [[ "${PURGE}" == true ]]; then
  echo "==> Purging config and local venv"
  rm -rf "${HOME}/.config/autoswitch" "${PROJECT_DIR}/.runtime-venv"
  echo "autoswitch completely removed. Delete ${PROJECT_DIR} to remove the source files."
else
  echo "autoswitch uninstalled. (Run ./uninstall.sh --purge to also delete ~/.config/autoswitch and .runtime-venv.)"
fi
