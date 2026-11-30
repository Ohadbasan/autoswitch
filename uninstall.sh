#!/usr/bin/env bash
set -euo pipefail

echo "==> Stopping and disabling autoswitch.service"
systemctl --user disable --now autoswitch.service 2>/dev/null || true
rm -f "${HOME}/.config/systemd/user/autoswitch.service"
systemctl --user daemon-reload 2>/dev/null || true

echo "==> Removing CLI wrapper"
rm -f "${HOME}/.local/bin/autoswitch"

UDEV_RULE="/etc/udev/rules.d/70-autoswitch.rules"
if [[ -f "${UDEV_RULE}" ]]; then
  echo "==> Removing udev rule (${UDEV_RULE})"
  sudo rm -f "${UDEV_RULE}"
  sudo udevadm control --reload-rules
  sudo udevadm trigger --subsystem-match=input --action=change
fi

echo "autoswitch uninstalled. (Your config in ~/.config/autoswitch was preserved.)"
