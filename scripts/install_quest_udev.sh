#!/usr/bin/env bash
# Install a udev rule for Meta Quest headsets so adb reaches them without sudo
# (rd --control vr reads the controllers over adb).
#
# Run once: sudo bash scripts/install_quest_udev.sh
# Then log out and back in (or reboot) for group membership to take effect,
# and unplug and replug the headset.

set -euo pipefail

RULE_FILE=/etc/udev/rules.d/51-meta-quest.rules
VENDOR_ID="2833"  # Meta (Oculus)
TARGET_USER="${SUDO_USER:-$USER}"

cat > "$RULE_FILE" <<EOF
# Meta Quest — adb access for the plugdev group
SUBSYSTEM=="usb", ATTR{idVendor}=="$VENDOR_ID", MODE="0660", GROUP="plugdev"
EOF

echo "Written : $RULE_FILE"

udevadm control --reload-rules
udevadm trigger

# Add the user who ran sudo to the plugdev group (takes effect after re-login)
if ! groups "$TARGET_USER" | grep -q '\bplugdev\b'; then
    usermod -a -G plugdev "$TARGET_USER"
    echo "Added $TARGET_USER to the 'plugdev' group."
    echo "Log out and back in (or reboot) for the group change to take effect."
else
    echo "$TARGET_USER is already in the 'plugdev' group."
fi

echo ""
echo "Done. Unplug and replug the headset, allow USB debugging in it, then check:"
echo "  adb devices"
