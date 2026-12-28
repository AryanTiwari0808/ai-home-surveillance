#!/usr/bin/env bash
# Makes the surveillance program start at boot and restart if it crashes (Linux / Raspberry Pi).
# Run it once as your normal user, not with sudo:  bash deploy/install_service.sh
# Safe to run again, for example after moving the project folder.
set -euo pipefail

SERVICE=home-surveillance
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$DIR/venv/bin/python"

[ "$(id -u)" -ne 0 ] || { echo "Run this as your normal user, without sudo."; exit 1; }
[ -x "$PYTHON" ]     || { echo "Missing $PYTHON. Create the venv and install requirements.txt first."; exit 1; }
[ -f "$DIR/.env" ]   || { echo "Missing $DIR/.env. Copy .env.example to .env and fill it in."; exit 1; }

# download the model now, so a reboot without internet still works
(cd "$DIR" && "$PYTHON" -c "from ultralytics import YOLO; YOLO('yolov8n.pt')")

sudo tee "/etc/systemd/system/$SERVICE.service" > /dev/null <<UNIT
[Unit]
Description=AI home surveillance
After=network.target
StartLimitIntervalSec=0

[Service]
User=$(id -un)
WorkingDirectory=$DIR
ExecStart="$PYTHON" main.py
Environment=PYTHONUNBUFFERED=1
Restart=on-failure
RestartSec=15

[Install]
WantedBy=multi-user.target
UNIT

sudo systemctl daemon-reload
sudo systemctl enable "$SERVICE"
sudo systemctl restart "$SERVICE"
echo "Installed. Status: systemctl status $SERVICE    Live log: journalctl -u $SERVICE -f"
