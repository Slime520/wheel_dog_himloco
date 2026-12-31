#!/usr/bin/env bash
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/My_program/RL_Learning/IsaacLab}"

export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"
exec "$ISAACLAB_DIR/.venv/bin/python" "$PROJECT_DIR/play_him.py" --visualizer newton_gl "$@"