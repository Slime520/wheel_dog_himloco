#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/My_program/RL_Learning/IsaacLab}"

export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"
export SIM_DOG_PHYSICS="newton_mjwarp"
export SIM_DOG_VIEWER="${SIM_DOG_VIEWER:-track}"

exec "$ISAACLAB_DIR/.venv/bin/python" "$ISAACLAB_DIR/scripts/reinforcement_learning/play.py" \
    --rl_library rsl_rl \
    --task IsaacContrib-Velocity-Stairs-SimDog-v0 \
    --external_callback sim_wheel_dog_task.register_stairs \
    --viz newton_gl \
    --num_envs 50 \
    "$@"
