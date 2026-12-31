#!/usr/bin/env bash
# 项目根目录 = 脚本所在目录
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/My_program/RL_Learning/IsaacLab}"

export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"
exec "$ISAACLAB_DIR/.venv/bin/python" "$ISAACLAB_DIR/scripts/reinforcement_learning/train.py" \
    --rl_library rsl_rl --task IsaacContrib-Velocity-Stairs-SimDog-v0 \
    --external_callback sim_wheel_dog_task.register_stairs --logger tensorboard "$@"
