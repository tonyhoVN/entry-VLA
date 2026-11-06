#!/usr/bin/env bash
# Installs the MoveIt Python API (moveit_py) for ROS 2 Humble WITHOUT sudo: downloads the ros-humble-moveit-py .deb
# (same 2.5.10 release as the installed MoveIt) and unpacks it into ~/.local/opt/ros_humble_extra.
# All its dependencies (moveit_core, moveit_ros_planning(_interface), rclpy, ...) are already installed by apt.
# With sudo, the system install is equivalent:   sudo apt install ros-humble-moveit-py
# Undo:                                          rm -rf ~/.local/opt/ros_humble_extra
set -euo pipefail
DEST="${MOVEIT_PY_PREFIX:-$HOME/.local/opt/ros_humble_extra}"
mkdir -p "$DEST/debs"
cd "$DEST/debs"
apt-get download ros-humble-moveit-py          # needs no root
dpkg -x ros-humble-moveit-py_*.deb "$DEST"     # unpack only; dpkg's database is not touched
echo "installed under $DEST/opt/ros/humble; use: source ros_deploy/env/ros_env.sh"
