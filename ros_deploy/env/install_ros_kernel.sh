#!/usr/bin/env bash
# Install a user-local Jupyter kernel "ROS 2 Humble (ros_deploy)" for the deployment notebook.
# The kernel sources ros_env.sh before starting, so it works from editors that were not
# launched from a ROS shell (e.g. the VS Code snap).
#   bash ros_deploy/env/install_ros_kernel.sh
# Undo: jupyter kernelspec uninstall -y ros2-humble-deploy   (or rm -r ~/.local/share/jupyter/kernels/ros2-humble-deploy)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIR="$HOME/.local/share/jupyter/kernels/ros2-humble-deploy"
mkdir -p "$DIR"
# Kernel argv: bash sources the ROS env, then execs the system python 3.10 kernel.
# The connection file is passed as $0 of the bash -c script.
cat > "$DIR/kernel.json" <<EOF
{
 "argv": ["bash", "-c",
          "source '$REPO/ros_deploy/env/ros_env.sh' >/dev/null && exec /usr/bin/python3 -m ipykernel_launcher -f \"\$0\"",
          "{connection_file}"],
 "display_name": "ROS 2 Humble (ros_deploy)",
 "language": "python",
 "metadata": {"debugger": true}
}
EOF
echo "installed kernel: $DIR"
