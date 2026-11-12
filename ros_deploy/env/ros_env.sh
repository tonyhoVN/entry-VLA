# Shell for the ROS deployment (notebook, check_deploy.py): ROS 2 Humble + dual_arm_ws + moveit_py.
#   source ros_deploy/env/ros_env.sh
# Do NOT use this shell for Isaac Sim (it needs a shell without /opt/ros on PYTHONPATH / LD_LIBRARY_PATH).
source /opt/ros/humble/setup.bash
source "$HOME/Projects/dual_arm_ws/install/local_setup.bash"
# franka_msgs (franka_gripper Move / Grasp actions of the real robot) from the local franka_ws build
[ -f "$HOME/Projects/franka_ws/install/local_setup.bash" ] && source "$HOME/Projects/franka_ws/install/local_setup.bash"
export ROS_DOMAIN_ID=42
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
_MP="${MOVEIT_PY_PREFIX:-$HOME/.local/opt/ros_humble_extra}/opt/ros/humble"
if [ -d /opt/ros/humble/local/lib/python3.10/dist-packages/moveit ]; then
  # system install (sudo apt install ros-humble-moveit-py): already on the paths through setup.bash
  :
elif [ -d "$_MP/local/lib/python3.10/dist-packages/moveit" ]; then
  # moveit_py unpacked by install_moveit_py.sh (not in dpkg): python module, its helper library, ament index
  export PYTHONPATH="$_MP/local/lib/python3.10/dist-packages:$PYTHONPATH"
  export LD_LIBRARY_PATH="$_MP/lib:$LD_LIBRARY_PATH"
  export AMENT_PREFIX_PATH="$_MP:$AMENT_PREFIX_PATH"
else
  echo "ros_env.sh: moveit_py not found (sudo apt install ros-humble-moveit-py, or ros_deploy/env/install_moveit_py.sh, or moveit.backend: action)"
fi
unset _MP
