"""ROS 2 deployment of the entry-pose + SmolVLA pipeline (Isaac Sim first, then the real fr3-duo).

frames   RoboTwin world / TCP <-> rail_link / hand_tcp, safety checks (numpy)
images   camera message decoding (raw, JPEG, H.264, depth)
ros_io   observation node: cameras, joint states, TCP by FK or TF
motion   controller switching, MoveIt action clients, Cartesian targets
entry    frame-0 RGB-D capture and the entry-pose predictor
vla      SmolVLA skill-policy client
session  the stages used by the notebook
"""
