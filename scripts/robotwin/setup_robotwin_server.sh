#!/usr/bin/env bash
# RoboTwin 2.0 + fr3-duo embodiment on the lab server (Blackwell GPUs). Run inside tmux, from ~/ws_tony.
#   bash entry-VLA/scripts/robotwin/setup_robotwin_server.sh env      # conda env + RoboTwin python deps + SAPIEN
#   bash entry-VLA/scripts/robotwin/setup_robotwin_server.sh curobo   # CUDA 12.8 nvcc + cuRobo v0.7.8 (sm_120)
#   bash entry-VLA/scripts/robotwin/setup_robotwin_server.sh assets   # RoboTwin assets (HF TianxingChen/RoboTwin2.0)
#   bash entry-VLA/scripts/robotwin/setup_robotwin_server.sh embodiment  # build + register fr3-duo
#   EMB=fr3_duo_soft bash entry-VLA/scripts/robotwin/setup_robotwin_server.sh embodiment   # soft-gripper variant
#   bash entry-VLA/scripts/robotwin/setup_robotwin_server.sh oidn     # OIDN 2.3.3 into SAPIEN (Blackwell denoiser)
#   bash entry-VLA/scripts/robotwin/setup_robotwin_server.sh robodojo # RoboDojo source (read-only reference, no install)
#   bash entry-VLA/scripts/robotwin/setup_robotwin_server.sh tasks    # link custom tasks (src/entry_vla/sim/robotwin/tasks)
# Deviation from RoboTwin's scripts/requirements.txt: torch 2.7.1+cu128 instead of 2.4.1 (no sm_120 kernels in 2.4.1).
# XPolicyLab and pytorch3d are skipped (policy lab not needed; pytorch3d has a fallback in envs/camera/camera.py).
set -euo pipefail

WS=${WS:-$HOME/ws_tony}
EV=${EV:-$WS/entry-VLA}
RT=${RT:-$EV/ext/RoboTwin}   # git-ignored ext/, as in the local checkout
RD=${RD:-$EV/ext/RoboDojo}
INPUTS=${INPUTS:-$EV/ext/fr3_duo_inputs}   # git-ignored: SRDF, franka_description + prismatic_fr3_duo_description
                                           # meshes, Panda collision spheres
ENV_NAME=${ENV_NAME:-robotwin}
ROBOTWIN_COMMIT=ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
ROBODOJO_COMMIT=f57e163
CONDA=${CONDA:-$HOME/miniconda3}
PY=$CONDA/envs/$ENV_NAME/bin/python
source "$CONDA/etc/profile.d/conda.sh"

phase=${1:?usage: setup_robotwin_server.sh env|curobo|assets|embodiment|oidn|robodojo|tasks}
case "$phase" in
env)
  if [ ! -d "$RT/.git" ]; then
    git init -q "$RT" && git -C "$RT" remote add origin https://github.com/RoboTwin-Platform/RoboTwin.git
  fi
  GIT_LFS_SKIP_SMUDGE=1 git -C "$RT" fetch -q --depth 1 origin "$ROBOTWIN_COMMIT"
  git -C "$RT" checkout -q "$ROBOTWIN_COMMIT"
  [ -x "$PY" ] || conda create -y -q -n "$ENV_NAME" python=3.10
  $PY -m pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
  grep -v -E '^(torch|torchvision)(==|$)' "$RT/scripts/requirements.txt" > "$EV/ext/robotwin_requirements_cu128.txt"
  $PY -m pip install -q -r "$EV/ext/robotwin_requirements_cu128.txt"
  $PY -m pip install -q "setuptools<70"   # sapien 3.0.0b1 imports pkg_resources (dropped by newer setuptools)
  # the pip "ffmpeg" requirement is not the binary; RoboTwin's images_to_video calls the ffmpeg executable
  conda install -y -q -n "$ENV_NAME" -c conda-forge ffmpeg
  # RoboTwin's _install.sh source patches (sapien URDF loader encoding, mplib screw-plan collision check)
  SAPIEN_DIR=$($PY -c "import sapien,os;print(os.path.dirname(sapien.__file__))")
  sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "$SAPIEN_DIR/wrapper/urdf_loader.py"
  MPLIB_DIR=$($PY -c "import mplib,os;print(os.path.dirname(mplib.__file__))")
  sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "$MPLIB_DIR/planner.py"
  $PY -c "import torch, sapien, mplib; print('torch', torch.__version__, torch.cuda.is_available(), 'sapien', sapien.__version__, 'mplib', mplib.__version__)"
  ;;
curobo)
  conda install -y -q -n "$ENV_NAME" -c nvidia/label/cuda-12.8.1 cuda-nvcc cuda-cudart-dev cuda-libraries-dev
  [ -d "$RT/envs/curobo" ] || git clone -q --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git "$RT/envs/curobo"
  export CUDA_HOME=$CONDA/envs/$ENV_NAME TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=${MAX_JOBS:-16}
  export PATH=$CUDA_HOME/bin:$PATH
  # conda's NVIDIA packages keep headers/libs under targets/x86_64-linux (not on the host gcc's default paths)
  export CPATH=$CUDA_HOME/targets/x86_64-linux/include:${CPATH:-}
  export LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib:$CUDA_HOME/lib:${LIBRARY_PATH:-}
  export LD_LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
  (cd "$RT/envs/curobo" && $PY -m pip install -e . --no-build-isolation)
  # cuRobo v0.7.8 calls warp.torch.device_from_torch; warp-lang 1.18 dropped the warp.torch module, 1.9.1 has it
  $PY -m pip install -q "warp-lang==1.9.1"
  $PY -c "import curobo, torch; from curobo.wrap.reacher.motion_gen import MotionGen; print('curobo ok', torch.cuda.get_device_name(0))"
  ;;
assets)
  (cd "$RT/assets" && $PY _download.py)
  for z in background_texture embodiments objects; do
    [ -f "$RT/assets/$z.zip" ] && (cd "$RT/assets" && unzip -q -o "$z.zip" && rm -f "$z.zip")
  done
  (cd "$RT" && $PY scripts/update_embodiment_config_path.py)
  ;;
embodiment)   # EMB=fr3_duo_soft: soft-gripper + D405-mount variant (configs/robotwin/fr3_duo_soft.yaml)
  EMB=${EMB:-fr3_duo}
  $PY "$EV/scripts/robotwin/build_fr3_duo_embodiment.py" --robotwin-root "$RT" --register \
    --config "$EV/configs/robotwin/$EMB.yaml" --srdf "$INPUTS/prismatic_fr3_duo.srdf" \
    --mesh-root "$INPUTS/franka_description" --panda-collision-spheres "$INPUTS/collision_franka.yml" \
    --mesh-roots prismatic_fr3_duo_description="$INPUTS/prismatic_fr3_duo_description" \
    --save-path "${DATA_ROOT:-$WS/entry-VLA/data/raw/robotwin}"   # RoboDojo-task demos go into the entry-VLA data tree
  ;;
robodojo)
  [ -d "$RD/.git" ] || git clone -q --filter=blob:none --no-checkout https://github.com/RoboDojo-Benchmark/RoboDojo.git "$RD"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$RD" checkout -q "$ROBODOJO_COMMIT"
  ;;
oidn)
  # SAPIEN 3.0.0b1 bundles OIDN 2.0.1 (no sm_120 code) -> ray-traced frames are left undenoised on Blackwell
  OIDN_VER=${OIDN_VER:-2.3.3}
  mkdir -p "$EV/ext/oidn"
  if [ ! -d "$EV/ext/oidn/oidn-$OIDN_VER.x86_64.linux" ]; then
    curl -sL --fail -o "$EV/ext/oidn/oidn-$OIDN_VER.tgz" \
      "https://github.com/RenderKit/oidn/releases/download/v$OIDN_VER/oidn-$OIDN_VER.x86_64.linux.tar.gz"
    tar xzf "$EV/ext/oidn/oidn-$OIDN_VER.tgz" -C "$EV/ext/oidn" && rm -f "$EV/ext/oidn/oidn-$OIDN_VER.tgz"
  fi
  PY=$PY bash "$EV/scripts/robotwin/swap_sapien_oidn.sh" install "$EV/ext/oidn/oidn-$OIDN_VER.x86_64.linux"
  ;;
tasks)   # our own RoboTwin tasks: envs/<task>.py + description/task_instruction/<task>.json, symlinked from entry-VLA
  for f in "$EV"/src/entry_vla/sim/robotwin/tasks/*.py; do
    t=$(basename "$f" .py)
    ln -sfn "$f" "$RT/envs/$t.py"
    ln -sfn "$EV/configs/robotwin/task_instruction/$t.json" "$RT/description/task_instruction/$t.json"
    echo "linked task $t"
  done
  ;;
*) echo "unknown phase $phase"; exit 2 ;;
esac
echo "phase $phase done"
