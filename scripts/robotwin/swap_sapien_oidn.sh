#!/usr/bin/env bash
# Replace SAPIEN 3.0.0b1's bundled OIDN 2.0.1 (CUDA code for sm_70/75/80/90 only, no PTX -> "unsupported device
# type: CUDA" on Blackwell sm_120) with an official OIDN 2.x release (2.3.3 added Blackwell; its CUDA module has
# sm_100/sm_120 cubins). SAPIEN's _oidn_tricks.py preloads oidn_library/libOpenImageDenoise{_core,}.so.2.0.1 by
# name, so those names become symlinks to the new libraries; device modules sit next to the core library.
#   bash swap_sapien_oidn.sh install [OIDN_DIR]   # OIDN_DIR = extracted oidn-<ver>.x86_64.linux
#   bash swap_sapien_oidn.sh restore
set -euo pipefail
PY=${PY:-$HOME/miniconda3/envs/robotwin/bin/python}
SAPIEN_DIR=$($PY -c "import importlib.util,os;print(os.path.dirname(importlib.util.find_spec('sapien').origin))")
LIB=$SAPIEN_DIR/oidn_library
BAK=$SAPIEN_DIR/oidn_library.orig_2.0.1

case "${1:?install|restore}" in
install)
  OIDN=${2:-$HOME/ws_tony/entry-VLA/ext/oidn/oidn-2.3.3.x86_64.linux}
  ver=$(basename "$(ls "$OIDN"/lib/libOpenImageDenoise.so.2.*.*)" | sed 's/libOpenImageDenoise.so.//')
  [ -d "$BAK" ] || cp -a "$LIB" "$BAK"
  rm -rf "$LIB" && mkdir -p "$LIB"
  for f in libOpenImageDenoise.so.$ver libOpenImageDenoise_core.so.$ver libOpenImageDenoise_device_cuda.so.$ver \
           libOpenImageDenoise_device_cpu.so.$ver libtbb.so.12.12; do
    cp -a "$OIDN/lib/$f" "$LIB/"
  done
  ln -s libtbb.so.12.12 "$LIB/libtbb.so.12"
  ln -s "libOpenImageDenoise.so.$ver" "$LIB/libOpenImageDenoise.so.2"
  ln -s "libOpenImageDenoise.so.$ver" "$LIB/libOpenImageDenoise.so.2.0.1"            # names SAPIEN preloads
  ln -s "libOpenImageDenoise_core.so.$ver" "$LIB/libOpenImageDenoise_core.so.2.0.1"
  echo "OIDN $ver installed into $LIB (original kept in $BAK)"
  ;;
restore)
  [ -d "$BAK" ] || { echo "no backup at $BAK"; exit 1; }
  rm -rf "$LIB" && cp -a "$BAK" "$LIB"
  echo "restored OIDN 2.0.1 into $LIB"
  ;;
esac
ls -la "$LIB"
