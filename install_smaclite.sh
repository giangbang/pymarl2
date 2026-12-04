#!/bin/bash
# Environment setup for running pymarl2 on SMAClite (tested on Ubuntu 22.04, CUDA 11.8 image, vast.ai).
# Usage: bash install_smaclite.sh [VENV_DIR]   (default VENV_DIR=$HOME/venv)
# Then:  source $VENV_DIR/bin/activate && bash src/scripts/train_qplex_smaclite.sh
#
# Notes / gotchas found during setup:
#  - Python 3.8: the code uses collections.Mapping and yaml.load() without a Loader (pyyaml 5.3.1).
#  - rvo2 must be the SMAClite fork (micadam/SMAClite-Python-RVO2). The upstream sybrenstuvel/Python-RVO2
#    lacks PyRVOSimulator.resetAgents -> AttributeError on env reset when use_cpp_rvo2=True.
#  - Not 3.9: sacred 0.7.5 FileStorageObserver calls base64.encodestring (removed in 3.9).
#  - rtree needs libspatialindex (wheels bundle it; apt libspatialindex-dev as fallback).
#  - setuptools<70 is needed because sacred 0.7.5 imports pkg_resources.
#  - sacred 0.7.5 needs pymongo; src/run/run.py imports smac, so smac must be installed even for smaclite.
#  - Set OMP_NUM_THREADS=1 when running many runs in parallel, otherwise every process spawns a thread per core.
set -e
VENV=${1:-$HOME/venv}
export DEBIAN_FRONTEND=noninteractive
if command -v apt-get >/dev/null; then
    SUDO=$([ "$(id -u)" = 0 ] || echo sudo)
    $SUDO apt-get update -qq && $SUDO apt-get install -y -qq git curl build-essential cmake libspatialindex-dev >/dev/null
fi
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH; }

uv venv --python 3.8 "$VENV"
source "$VENV/bin/activate"
uv pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
uv pip install "protobuf==3.19.5" "sacred==0.7.5" pymongo numpy==1.24.4 scipy "pyyaml==5.3.1" \
    pygame matplotlib tensorboard-logger tensorboard gymnasium cython "setuptools<70" wheel pyglet
uv pip install --no-build-isolation git+https://github.com/micadam/SMAClite-Python-RVO2.git
uv pip install git+https://github.com/uoe-agents/smaclite.git
uv pip install git+https://github.com/oxwhirl/smac.git@26f4c4e4d1ebeaf42ecc2d0af32fac0774ccc678
python -c "import torch, rvo2, smaclite, smac; assert hasattr(rvo2.PyRVOSimulator, 'resetAgents'); print('OK torch', torch.__version__, 'cuda', torch.cuda.is_available())"
