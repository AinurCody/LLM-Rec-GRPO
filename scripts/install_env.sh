#!/bin/bash
# =============================================================================
# install_env.sh
# 在登录节点通过 Singularity 容器创建 virtualenv 并安装 MiniOneRec 依赖
# 容器：pytorch_2.6.0_cuda_12.8.sif（Python 3.12.3，PyTorch 预装）
# 用法：bash scripts/install_env.sh
# =============================================================================

set -e

IMAGE="/app1/common/singularity-img/hopper/pytorch/pytorch_2.6.0_cuda_12.8.sif"
VENV="/scratch/e1538840/virtualenvs/minionerec"

echo "=== Step 1: 加载 Singularity 模块 ==="
source /app1/ebapps/ebenv_hopper.sh
module load singularity

echo "=== Step 2: 在容器内创建 virtualenv 并安装依赖 ==="
singularity exec -e "$IMAGE" bash << 'EOF'
set -e

VENV="/scratch/e1538840/virtualenvs/minionerec"
PROJ="/scratch/e1538840/MiniOneRec"

# --- virtualenv ---
if [ -d "$VENV" ]; then
    VENV_PYTHON="$VENV/bin/python"
    if [ ! -x "$VENV_PYTHON" ] || ! "$VENV_PYTHON" --version &>/dev/null; then
        echo "--- 旧 virtualenv 不可用，删除重建 ---"
        rm -rf "$VENV"
    else
        echo "--- virtualenv 已存在，Python: $("$VENV_PYTHON" --version) ---"
    fi
fi

if [ ! -d "$VENV" ]; then
    echo "--- 创建 virtualenv (--system-site-packages): $VENV ---"
    python3 -m venv --system-site-packages "$VENV"
fi

source "$VENV/bin/activate"

# 确认 pip 指向 venv
echo "--- pip location: $(which pip) ---"
echo "--- pip version: $(pip --version) ---"

# --- 安装依赖 ---
# 容器已有：torch, scipy, pandas, einops, numpy, safetensors, pydantic, tqdm,
#           pillow, jinja2, pyyaml, requests, filelock, packaging, sympy,
#           networkx, typing-extensions, regex, fsspec, pyarrow(17), ninja,
#           psutil, protobuf, six, certifi, charset-normalizer, idna, urllib3,
#           markupsafe, setuptools
#
# 需要安装：transformers, accelerate, trl, datasets, deepspeed, bitsandbytes,
#           tokenizers, huggingface-hub, wandb, fire, triton, 及其各自的依赖

echo "=== 安装核心依赖（transformers 生态） ==="
pip install --timeout 120 \
    "transformers>=4.45.0" \
    "accelerate>=1.0.0" \
    "trl>=0.12.0" \
    "datasets>=3.0.0" \
    "tokenizers>=0.20.0" \
    "huggingface-hub>=0.25.0" \
    "safetensors>=0.4.0"

echo "=== 安装 DeepSpeed ==="
pip install --timeout 300 deepspeed

echo "=== 安装其他工具 ==="
pip install --timeout 120 \
    bitsandbytes \
    wandb \
    fire \
    termcolor

echo ""
echo "=== 验证安装 ==="
python3 -c "
pkgs=['torch','transformers','accelerate','trl','datasets','deepspeed',
      'bitsandbytes','tokenizers','huggingface_hub','safetensors',
      'wandb','fire','scipy','pandas','einops','pydantic','tqdm','numpy']
ok, fail = [], []
for p in pkgs:
    try:
        m=__import__(p); v=getattr(m,'__version__','?')
        ok.append(f'{p}=={v}')
    except Exception as e:
        fail.append(f'{p}: {e}')
print('--- OK ---')
for x in ok: print(f'  {x}')
if fail:
    print('--- FAIL ---')
    for x in fail: print(f'  {x}')
    exit(1)
else:
    print(f'All {len(ok)} packages imported successfully!')
"

echo ""
echo "=== 下载 Qwen/Qwen2.5-1.5B 模型 ==="
export HF_HOME=/scratch/e1538840/huggingface_cache
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-1.5B')
print('Model downloaded successfully!')
"

echo "=== install_env.sh 执行完毕 ==="
EOF

echo "=== 脚本结束 ==="
