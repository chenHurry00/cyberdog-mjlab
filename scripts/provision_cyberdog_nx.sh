#!/usr/bin/env bash
# CyberDog 2 NX 主控环境恢复脚本（幂等）
#
# 适用：L4T R32.6.1 / Ubuntu 18.04 / Python 3.6 / CUDA 10.2 / TensorRT 8.0.1
# 用法：在 NX 上以 mi 用户执行
#   bash scripts/provision_cyberdog_nx.sh
#
# 已覆盖：
#   1. pip 21.3.1（含 /etc/mr813_version 非 UTF-8 的 distro 补丁）
#   2. pycuda（针对 CUDA 10.2 编译）
#   3. 环境自检（numpy / tensorrt / pycuda / trtexec）
#
# 追加新配置：新增 install_xxx() 并在 main 中调用，保持幂等。

set -euo pipefail

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-10.2}"
PIP_VERSION="21.3.1"
PIP_INDEX="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"
PY="${PY:-python3}"

log() { printf '[provision] %s\n' "$*"; }
die() { printf '[provision][ERROR] %s\n' "$*" >&2; exit 1; }

require_aarch64() {
  [ "$(uname -m)" = "aarch64" ] || die "仅支持 aarch64（当前 $(uname -m)）"
  [ -x "$CUDA_HOME/bin/nvcc" ] || die "未找到 $CUDA_HOME/bin/nvcc"
}

fix_pip() {
  if /usr/local/bin/pip3 --version >/dev/null 2>&1; then
    log "pip 已可用：$(/usr/local/bin/pip3 --version)"
    return 0
  fi

  log "安装 pip ${PIP_VERSION}（Python 3.6 最后支持版本）"
  local whl="/tmp/pip-${PIP_VERSION}.whl"
  local unpack="/tmp/pip_unpack"

  if [ ! -f "$whl" ]; then
    local url
    url=$(curl -s --max-time 30 "https://pypi.org/pypi/pip/${PIP_VERSION}/json" \
      | "$PY" -c 'import sys,json;d=json.load(sys.stdin);print([u["url"] for u in d["urls"] if u["filename"].endswith(".whl")][0])')
    [ -n "$url" ] || die "无法获取 pip wheel 地址"
    curl -sS --retry 3 -m 300 -o "$whl" "$url"
  fi

  rm -rf "$unpack"
  mkdir -p "$unpack"
  "$PY" -m zipfile -e "$whl" "$unpack"

  # /etc/mr813_version 是厂商固件版本 JSON，含 0xff 填充字节。
  # distro 用 (\w+)[-_](release|version)$ 匹配 /etc 下文件名，会读它并在
  # UTF-8 解码时崩溃，导致 pip 无法启动。给两处 open 加 errors="replace"。
  sed -i 's/with open(self.os_release_file) as release_file:/with open(self.os_release_file, errors="replace") as release_file:/' \
    "$unpack/pip/_vendor/distro.py"
  sed -i 's/with open(filepath) as fp:/with open(filepath, errors="replace") as fp:/' \
    "$unpack/pip/_vendor/distro.py"

  sudo mkdir -p /usr/local/lib/python3.6/dist-packages
  sudo cp -r "$unpack/pip" "$unpack/pip-${PIP_VERSION}.dist-info" /usr/local/lib/python3.6/dist-packages/
  sudo tee /usr/local/bin/pip3 >/dev/null <<'EOF'
#!/usr/bin/python3
# -*- coding: utf-8 -*-
import re
import sys

from pip._internal.cli.main import main

if __name__ == "__main__":
    sys.argv[0] = re.sub(r"(-script\.pyw|\.exe)?$", "", sys.argv[0])
    sys.exit(main())
EOF
  sudo chmod 755 /usr/local/bin/pip3

  /usr/local/bin/pip3 --version >/dev/null || die "pip 安装后仍不可用"
  log "pip 安装完成：$(/usr/local/bin/pip3 --version)"
}

install_curand_dev() {
  if [ -f "$CUDA_HOME/include/curand.h" ]; then
    log "cuRAND 头文件已存在"
    return 0
  fi

  # 出厂只有 libcurand-10-2 运行时库，pycuda 编译需要 curand.h
  log "安装 libcurand-dev-10-2"
  sudo apt-get install -y libcurand-dev-10-2
  [ -f "$CUDA_HOME/include/curand.h" ] || die "cuRAND 头文件安装失败"
}

install_pycuda() {
  if "$PY" -c 'import pycuda' 2>/dev/null; then
    log "pycuda 已安装：$("$PY" -c 'import pycuda;print(pycuda.VERSION)')"
    return 0
  fi

  log "编译安装 pycuda（首次约 5-10 分钟）"
  sudo env PATH="$CUDA_HOME/bin:$PATH" CUDA_HOME="$CUDA_HOME" \
    PIP_INDEX_URL="$PIP_INDEX" \
    /usr/local/bin/pip3 install --no-cache-dir pycuda
  "$PY" -c 'import pycuda' || die "pycuda 安装失败"
  log "pycuda 安装完成"
}

verify() {
  log "环境自检"
  "$PY" - <<'EOF'
import numpy
import tensorrt
import pycuda
import pycuda.autoinit  # noqa: F401

print("numpy", numpy.__version__)
print("tensorrt", tensorrt.__version__)
print("pycuda", pycuda.VERSION)
EOF

  if [ -x /usr/src/tensorrt/bin/trtexec ]; then
    log "trtexec OK"
  else
    log "警告：未找到 /usr/src/tensorrt/bin/trtexec"
  fi
}

main() {
  require_aarch64
  fix_pip
  install_curand_dev
  install_pycuda
  verify
  log "完成"
}

main "$@"
