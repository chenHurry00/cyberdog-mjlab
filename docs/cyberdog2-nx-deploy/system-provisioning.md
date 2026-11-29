# 系统配置与重装恢复

CyberDog 2 NX 主控出厂系统只提供 JetPack 基础环境：CUDA/TensorRT 可用，但 `pip3` 无法启动，没有 pycuda、PyTorch、ONNX。系统重装后需要一套可重复的恢复流程。

本文件记录所有已做的系统级配置及其动机。对应脚本：

```bash
bash scripts/provision_cyberdog_nx.sh
```

脚本幂等，可重复执行；需要 `sudo` 权限（会提示输入密码）。

## 已覆盖配置

### 1. pip 21.3.1

**问题**：出厂 `pip3` 任何命令都崩溃：

```text
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 658
```

**根因**：`/etc/mr813_version` 是厂商固件版本 JSON（记录系统镜像、IMU、电机等版本），其中未写入的 FSN 字段用 `0xff` 填充，整个文件不是合法 UTF-8。pip 内置的 `distro` 用正则 `(\w+)[- _](release|version)$` 匹配 `/etc` 下的文件名，`mr813_version` 命中后会被读取并解码，直接崩溃。pip 10 与 pip 21.3.1 都受影响。

**处理**：
- 手动安装 pip 21.3.1（Python 3.6 最后支持的版本）到 `/usr/local`，不覆盖系统包
- 给 `pip/_vendor/distro.py` 的两处文件读取加 `errors="replace"`
- 生成 `/usr/local/bin/pip3` 入口，优先于 `/usr/bin/pip3`

**不改 `/etc/mr813_version`**：该文件由厂商 OTA 维护，改动可能影响固件版本查询。

**验证**：

```bash
which pip3          # /usr/local/bin/pip3
pip3 --version      # pip 21.3.1 ... (python 3.6)
```

### 2. pycuda

**问题**：TensorRT 的 Python 运行时需要 pycuda 做 CUDA 内存管理；出厂系统没有，且 `pip3` 不可用。

**处理**：

1. 出厂只有 `libcurand-10-2` 运行时库，缺 `curand.h`，pycuda 编译会报 `fatal error: curand.h: No such file or directory`。先装开发包：

```bash
sudo apt-get install -y libcurand-dev-10-2
```

2. 从源码编译 pycuda：

```bash
sudo env PATH=/usr/local/cuda-10.2/bin:$PATH CUDA_HOME=/usr/local/cuda-10.2 \
  pip3 install --no-build-isolation --no-cache-dir pycuda
```

`--no-build-isolation` 是必要的：默认构建隔离会重新下载 setuptools/wheel，在 NX 上经常卡在 `Installing build dependencies`。系统已有 setuptools 59.6.0 和 wheel 0.30.0，直接复用。

**注意**：Xavier NX 15W 模式下编译约 5–10 分钟；需要 gcc 7.5 与 nvcc 10.2，均为系统自带。

**验证**：

```bash
python3 -c "import pycuda.autoinit; print('ok')"
```

### 3. 环境自检

脚本最后统一验证（2026-11-25 在 目标 NX 上实际输出）：

```text
numpy 1.16.0
tensorrt 8.0.1.6
pycuda (2022, 1)
trtexec OK
```

## SSH 访问配置

SSH 主机名、账号和密钥由使用者在本机配置。以下示例中的占位符需要替换为自己的设备信息，不要提交真实访问配置。

在本机 `~/.ssh/config` 中配置：

```sshconfig
Host cyberdog
    HostName <robot-host>
    User <robot-user>
    IdentityFile ~/.ssh/id_ed25519
```

在确认设备主机指纹后，使用 `ssh-copy-id cyberdog` 安装公钥，并验证：

```bash
ssh -o BatchMode=yes cyberdog 'echo OK'
```

若目标账号的 `~/.ssh` 属主错误，先交互登录设备，在该账号下执行：

```bash
sudo chown -R "$(id -u):$(id -g)" "$HOME/.ssh"
chmod 700 "$HOME/.ssh"
chmod 600 "$HOME/.ssh/authorized_keys"
```

随后重新执行 `ssh-copy-id cyberdog`。密码只在交互提示中输入。

## 不放进脚本的配置

以下属于设备状态而非可恢复配置，仅记录：

- 功耗模式 `MODE_15W_6CORE`（`nvpmodel`，重装后为默认值）
- D430I 相机枚举（由系统服务自动完成，掉线属硬件问题）
- SD 卡挂载（由系统服务完成，`/SDCARD`）

## 追加规则

未来任何针对 CyberDog 系统的配置变更，按以下顺序处理：

1. 在 `scripts/provision_cyberdog_nx.sh` 中新增幂等的 `install_xxx()` 或 `fix_xxx()`，并在 `main` 中调用
2. 在本文件对应小节记录：问题、根因、处理、验证命令
3. 若配置改变了部署链路的前提（例如升级 TensorRT、更换 Python），同步更新 `tensorrt-pipeline.md` 与任务 README
