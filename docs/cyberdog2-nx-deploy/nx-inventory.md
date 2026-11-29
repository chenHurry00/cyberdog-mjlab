# NX 设备勘察记录

勘察日期：2026-11-25。所有数据来自实机命令输出，未做推断的部分会标注"待确认"。

## 访问方式

设备访问由本机 SSH 配置管理，配置模板与公钥安装步骤见 [系统恢复文档](system-provisioning.md#ssh-访问配置)。以下记录只描述参考设备的软件与硬件特征。

## 系统与软件栈

| 项 | 值 |
|---|---|
| 设备树 model | `NVIDIA Jetson Xavier NX Developer Kit` |
| compatible | `nvidia,tegra194` |
| 系统 | Ubuntu 18.04.5 LTS |
| L4T | R32.6.1（JetPack 4.6） |
| 内核 | `4.9.253-tegra`，`SMP PREEMPT`（非 PREEMPT_RT） |
| CPU | 6 核 ARMv8（Carmel） |
| 内存 | 7.6 G |
| CUDA | 10.2（`/usr/local/cuda-10.2`） |
| TensorRT | 8.0.1（`import tensorrt` 成功，`8.0.1.6`） |
| Python | 3.6.9 |
| ROS2 | Galactic，另有 `/opt/ros2/cyberdog` 专有栈 |
| LCM | `carpo-cyberdog-lcm 1.0.1`，Python 绑定可用 |
| OpenCV | 系统库 4.1.1，无 Python `cv2` |
| PyTorch / ONNX / onnxruntime | **均未安装** |
| 功耗模式 | `MODE_15W_6CORE`，`scaling_max_freq=1420800`，governor `schedutil` |

`pip3` 状态：

```text
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 658
```

`pip3 --version` 即崩溃，所有 pip 操作不可用。`/etc/os-release` 与 `/etc/*-release` 均验证为合法 UTF-8，崩溃点在 pip 10 内置 distro 1.0.1 的解析逻辑。

## 相机与 USB 掉线诊断

参考设备使用 Intel RealSense D430I、固件 05.13.00.55，可通过 USB 枚举、`/dev/video*` 与 `dmesg` 判断设备状态。设备序列号和具体主机状态不属于通用部署配置。

一次历史掉线记录在开机 22 s 首次枚举、202 s 断开、209 s 重新枚举、577 s 再次断开后未恢复。USB hub 重扫、驱动重绑定和禁用 autosuspend 均未恢复设备；日志没有 reset/error，调查倾向排线、供电或模块等物理连接问题，尚未确认根因。

`/dev/video0-3` 也可能来自 MIPI CSI 相机（`ov13b10`、`gc02m1`、两路 `ov9782`），不能仅凭 video 节点数量判断 RealSense 正常。

## 存储

| 设备 | 容量 | 挂载 | 可用 |
|---|---|---|---|
| `mmcblk0p1` | 14 G | `/` | 3.2 G |
| `mmcblk0p12` | 45 M | `/params` | 40 M |
| `mmcblk1p1` | 30 G | `/SDCARD` | 28 G |

SD 卡型号 `SA32G`，SDR104，ext4。已有内容：`vision` 230M、`miloc` 140M、`lcm_log` 25M、`sound` 5.2M、`ota` 1.6M，以及 `cyberdog-key`、`pub_key.tar` 等系统文件。

性能测试命令与结果：

```bash
# 顺序读
sudo dd if=/dev/mmcblk1 of=/dev/null bs=1M count=512 iflag=direct
# SD: 51.9 MB/s, eMMC: 135 MB/s

# 顺序写
sudo dd if=/dev/zero of=/SDCARD/.ddtest bs=1M count=256 oflag=direct conv=fsync
# SD: 24.1 MB/s, eMMC: 80.1 MB/s

# 4K 读
sudo dd if=/dev/mmcblk1 of=/dev/null bs=4k count=10000 iflag=direct
# SD: 7.1 MB/s, eMMC: 12.0 MB/s
```

`/SDCARD` 无 `/etc/fstab` 条目，由系统服务挂载；挂载失败时路径会落到根分区。

## 外部依赖可达性

| 目标 | 结果 |
|---|---|
| `pypi.tuna.tsinghua.edu.cn` | HTTP 200 |
| `pypi.org` | HTTP 200 |
| `developer.download.nvidia.com/compute/redist/jp/v46/pytorch/` | 301 → 最终 **404** |

结论：PyPI 可用；JetPack 4.6 的官方 PyTorch wheel 索引已不可用，cp36 aarch64 的 torch 需另找来源（Jetson Zoo / jetson-ai-lab 镜像），这也是选择 TensorRT 路线的原因之一。
