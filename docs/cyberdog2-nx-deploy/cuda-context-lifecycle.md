# 部署退出时 PyCUDA context 栈清理错误

> 本页记录历史验证与诊断；设备当前状态需现场检查。访问配置见 [SSH 模板](system-provisioning.md#ssh-访问配置)。

## 故障与原因

用户在键盘界面看到 `PyCUDA ERROR: The context stack was not empty upon module cleanup`。检查时 `deploy` tmux 窗口已处于 `Pane is dead`，部署 Python 进程已经退出。原窗口已保存到 `artifacts/cyberdog2-flat/deployment-diagnosis/cuda-context-original-pane.txt`；没有更早的异常堆栈，因此不能仅凭此信息判断最初退出是按键操作还是其他异常。

代码存在确定的资源生命周期错误：`Policy.__init__()` 在控制线程导入 `pycuda.autoinit`，context 被压入该线程的 CUDA 栈，但部署退出没有显式释放策略或在该线程执行 pop。主线程通过 atexit 清理时无法正确处理控制线程中的 context。主线程此前仅 `join(timeout=2)`，控制线程又是 daemon，进程退出也可能先于资源清理。

## 修复

- `Policy` 显式 `cuda.init()`、`Device(0).make_context()`，不再使用 autoinit。构造失败时立即清理；`close()` 等待 stream、释放推理资源，在创建线程中执行 context pop/detach，可重复调用。
- `DeployRunner.shutdown()` 在 finally 中关闭策略；发送阻尼异常也会停止 bridge、释放 GPU context。
- 控制线程通过 try/finally 统一收尾；初始化失败会唤醒主线程、报告原始错误，避免卡在 ready.wait。主线程完整 join，等待资源清理完成。
- `selfcheck_deploy.py` 同样在 finally 中关闭策略。

修改保持关节映射、策略权重、增益和键盘操作不变。未修改运控板固件或 AMP 训练。

## 验证与部署

本地与 NX 隔离副本各通过 13 项部署回归，覆盖姿态观测、清理顺序、重复关闭、初始化失败、stream/资源释放异常、推理失败、TUI 异常和发送阻尼失败。测试使用网络/GPU替身验证异常路径，不连接电机。

NX 真实 GPU 验证为 `dry-run`：控制线程连续两次创建策略，各推理 100 步并释放，每次结束确认 `cuda.Context.get_current() is None`；缺失 engine 的构造失败同样确认 context 已释放，进程退出码为 0，没有 PyCUDA cleanup 错误。

另用独立 tmux 中的真实 curses 界面运行隔离副本 `--dry-run`，发送 z 退出，确认退出码 **0**、没有 PyCUDA cleanup 错误；CLI 指向不存在的 engine 时退出码 **1**，能报告 `FileNotFoundError`，没有 context 栈错误，也未卡住。

4 个文件已同步到 NX：`cyberdog_deploy/policy.py`、`cyberdog_deploy/runner.py`、`run_deploy.py`、`selfcheck_deploy.py`，本地与 NX SHA256 一致。各原文件保留 `.before-cuda-context-fix` 后缀备份，指纹清单为 `artifacts/cyberdog2-flat/deployment-diagnosis/cuda-context-applied-files.json`。

已恢复 NX 原 `deploy` tmux 窗口，确认程序存活、TUI 为阻尼、速度为零、无电机错误。恢复时新进程采用原默认 20/0.5；用户随后要求落实前述增益方案，已将本地/NX 默认及当前界面统一改为 30/0.5，仍为阻尼。没有代替用户进入站立或运控。继续接管：

```bash
ssh ${ROBOT_USER}@${ROBOT_HOST}
tmux attach -t deploy
```

实际 GPU 与 CLI 结果分别保存在 `cuda-context-gpu-check.json`、`cuda-context-cli-check.json`。修复针对退出清理问题；左后膝的承重失跟随与增益对照仍见 [flat-motion-diagnosis.md](./flat-motion-diagnosis.md)。
