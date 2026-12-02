# 在 FastWAM 上复现原生 BAC

用 50 个 RoboTwin 任务各 10 个相同的初始场景，分别测试最低预算和名义 97 预算。两档都使用逐任务标定的执行表，10 步采样沿用 BAC 作者公开代码对索引 99 的处理。

[中文交接说明](HANDOFF_ZH.md) · [下载完整复现包（约 17 MB）](FastWAM_BAC_native_handoff_20261202_v1.tar.gz?raw=true) · [校验和](SHA256SUMS)

如果通过 Git 克隆，运行以下命令即可解压并用 CPU 重建执行表。Python 环境需要 NumPy。

```bash
git clone --depth 1 --single-branch --branch handoff/bac-native-fastwam-20261202 https://github.com/lulucai435/FastWAM.git FastWAM-bac-native
cd FastWAM-bac-native
H=audit_runs/bac_native_fastwam_handoff_20261202_v1
(cd "$H" && sha256sum -c SHA256SUMS)
tar --no-same-owner -xzf "$H/FastWAM_BAC_native_handoff_20261202_v1.tar.gz"
python -B "$H/build_banks.py" --output-dir "$H/banks"
python -B "$H/verify_upstream.py" --bank-dir "$H/banks"
```

每档应核对通过 45,000 个执行标志。闭环评测还需准备 FastWAM 和 Wan 权重、RoboTwin 仿真资产及可离屏渲染的 GPU 环境。具体路径、两个场景的试跑命令和每组 500 条的运行命令见[中文交接说明](HANDOFF_ZH.md)。
