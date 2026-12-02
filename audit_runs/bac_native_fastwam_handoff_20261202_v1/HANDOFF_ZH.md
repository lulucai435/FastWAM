# 在 FastWAM 上独立复现 BAC 的 10 步行为

请用发布版 FastWAM 权重，在 RoboTwin 同一批初始场景上独立运行两组闭环评测：**BAC 最低预算**和 **BAC 名义 97 预算**。我们想确认，把 BAC 作者的推理逻辑原样用于 10 步 FastWAM，实际每次 plan 重算多少、成功率有多高。两组都用每个任务自己的标定表，每次 plan 使用同一预算。请从新输出目录实跑，历史结果仅供事后配对。

## 为什么要复现

本次复现作者的 `optimal` 执行路径，包括 ACS 选步、BUA 补刷和按分支复用。在 ACS 求表、BUA 补刷之后，作者的推理代码对每个非空分支的刷新集合额外执行 `add(99)`。计数器是**单次 plan 内从零开始的模型调用序号**，每次新的 plan 都重置。在 100 步配置中它正好触发末步全刷。在真机公开默认的 10 步 DDIM 配置中，只访问 0–9，最后一步按表中原有的 9 执行。公开资料没有给出论文真机实跑的分支表，无法确认当时哪些分支恰好选中了 9。正文及消融也没有把“末步必须全刷”作为通用要求。[官方推理代码](https://github.com/ky-ji/BAC/blob/82029a6fb0573fd07f4b26088219b0eb5ccc5a67/BACInfer/core/diffusion_cache_wrapper.py#L322-L340) · [真机配置](https://github.com/ky-ji/BAC/blob/82029a6fb0573fd07f4b26088219b0eb5ccc5a67/realworld/server_config.py#L9-L36) · [论文和消融](https://arxiv.org/html/2506.13456v2#S4.SS4)

**本次两组均保留索引 99 的原始语义。** 请保留 FastWAM 自身的 10 步采样器与 `sigma_shift=5`。已有另一项 FastWAM 适配主动把索引映射为 9；其等计算量小试在同一批 24 个场景上，补算放在第 10 步为 23/24，放在第 2 步为 0/24。这解释了为什么需要把这种适配单列。以上 23/24 不能充当下面任何一组的复现目标。

## 两个预算怎样定义

每个 plan 有 **10 步 × 30 层 × 3 个动作分支 = 900 个子模块位置**。三个分支分别是动作查询对视频与动作 K/V 的联合注意力、上下文交叉注意力、FFN。第一次去噪在每个分支计算并保存它的加性残差；之后按该分支自己的表重新计算或复用最近一次残差，并加到当前输入上。plan 之间清空缓存。视频编码、文本编码和动作输出头不计入这 900 个位置。

| 组名 | BUA 前给每个分支的额度，均含首步 | BUA 后每个 plan 应观察到的重算 |
|---|---|---|
| `native_min` | 每个分支 1 次，即作者求解器的最低配额。全部分支的时间表都是 `[0]`，BUA 取并集也只得到 `[0]` | **90/900**。第 1 步刷 90 个分支，第 2–10 步各刷 0 个；每种分支各算 30 次 |
| `native97` | 沿用项目的 BAC75 整数配额：23 层各 3 次、7 层各 4 次，合计 97。每层的三个分支各领该层配额并独立选步 | BUA 前 **291/900**，BUA 后 **308–311/900**，50 个任务均值 **309.70**。末步自然选中 **38–54/90** 个分支 |

按层配额记账，最低档为 30 层 × 每层 1 次 = **30**；按实际分支调用记账为 **90**。这里的 **97** 是为了和既有 FastWAM 实验对齐的预算命名。作者原方法提供逐分支配额，3/4 混合配额是本项目在 FastWAM 上的约定。我们的整层 ACS97 则在选中位置同时刷新三个分支。两者需要分别记账。首末都强制刷新的版本最低是 180 次，本次原样 10 步版本的最低是 90 次；这个数字只说明表能执行，是否还能完成任务由闭环测量。

标定使用 50 个任务各自的 8 条示范，每条取早、中、晚 3 个状态，共 1,200 个。逐任务、逐分支平均得到余弦相似度表和 L1 差异。ACS 用余弦相似度选刷新步。BUA 先选该任务 L1 差异最大的 5 个分支，再把同层及后续所有 FFN 的刷新步并入每个被选中的分支。两个预算沿用同一份统计量。执行掩码中 `true` 表示复用，`false` 表示计算。本次固定 BUA 为 5 是为了复核已有 FastWAM 移植。作者公开的真机示例设为 `NUM_BU_BLOCKS=3`、`NUM_CACHES=5`；它提供了 10 步行为的代码参照。[标定说明](../full_bac50_sr_20261125_v1/calibration/METHOD_ZH.md)

## 运行

交接包在 FastWAM 项目根目录解压，保留包内的 `audit_runs/` 相对布局。使用共享工作区的合作者直接从 `/data/code/FastWAM` 开始。异机可先在空目录解压并用 NumPy 独立核对执行表。GPU 评测还需挂载下节所列的运行环境、权重和仿真资产。

```bash
tar --no-same-owner -xzf /path/to/FastWAM_BAC_native_handoff_20261202_v1.tar.gz -C /path/to/FastWAM
cd /path/to/FastWAM
```

**1. 在 CPU 上独立生成并核对两份执行表。** 在项目根目录执行；有 NumPy 的 Python 即可。

```bash
H=audit_runs/bac_native_fastwam_handoff_20261202_v1
python -B "$H/build_banks.py" --output-dir "$H/banks"
python -B "$H/build_banks.py" --output-dir "$H/banks" --check
python -B "$H/verify_upstream.py" --bank-dir "$H/banks"
```

该步骤逐任务校验冻结统计量；97 档会重新求 ACS 和 BUA 并逐项比对原执行表。第三条命令独立调用作者固定版本的求表和推理函数，为每档核对 50 × 10 × 90 个执行标志，并另查索引 99。若用自己的实现，可用作者的 `compute_optimal_steps`、BUA 和 `_update_cache_flags`，逐项对比每个任务的 10×90 布尔值，再接动作执行器。本地带有作者实现的固定版本和原始核验结果。[作者实现版本](../full_bac_20261021_v1/official_reference/ORIGIN.json) · [原始 45,000 个刷新标志核验](../bac_transfer_verification_20261129_v1/author_flag_replay.json)

**2. 在 GPU 机器上做小规模闭环。** 环境按下节对齐。从项目根目录执行，`OUT` 选自己新的持久目录，后续断点续跑沿用同一路径。先跑两个有历史参照的场景。

```bash
H=audit_runs/bac_native_fastwam_handoff_20261202_v1
OUT="$PWD/repro_results/bac_native_fastwam"
# 多卡服务器为每个评测进程指定一张卡
export CUDA_VISIBLE_DEVICES=0
export NVIDIA_DRIVER_CAPABILITIES=all
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for arm in native_min native97; do
  .venv/bin/python -B "$H/run_local.py" "$arm" --output-dir "$OUT" --preflight
  .venv/bin/python -B "$H/run_local.py" "$arm" --output-dir "$OUT" --task adjust_bottle --scene 0
  .venv/bin/python -B "$H/run_local.py" "$arm" --output-dir "$OUT" --task click_alarmclock --scene 7
done
.venv/bin/python -B "$H/compare_pairs.py" --output-dir "$OUT"
```

`adjust_bottle/0` 的种子是 1960700002，历史 `native97` 失败；`click_alarmclock/7` 的种子是 1960704700，历史 `native97` 成功。这两个任务的 97 档每 plan 都应刷新 310 个分支，其中末步刷新 42 个。每个任务的最低档均应恰好刷新 90 个。动作或成败不一致时，请保留实际结果，先比对场景、首个 plan 输入、每步 mask 和各类分支调用，再检查数值环境。

**3. 扩到 50 个任务 × 每任务 10 个固定场景，每组 500 条。** 去掉任务和场景过滤，默认命令顺序运行；也可在两个终端各选一张 GPU 并行。每组只继承自己在 `OUT` 下已核验的回执。

```bash
.venv/bin/python -B "$H/run_local.py" native_min --output-dir "$OUT"
.venv/bin/python -B "$H/run_local.py" native97 --output-dir "$OUT"
.venv/bin/python -B "$H/compare_pairs.py" --output-dir "$OUT" | tee "$OUT/PAIRED.json"
```

## 闭环所需环境

- 历史后端为单张 H100 80 GB、BF16、PyTorch 2.7.1+cu128、cuDNN 9.7.1，使用能够运行 Vulkan/SAPIEN 离屏渲染的 RoboTwin 环境。输入为三路 RGB、本体状态和任务指令；一次预测 32 个动作，执行 8 个再规划。使用 `demo_clean`、`unseen` 指令、策略 seed 42。500 个场景使用各自已冻结并通过原生专家准入的场景种子、物体状态、初始观测哈希和随机数状态。
- 另一台服务器需要提供 `.venv/`、`data/robotwin_h64_assets/` 下的运行库、模型及仿真资产，以及 `/share/L202500128/ckpt/MemoryWAM/models` 下的 Wan 组件。历史代码/软链接使用 `/data/code/FastWAM` 绝对路径，异机可在容器中把本机项目绑定到该路径。请将既有 RoboTwin 资产目录挂在项目的 `audit_runs/robotwin_h64/eval_source_v4/third_party/RoboTwin/assets/`，确保容器能读取其下的 `embodiments/`、`objects/`、`background_texture/`。交接包包含评测代码、500 份场景和 50 份标定统计量，模型、仿真资产和 Python 环境需单独提供。[外部资产清单](../world_action_value_transfer_20261108_v2/EXTERNAL_ASSETS.json)
- 发布权重为 `data/robotwin_h64_assets/release/robotwin_uncond_3cam_384.pt`，SHA256 为 `776475b22566a791854ecf31cf3b50f25e7d8d94c343132ec16eb94994aa9e63`；动作归一化文件 `robotwin_uncond_3cam_384_dataset_stats.json` 为 `7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095`。既有 GitHub 分支可参考基础环境；本次 BAC 调度、场景和入口随本地交接包提供。[基础环境说明](https://github.com/lulucai435/FastWAM/blob/experiment/fastwam-fixed-global-budget/docs/FIXED_GLOBAL_BUDGET.md)

## 请回传什么

1. 两组的 `$OUT/<arm>/RESULTS.json` 与 `$OUT/PAIRED.json`，注明每组已完成数、成功数、共同场景上的 SR、仅某一组成功的条数。模拟器崩溃、未渲染完成、未出终局的场景记为待重跑。
2. 小试的逐场景回执和一份预热校验。应能核对同一任务和场景的 seed、初始三路 RGB/本体、首个 plan 输入、选中的执行表与预热时实际观察到的分支调用顺序和数量。正式 plan 的回执引用这份预热校验和静态执行表。运行速度用去掉预热后的选择与模型总毫秒数除以总 plan 数，并注明硬件、编译模式和版本。
3. [冻结对照清单](REFERENCE_SCENES.csv) 记录原版 FastWAM 的 500 条结果（453 成功），其中 322 条另有历史字面 `native97` 结果（12 成功，同场景原版 294 成功）。这是新复现的核查参照。最低预算的 SR 留给本次实测。两组模型的端到端速度若要和原版比较，请对齐 eager/编译图后端。
