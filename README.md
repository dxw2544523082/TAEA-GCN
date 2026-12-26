# TAEA-GCN: 融合逐电极多头自注意力与时空图卷积的脑电情感识别

**Graph Convolutional Network with Temporal Alignment and Electrode-Wise Attention (TAEA-GCN)**

> **版权与学术诚信声明（Copyright & Anti-Plagiarism Notice）**
> 本仓库为作者（[@dxw2544523082](https://github.com/dxw2544523082)）面向脑电（EEG）情感识别研究与论文复现公开的核心代码。
> - 本仓库仅供**学术交流与可复现性核验**使用，**严禁未经授权将本仓库核心模型架构、代码实现或消融方案盗用、冒名发表、用于论文代写、竞赛抄袭或任何商业用途**。
> - 如在学术研究或对比实验中使用、修改本仓库代码，**必须明确注明本仓库链接与作者归属**，并保留 `LICENSE` 与 `NOTICE` 文件。详见 [NOTICE](./NOTICE)。

---

## 一、核心研究问题与本文三大改进

在复现并逐层核查开源 **AT-DGNN-Fro**（记为 `M0`）用于 DEAP 唤醒度分类时，定位到三处制约数值稳定性与物理可解释性的关键接口问题：

1. **有符号动态图度归一化失稳**：节点特征经批归一化后含负值，内积构造的动态邻接矩阵可能出现负边权，常规带符号行和取逆平方根容易落入负数域并引发 NaN 训练崩溃。
2. **多尺度卷积分支时刻错位**：64 / 32 / 16 三路无填充时间卷积配合窗宽 16、步长 4 的对数功率池化后，长度分别为 109 / 117 / 121，首个输出感受野中心分别位于采样点 39 / 23 / 15，直接首尾拼接或按序号对齐会导致不同时刻特征错位竞争。
3. **特征整合重排打乱物理电极对应关系**：原实现将拼接张量 `[B, 64, 32, 347]` 直接重排为 32 行并经通道混合卷积，导致进入 32→14 Fro 脑区聚合前，单行已混入多个物理电极特征。

针对上述问题，**TAEA-GCN（实验编号 `M11`）** 提出三项结构改造（核心源码集中在 [`experiments/performance/electrode_time/model.py`](./experiments/performance/electrode_time/model.py) 与 [`experiments/performance/candidates.py`](./experiments/performance/candidates.py)）：

| 改进模块 | 代码实现 | 核心机制 |
|---|---|---|
| **1. 时间中心对齐与有效掩码自适应融合** | `AlignedScaleFusion` | 推导三路功率响应感受野中心偏移 `(6, 2, 0)`，精确映射至 121 格公共时间网格；使用二值有效掩码屏蔽边缘缺失分支，通过 59 参数两层 `SiLU` 共享门控逐位置动态加权，压缩至 36 时间箱并经三组独立无偏置 `64→32` 线性投影融合为 `[B, 32, 36, 32]` |
| **2. 零跨电极串扰逐电极窗口时序编码** | `ElectrodeWindows` | 严格在单电极内部切分 4 个覆盖末端的重叠窗口（起点 `0, 8, 16, 20`，窗宽 16），依次执行窗内 `LN(16×32)` → 8 头多头自注意力 → 残差 + `LN(32)` → 宽 3 居中一维卷积 → `LN(32)` + `ReLU`，按覆盖次数 `(1,2,3,2,1)` 均值合并，确保脑区聚合前严格满足 $\partial \mathbf{T}_e / \partial \mathbf{F}_{e'} = \mathbf{0}\ (e'\neq e)$ |
| **3. 有符号动态图绝对度对称归一化** | `signed_norm` | 以节点绝对度 $D_{rr} = \sum_j |A_{rj}|$ 替代带符号行和，利用单位自环保证 $D_{rr} \ge 1$ 恒成立，在保留动态连接符号的同时彻底消除 NaN 崩溃 |

> **关键规格一览（DEAP 128 Hz, 4 s, 32 导 Fro 顺序）**
> - 输入张量：`[B, 1, 32, 512]` → 输出：`[B, 2]`（离线完整片段唤醒二分类，采用窗内双向时间上下文）
> - 可训练参数量：**929,301**（全部位于前向梯度路径；较基线 `M1` 的 999,454 减少约 7.02%）
> - 6 组受控消融开关（[`experiments/performance/m11_dev/arms.py`](./experiments/performance/m11_dev/arms.py)）：中心对齐 `C`、自适应门控 `W`、逐电极保持 `E`
> - 12 模型统一对比工厂（[`experiments/performance/p5/model.py`](./experiments/performance/p5/model.py)）：`EEGNet`、`DeepConvNet`、`ShallowConvNet`、`TSception`、`EEG-TCNet`、`TCNet-Fusion`、`ATCNet`、`DGCNN`、`LGGNet-Fro`、`M0`、`M1`、`M11 (TAEA-GCN)`

---

## 二、仓库分支说明

本仓库仅包含**可运行源码、数据预处理/划分协议脚本与单元测试**，不包含论文稿件、原始数据集、训练权重或历史实验结果文件。

| 分支 | 内容说明 |
|---|---|
| **`main`**（当前默认分支） | **TAEA-GCN（M11）核心可运行项目**：核心模型实现、6 组消融工厂、12 模型对比工厂、跨平台统一 CLI 入口（`run_taea_gcn.py`）及 CPU 单元测试 |
| **`exp/tcn-and-alignment`** | 前期结构诊断与迭代探索：M0–M8（6 层因果/膨胀时间卷积对照与尺度融合探索）、M1-E（电极优先排列）、M1-EW（末窗覆盖对齐） |
| **`exp/band-scale-attention`** | 早期频段注意力（`BandAttention`）与尺度注意力（`MultiScaleAttention`）及跨被试（LOSO）探索代码 |

---

## 三、核心目录结构（`main` 分支）

```text
TAEA-GCN/
├── run_taea_gcn.py                          # 一键入口：结构验证 / DEAP 预处理 / 模型训练与消融
├── main.py                                  # 兼容上游 AT-DGNN 标准训练入口
├── requirements.txt                         # Python 依赖清单
├── NOTICE                                   # 版权、原创贡献范围与防盗用声明
├── LICENSE                                  # Apache-2.0 许可证
├── config/
│   └── config.py                            # 全局参数配置
├── models/
│   ├── models.py                            # 对比基线与基础层（EEGNet / TSception / LGGNet / PowerLayer 等）
│   └── networks.py                          # AT-DGNN 主干与动态图卷积
├── train/
│   ├── prepare_data.py                      # 原始 EEG 读取、50 Hz 陷波修复与 Fro 分组
│   ├── cross_validation.py                  # 被试内交叉验证
│   └── train_model.py                       # 训练与验证循环
├── utils/
│   └── utils.py                             # 模型工厂、LabelSmoothing、随机种子与指标
├── experiments/
│   ├── prepare_dataset.py                   # 独立预处理入口
│   ├── deap_adapter.py                      # DEAP HDF5 数据格式与标签校验
│   ├── pilot_preprocessing.py               # 训练折内无泄漏逐通道 Z-score 标准化
│   ├── split_manifest.py                    # 试次分组划分清单与防重叠校验
│   ├── pilot_bandattn.py                    # 模型构建辅助模块
│   ├── v26/
│   │   └── prepare.py                       # DEAP 60 s 刺激段切分与 Fro 重排常量
│   └── performance/
│       ├── candidates.py                    # M0 基线与 M1 绝对度对称归一化（signed_norm）
│       ├── local.py                         # 跨平台路径与读写工具
│       ├── electrode/model.py               # M1-E 过渡模型
│       ├── window/model.py                  # M1-EW 对照模型
│       ├── electrode_time/model.py          # ★ TAEA-GCN (M11) 核心模型实现
│       ├── m11_dev/                         # 6 组消融定义（arms.py）与模型工厂（model.py）
│       └── p5/model.py                      # 12 个对比模型统一构建工厂
└── tests/
    ├── test_taea_gcn.py                     # TAEA-GCN 参数、防 NaN、零跨电极脉冲与 6 组消融单测
    ├── test_meeg_notch.py                   # 50 Hz 陷波回归测试
    ├── test_deap_adapter.py                 # DEAP HDF5 校验测试
    ├── test_pilot_preprocessing.py          # 防泄漏标准化测试
    └── test_split_manifest.py               # 试次划分防重叠测试
```

---

## 四、环境安装与快速验证（无需数据集）

推荐使用 Python 3.9+（已验证环境：Python 3.9，PyTorch 2.4，CUDA 11.8 或纯 CPU）：

```bash
pip install -r requirements.txt
```

### 1. 运行全套单元测试（纯 CPU，约 10 秒内完成）

```bash
python -m unittest discover -s tests -v
```

测试将自动验证：
- TAEA-GCN 参数量严格等于 `929,301`、输入 `[B, 1, 32, 512]` → 输出 `[B, 2]`；
- **单电极脉冲扰动零串扰**：向第 7 号电极注入脉冲后，进入脑区聚合前其余 31 根电极特征变化严格为 `0.0`；
- **绝对度归一化防崩溃**：在强负边权相似矩阵下，绝对度恒满足 $D_{rr} \ge 1$ 且输出无 NaN；
- 6 组受控消融臂与数据/划分协议测试全部通过。

### 2. 运行一键结构自检（可检查全部 6 组消融与 12 个对比模型）

```bash
python run_taea_gcn.py --mode verify --check-all-12
```

---

## 五、在 DEAP 数据集上运行训练与消融

> 因数据许可限制，本仓库不提供 DEAP 原始数据。请先向官方申请获取 DEAP `data_preprocessed_python`（包含 `s01.dat`–`s32.dat`）。

### 步骤 1：准备 60 s 刺激段 4 s 切片 HDF5（Fro 通道重排）

```bash
python run_taea_gcn.py --mode prepare-deap \
  --raw-dir /path/to/DEAP/data_preprocessed_python \
  --out-dir data_eeg_DEAP_A_v26_stim
```

该步骤剔除每个试次前 3 s（384 点）静息基线，保留后 60 s（7,680 点）按 Fro 顺序重排并无重叠切分为 15 个 4 s 片段（`[40, 15, 1, 32, 512]`），按 `arousal > 5` 生成二元标签。

### 步骤 2：运行 TAEA-GCN（或任意消融/对比模型）试次分组三折训练

```bash
# 训练完整 TAEA-GCN (M11)
python run_taea_gcn.py --mode train \
  --model M11 \
  --data-dir data_eeg_DEAP_A_v26_stim \
  --subjects 0 1 2 3 \
  --seeds 3407 \
  --folds 3 \
  --epochs 40 \
  --batch-size 64 \
  --lr 0.001 \
  --label-smoothing 0.1 \
  --out-dir outputs/taea_gcn_run
```

可将 `--model` 切换为任意消融或对比配置：
- **6 组消融臂**：`M11`、`M11-mix`、`M11-index`、`M11-equal`、`M11-index-equal`、`M11-index-equal-mix`
- **12 模型对比**：`EEGNet`、`DeepConvNet`、`ShallowConvNet`、`TSception`、`EEG-TCNet`、`TCNet-Fusion`、`ATCNet`、`DGCNN`、`LGGNet-Fro`、`M0`、`M1`、`M11`

所有试次划分均以完整试次为分组单元实施分层 K 折隔离，并在每一折的训练试次内部独立拟合逐通道 Z-score 参数，杜绝跨折信息泄漏。

---

## 六、致谢与版权声明

- 本项目基于开源 [AT-DGNN](https://github.com/xmh1011/AT-DGNN)（Apache License 2.0）与 [LGGNet](https://github.com/yi-ding-cs/LGG) 思路开展改进，相关基线实现沿用其开源声明。
- 本仓库中新增的 **TAEA-GCN 核心模块、受控消融设计与统一实验脚本** 版权归作者 [@dxw2544523082](https://github.com/dxw2544523082) 所有。请尊重学术规范与原创劳动，**禁止未经授权搬运、抄袭或冒用**；引用或二次开发请保留本仓库链接与 [NOTICE](./NOTICE) 文件。
