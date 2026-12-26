# 前期结构诊断与演进探索（`exp/tcn-and-alignment` 分支）

> **版权与学术诚信声明**：本分支归作者 [@dxw2544523082](https://github.com/dxw2544523082) 所有，仅供学术交流与复现核验，禁止未经授权盗用、抄袭或冒名发表，详见 [NOTICE](./NOTICE) 与 [LICENSE](./LICENSE)。

本分支在 `main`（TAEA-GCN / M11）基础上，系统记录从本地 **AT-DGNN-Fro（M0）** 诊断并演进至 **TAEA-GCN（M11）** 的前期候选模型与结构验证代码：

| 候选编号 | 代码位置 | 设计目的 |
|---|---|---|
| `M0` | `experiments/performance/candidates.py` | 本地 AT-DGNN-Fro 原始实现（动态图采用带符号行和归一化） |
| `M1` | `experiments/performance/candidates.py` | 替换为有符号图绝对度对称归一化（`signed_norm`），消除负度 NaN 崩溃 |
| `M2` | `experiments/performance/candidates.py` | 前置 6 层普通因果残差卷积（核宽 3，膨胀率全 1，理论感受野 13 点） |
| `M3` | `experiments/performance/candidates.py` | 前置 6 层指数膨胀因果卷积（膨胀率 `1,2,4,8,16,32`，理论感受野 127 点） |
| `M4` | `experiments/performance/candidates.py` | 前置 6 层对称居中填充膨胀卷积对照（感受野 127 点） |
| `M5`–`M7` | `experiments/performance/candidates.py` | 早期多尺度时间中心分数步对齐与自适应/等权融合对照 |
| `M8` | `experiments/performance/candidates.py` | 并行多尺度膨胀卷积对照 |
| `M1-E` | `experiments/performance/electrode/model.py` | 仅在特征整合入口改为按物理电极优先重排 |
| `M1-W` / `M1-EW` | `experiments/performance/window/model.py` | 末窗右端贴齐序列末端以消除末尾 11 格遗漏 |
| `M11` (TAEA-GCN) | `experiments/performance/electrode_time/model.py` | 最终重构方案：整数中心对齐 + 有效掩码门控 + 零跨电极串扰逐电极窗口编码 |

## 运行前期结构与感受野核验测试（纯 CPU）

```bash
python -m unittest discover -s tests -v
```

其中 `tests/test_prior_explorations.py` 通过输入梯度支撑集直接验证 `M2 (13 点)`、`M3 (127 点)`、`M4 (127 点)`、`M8 (8 点)` 的理论感受野长度，并验证 `M0`–`M4`、`M1-E`、`M1-W`、`M1-EW` 的前向计算与梯度完整性。
