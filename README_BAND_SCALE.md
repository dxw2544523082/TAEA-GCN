# 早期频段与尺度注意力探索（`exp/band-scale-attention` 分支）

> **版权与学术诚信声明**：本分支归作者 [@dxw2544523082](https://github.com/dxw2544523082) 所有，仅供学术交流与复现核验，禁止未经授权盗用、抄袭或冒名发表，详见 [NOTICE](./NOTICE) 与 [LICENSE](./LICENSE)。

本分支保留了早期围绕 **AT-DGNN** 开展的频段注意力与多尺度注意力探索代码以及跨被试（LOSO）评测脚手架：

- **频段注意力（`FixedBandSplit` + `BandAttention` + `ATDGNN_BandAttn`）**：位于 `models/networks.py`，在 5 个经典 EEG 频段（δ / θ / α / β / γ）上学习静态先验与样本自适应残差权重。
- **多尺度注意力（`MultiScaleAttention` + `ATDGNN_ScaleAttn`）**：位于 `models/networks.py`，对三条 Tception 分支施加样本自适应标量加权。
- **受控实验与分析脚本**：
  - `experiments/pilot_bandattn.py`：被试内受控对比训练（含试次划分清单保存）
  - `experiments/analyze_bands.py` / `experiments/h2_nonlinear_bands.py`：频段权重与非线性频段分析
  - `experiments/loso.py` / `experiments/loso_deap.py` / `experiments/loso_manifest.py`：跨被试留一法（LOSO）评测与清单校验
  - `experiments/summarize_bandattn.py` / `experiments/summarize_loso.py`：多种子结果汇总

## 运行测试（纯 CPU）

```bash
python -m unittest discover -s tests -v
```
