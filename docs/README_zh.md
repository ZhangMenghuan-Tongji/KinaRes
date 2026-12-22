# KinaRes：激酶活性推断的结构分辨率分析

KinaRes 根据激酶–底物网络和实验中观测到的磷酸化位点，评估激酶活性估计所获得的结构支持。结构计算仅使用磷酸化位点覆盖情况，不使用磷酸化响应值。

当前版本包含三项功能：

1. 计算样本特异性的最大竞争者余弦相似度和结构分辨率 \(R=1-C_{\max}\)；
2. 对指定激酶组的 \(W^{\mathsf T}W\) 信息矩阵进行特征分解，获得 activity modes 及其结构信息；
3. 采用 greedy E-optimal design，在不使用磷酸化响应值的情况下选择能够改善最弱信息方向的候选位点。

KinaRes 不直接估计激酶活性。本软件实现论文中的三个结构分析模块，不包括基准数据整理、靶标恢复统计、masking 实验和 CPTAC dropout 分析。

## 安装

```bash
git clone https://github.com/ZhangMenghuan-Tongji/KinaRes.git
cd KinaRes
python -m pip install .
kinares --help
```

需要 Python 3.10 或更高版本。

## 计算结构分辨率

```bash
kinares resolution \
  --network examples/kinase_substrate.csv \
  --matrix examples/phosphosites.csv \
  --pairwise \
  --out results_resolution
```

网络文件包含 `kinase` 和 `site` 两列。定量矩阵包含 `site` 列和多个样本列。有限数值（包括0）表示该位点被观测到；空值表示未观测到。定量值的大小不参与结构分辨率计算。

## 分解结构信息模式

```bash
kinares spectrum \
  --network examples/kinase_substrate.csv \
  --matrix examples/phosphosites.csv \
  --kinases K_A,K_B \
  --out results_spectrum
```

输出包括信息矩阵的特征值、奇异值、信息占比、effective rank，以及每个 activity mode 对各激酶的载荷。

信息谱分析默认要求每个选定激酶至少有 5 个观测底物，可通过 `--min-substrates` 修改。低于阈值的样本仍保留在汇总表中，并标记为 `included=False`，但不会生成 activity-mode 记录。

## 信息引导的位点选择

```bash
kinares design \
  --observed-network examples/kinase_substrate.csv \
  --candidate-network examples/candidate_sites.csv \
  --observed-sites examples/design_observed_sites.csv \
  --kinases K_A,K_B \
  --budget 3 \
  --out results_design
```

每一步选择使更新后信息矩阵的最小特征值最大的候选位点。该过程只使用网络成员关系，不使用候选位点的磷酸化响应。

具有相同激酶成员模式的候选位点在结构上等价。如果多个模式的最小特征值与最优值相差不超过 `1e-12`，程序先选择字典序最前的模式，再选择其中尚未使用且 ID 排序最前的位点。

## 示例

以下命令运行三个分析，并将结果与仓库中的预期输出进行比较：

```bash
python examples/minimal_two_kinase/run_example.py --check
```

该示例包含两个激酶、4 个共享底物和各 1 个特异底物。其结构分辨率为 `R=0.2`，信息特征值为 9 和 1，dominant information fraction 为 0.9。

## 解释限制

- 结构分辨率不是激酶活性、概率、置信区间或推断准确率；
- pairwise resolution 不能单独证明多激酶系统的联合可辨识性；
- 信息模式依赖指定的激酶集合、网络和实验覆盖；
- E-optimal 位点选择改善的是结构信息，不保证候选位点在具体生物学条件下发生响应；
- KinaRes 不执行序列、isoform 或位点坐标映射。

## 测试

```bash
python -m unittest discover -s tests -v
```

仓库仅包含合成示例，不重新分发第三方激酶–底物网络或磷酸化蛋白质组数据。代码采用 MIT License。
