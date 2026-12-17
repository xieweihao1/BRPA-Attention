<div align="center">

# BRPA
### 边界引导区域传播注意力

**种子响应预测 · 边界约束传播 · 空间注意力细化 · 通道重校准**

[![Python](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square&logo=python&logoColor=white)](BRPA.py)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](requirements.txt)
[![Module](https://img.shields.io/badge/Type-Attention_Module-5261A3?style=flat-square)](BRPA.py)
[![Docs](https://img.shields.io/badge/Docs-English%20%7C%20%E4%B8%AD%E6%96%87-13A89E?style=flat-square)](README.md)

**[English](README.md) | [简体中文](README_zh-CN.md)**

</div>

---

## 项目简介

**BRPA（Boundary-guided Region Propagation Attention，边界引导区域传播注意力）** 是一个基于 PyTorch 实现的特征处理模块。其基本思想为：先预测局部种子响应，再利用邻域传播扩大候选响应区域，通过可选的边界屏障限制传播，最后结合空间注意力细化、可选的通道调制与残差重校准输出特征。

源代码具备较完整的**消融配置开关**，可分析组件组合、传播次数、传播算子、传播率、边界约束形式，以及空间/通道重校准方式的影响。**BRPA 是注意力模块，不是包含训练脚本和检测模型的完整工程。**

### 方法结构

```mermaid
flowchart LR
    X["输入特征 X"] --> S["种子响应预测"]
    X --> B["边界响应预测"]
    S --> P["区域迭代传播"]
    B -. "屏障 G(B)" .-> P
    S -. "初始种子 S₀" .-> R["注意力细化"]
    B -. "边界图 B" .-> R
    P --> R
    X --> C["通道调制"]
    R --> F["特征重校准"]
    C -. "可选通道权重 C" .-> F
    X --> F
    F --> Y["输出特征 Y"]
    style S fill:#e5f2ff,stroke:#4784c7,color:#153b60
    style B fill:#fff0e9,stroke:#e58b62,color:#633719
    style P fill:#e8f5ed,stroke:#52a978,color:#194d31
    style R fill:#f0ebff,stroke:#9473d1,color:#432c69
    style F fill:#e9f0ff,stroke:#6a88cf,color:#273d72
```

*上图为完整组件组合的机制示意图；在不同消融配置下，部分分支可能不存在。*

## 快速开始

### 1. 安装依赖

在可正常使用 PyTorch 的 Python 环境下执行：

```bash
python -m pip install -r requirements.txt
```

BRPA 模块使用 PyTorch 作为第三方运行依赖。

### 2. 单独运行 BRPA

```python
import torch
from BRPA import BRPA

x = torch.randn(2, 64, 40, 40)
module = BRPA(channels=64, steps=2)
y = module(x)

print("输入：", x.shape)
print("输出：", y.shape)
```

输入和输出形状均为 `[2, 64, 40, 40]`。运行示例：

```bash
python examples/basic_usage.py
```

### 3. 启用完整的 BRPA 组件

默认配置启用种子预测、边界传播和空间注意力细化：

```python
COMPONENT_VARIANT = "seed_prop_boundary_refine"
PROP_STEPS = 4
ENABLE_CHANNEL = False
```

上面的配置包含种子预测、边界传播和注意力细化，但未启用通道调制。若需要全部组件，在 `BRPA.py` 中将设置改为：

```python
COMPONENT_VARIANT = "full"
PROP_OPERATOR = "maxpool3"
BARRIER_MODE = "soft"
RECALIBRATION_MODE = "full"
# PROP_STEPS 依据你的具体实验自行设定。
```

若在创建模块时传入 `BRPA(channels=64, steps=2)`，则该实例的传播次数会覆盖文件顶部的 `PROP_STEPS`。

## 核心计算过程

定义输入特征为 $X\in\mathbb{R}^{B\times C\times H\times W}$，种子图 $S_0$ 和边界图 $B$ 的尺寸均为 $B\times1\times H\times W$。单次传播过程为：

$$
\Delta_t=\operatorname{ReLU}\left(\mathcal{P}(S_t)-S_t\right),
\qquad S_{t+1}=\operatorname{clip}\left(S_t+p\,G(B)\odot\Delta_t,0,1\right).
$$

其中，$\mathcal{P}$ 表示指定的传播算子，$p$ 为有效传播率，$G(B)$ 为屏障门控。原始 `soft` 模式采用 $G(B)=1-B$。若启用空间细化，则：

$$
A=\sigma\left(\operatorname{Conv}_{3\times3}([S_K,S_0,B])\right).
$$

完整组件组合的输出公式为：

$$
C=\sigma\left(\operatorname{MLP}(\operatorname{GAP}(X))\right),
\qquad Y=X+A\odot X\odot C.
$$

详细解析参见 [中文数学原理](docs/METHOD_zh-CN.md)。

## 消融实验配置

| 配置变量 | 作用 | 支持的值 |
|---|---|---|
| `COMPONENT_VARIANT` | 组件组合 | `identity`, `seed`, `seed_prop`, `seed_prop_boundary`, `seed_prop_boundary_refine`, `full` |
| `PROP_STEPS` | 传播次数 | `0`～`5` |
| `PROP_OPERATOR` | 传播算子 | `maxpool3`, `avgpool3`, `maxpool5`, `conv3` |
| `PROP_RATE_MODE` | 传播率 | `learnable`, `fixed` |
| `BARRIER_MODE` | 屏障形式 | `none`, `soft`, `hard`, `shifted`, `power` |
| `RECALIBRATION_MODE` | 输出方式 | `spatial`, `spatial_channel`, `spatial_residual`, `full` |
| `ENABLE_CHANNEL` | 通道分支 | `True`, `False`；`full` 模式强制开启 |

> [!NOTE]
> 原始源码的 `get_brpa_ablation_tag()` 采用全局配置拼接实验名称，**不能准确反映构造函数中显式覆盖的 `steps`**；此外，末尾的 `Chan/NoChan` 文本仅由 `ENABLE_CHANNEL` 决定，即使 `COMPONENT_VARIANT="full"` 已开启通道分支，也可能显示 `NoChan`。开展正式实验时应同时记录 `print(module)` 和 `get_effective_p()` 的结果，不能只依靠标签进行实验追踪。

## 文件结构

```text
BRPA-Attention/
├── BRPA.py                            # BRPA 主实现，便于代码搜索
├── README.md                          # 英文项目首页
├── README_zh-CN.md                    # 中文项目首页
├── requirements.txt                   # 运行依赖
├── .gitignore                         # 排除缓存与模型大文件
├── examples/
│   ├── basic_usage.py                 # 前向与反向传播示例
│   └── integration_example.py         # 与 PyTorch 特征块集成
├── tests/
│   ├── test_brpa.py                   # 功能和形状检查
│   └── test_source_compatibility.py   # 与原始实现数值一致性检查
├── docs/
│   ├── METHOD.md                      # 英文机制与参数说明
│   ├── METHOD_zh-CN.md                # 中文机制与参数说明
│   ├── GITHUB_PUBLISH_zh-CN.md        # BRPA 项目资源
│   └── SOURCE_PROVENANCE.md          # BRPA 实现与文件索引
```

## 验证方式

```bash
python -m unittest discover -s tests -v
python BRPA.py
```

测试覆盖模块行为、特征形状及配置兼容性，相关文件见 [实现说明](docs/SOURCE_PROVENANCE.md)。

## 检测框架集成

在 YOLO 等检测框架中，将 `BRPA(channels=特征通道数)` 插入相应的特征处理节点，并完成模块注册与模型配置。

---

<div align="center">

**BRPA** · Boundary-guided Region Propagation Attention

[主代码](BRPA.py) · [中文原理](docs/METHOD_zh-CN.md) · [English README](README.md) · [项目资源](docs/GITHUB_PUBLISH_zh-CN.md)

</div>


## 数据集获取

项目数据集可通过以下外部页面获取：

- [数据集下载（CSDN）](https://download.csdn.net/download/FL1623863129/89648907)

请遵循数据提供方页面所列的获取条件与使用条款。

## Android 工程部署应用

[下载 BRPA 工程版 v1.1.0 安装包](https://github.com/xieweihao1/BRPA-Attention/releases/download/android-v1.1.0/BRPA-Engineering.apk) · [版本发布说明](https://github.com/xieweihao1/BRPA-Attention/releases/tag/android-v1.1.0)

BRPA 工程版支持离线检测、前后摄像头实时检测、图片检测、视频取帧、巡检日志查询、当前检测帧保存，以及本地 CSV / JSON / ZIP 导出。界面支持中文、英语、阿拉伯语，阿拉伯语启用 RTL 布局。

安装要求：**Android 7.0 及以上、arm64-v8a**。实时检测需允许相机权限。填写任务/设备编号后，进入“实时检测”，点击“开始检测”；点击“保存当前帧”可将结果加入巡检日志。进入后台会自动停止检测并释放相机。

安装包使用开发签名，供本地工程部署与演示使用。SHA-256：`468420b002ea433e1c77dcb7476ebc58a0007c5b71ff21698a6effc98830314a`。
