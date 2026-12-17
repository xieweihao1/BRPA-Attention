<div align="center">

# BRPA
### Boundary-guided Region Propagation Attention

**Seed discovery · Boundary-controlled spreading · Spatial refinement · Channel recalibration**

[![Python](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square&logo=python&logoColor=white)](BRPA.py)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](requirements.txt)
[![Module](https://img.shields.io/badge/Type-Attention_Module-5261A3?style=flat-square)](BRPA.py)
[![Docs](https://img.shields.io/badge/Docs-English%20%7C%20%E4%B8%AD%E6%96%87-13A89E?style=flat-square)](README_zh-CN.md)

**[English](README.md) | [简体中文](README_zh-CN.md)**

</div>

---

## Overview

**BRPA (Boundary-guided Region Propagation Attention)** is a PyTorch attention module that starts from an estimated seed map and iteratively extends spatial responses under an optional boundary barrier. The resulting attention map can be refined and used with an optional channel modulation branch to recalibrate the input feature map.

The implementation provides switches for **component ablations**, **propagation depth**, **spreading operators**, **propagation rate**, **boundary barriers**, and **output recalibration**. It is a **feature-processing module**, not a complete detector or an end-to-end training pipeline.

### Module at a glance

```mermaid
flowchart LR
    X["Input feature X"] --> S["Seed prediction"]
    X --> B["Boundary prediction"]
    S --> P["Iterative region propagation"]
    B -. "barrier G(B)" .-> P
    S -. "original seed S₀" .-> R["Attention refinement"]
    B -. "boundary map B" .-> R
    P --> R
    X --> C["Channel modulation"]
    R --> F["Output recalibration"]
    C -. "optional C" .-> F
    X --> F
    F --> Y["Output feature Y"]
    style S fill:#e5f2ff,stroke:#4784c7,color:#153b60
    style B fill:#fff0e9,stroke:#e58b62,color:#633719
    style P fill:#e8f5ed,stroke:#52a978,color:#194d31
    style R fill:#f0ebff,stroke:#9473d1,color:#432c69
    style F fill:#e9f0ff,stroke:#6a88cf,color:#273d72
```

*The diagram shows the complete module. Individual ablation variants omit the corresponding optional branches.*

## Quick start

### 1. Install the requirement

Use an environment with a working PyTorch installation:

```bash
python -m pip install -r requirements.txt
```

The BRPA module uses **PyTorch**.

### 2. Run a standalone forward pass

```python
import torch
from BRPA import BRPA

x = torch.randn(2, 64, 40, 40)  # [batch, channels, height, width]
module = BRPA(channels=64, steps=2)
y = module(x)

print(x.shape, y.shape)  # torch.Size([2, 64, 40, 40]) x 2
```

Try the runnable example:

```bash
python examples/basic_usage.py
```

### 3. Select the complete component configuration

The default configuration enables seed prediction, boundary-guided propagation and spatial refinement:

```python
# BRPA.py — default settings
COMPONENT_VARIANT = "seed_prop_boundary_refine"
PROP_STEPS = 4
ENABLE_CHANNEL = False
```

To activate **all BRPA branches**, edit `BRPA.py` *before instantiating the model*:

```python
COMPONENT_VARIANT = "full"
PROP_OPERATOR = "maxpool3"
BARRIER_MODE = "soft"
RECALIBRATION_MODE = "full"
# Set PROP_STEPS to the depth required by your experiment.
```

`BRPA(channels=64, steps=2)` explicitly overrides `PROP_STEPS` for that instance.

## Project layout

```text
BRPA-Attention/
├── BRPA.py                            # Searchable, documented BRPA implementation
├── README.md                          # English documentation (this page)
├── README_zh-CN.md                    # 中文说明
├── requirements.txt                   # Runtime dependency
├── .gitignore
├── examples/
│   ├── basic_usage.py                 # Forward pass and backward check
│   └── integration_example.py         # Minimal feature-block integration
├── tests/
│   ├── test_brpa.py                   # Behavior and shape checks
│   └── test_source_compatibility.py   # Implementation compatibility checks
├── docs/
│   ├── METHOD.md                      # Implementation-based method description
│   ├── METHOD_zh-CN.md                # 中文数学原理与参数说明
│   ├── GITHUB_PUBLISH_zh-CN.md        # BRPA project resources
│   └── SOURCE_PROVENANCE.md          # BRPA implementation and file index
```

## Tests

Run:

```bash
python -m unittest discover -s tests -v
python BRPA.py
```

The tests cover module behavior, feature shapes and configuration compatibility. See [implementation notes](docs/SOURCE_PROVENANCE.md).


## Citation and license

This project is licensed under the MIT License.
---

<div align="center">

**BRPA** · Boundary-guided Region Propagation Attention

[Source code](BRPA.py) · [Method](docs/METHOD.md) · [中文版](README_zh-CN.md) · [Project resources](docs/GITHUB_PUBLISH_zh-CN.md)

</div>


## Dataset access

The project dataset can be obtained from this external download page:

- [Dataset download on CSDN](https://download.csdn.net/download/FL1623863129/89648907)

Please follow the access conditions and usage terms shown by the dataset provider.

## Android engineering application

[Download BRPA Engineering v1.1.0 APK](https://github.com/xieweihao1/BRPA-Attention/releases/download/android-v1.1.0/BRPA-Engineering.apk) · [Release notes](https://github.com/xieweihao1/BRPA-Attention/releases/tag/android-v1.1.0)

The Android deployment app supports offline BRPA detection, live front/rear camera inference, image detection, video-frame extraction, inspection-log search, snapshot saving and local CSV/JSON/ZIP export. The interface supports Chinese, English and Arabic (RTL).

Requires **Android 7.0+ and arm64-v8a**. Allow camera access for live detection. Enter a task/asset ID, open **Live detection**, then tap **Start**; use **Save current frame** to add a record. The camera stops when the app enters the background.

The APK uses a development signing key for local engineering deployment and demonstration. SHA-256: `468420b002ea433e1c77dcb7476ebc58a0007c5b71ff21698a6effc98830314a`.
