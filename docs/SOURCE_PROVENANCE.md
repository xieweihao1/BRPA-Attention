# BRPA implementation / BRPA 实现说明

## Module / 模块

[`BRPA.py`](../BRPA.py) defines the `BRPA` PyTorch module with seed prediction, boundary-guided region propagation, spatial refinement and optional channel modulation.

`BRPA.py` 提供种子预测、边界引导区域传播、空间细化与可选的通道调制，通过配置变量选择组件组合与传播方式。

## Configuration / 配置

- `COMPONENT_VARIANT`: component combination / 组件组合。
- `PROP_STEPS`: propagation iterations / 传播次数。
- `PROP_OPERATOR`: neighborhood operator / 邻域传播算子。
- `PROP_RATE_MODE`: learnable or fixed propagation rate / 可学习或固定传播率。
- `BARRIER_MODE`: boundary gate / 边界门控。
- `RECALIBRATION_MODE`: output recalibration / 输出重校准。

The constructor argument `steps` overrides `PROP_STEPS` for the current instance. `COMPONENT_VARIANT="full"` enables all branches.

构造函数的 `steps` 参数覆盖当前实例的 `PROP_STEPS`；`COMPONENT_VARIANT="full"` 启用全部分支。

## Files / 文件

- [English method description](METHOD.md)
- [中文原理与参数说明](METHOD_zh-CN.md)
- [Forward/backward example / 前向与反向示例](../examples/basic_usage.py)
- [Feature-block integration / 特征块集成](../examples/integration_example.py)
- [Module tests / 模块测试](../tests/test_brpa.py)
- [Project resources / 项目资源](GITHUB_PUBLISH_zh-CN.md)
