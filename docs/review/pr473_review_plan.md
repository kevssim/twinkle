# PR #473 Review 学习计划

PR：[feat(cs): 支持 DeepSeek-V4 在多机 NPU 上进行多租户 LoRA SFT](https://github.com/modelscope/twinkle/pull/473)

规模：+717 / -209，26 个文件。

学习分两个阶段：先补前置知识，再按模块讲代码改动。每一步讲完后确认理解，再进入下一步。

## 阶段一：前置知识（从 PyTorch 训练出发）

### 第 1 步：MoE 模型结构

- MoE（混合专家）层由 router 和多个专家组成。router 决定每个 token 交给哪几个专家处理。
- HF Transformers 里的“打包专家”写法：所有专家的权重放进一个 3D 张量。`gate_up_proj` 的形状是 `[E, out, in]`，`down_proj` 同理。
- 小例子：4 个专家，hidden=64，intermediate=32。
- DeepSeek-V4 的特殊之处：`hidden = 2 × intermediate`，所以 `gate_up_proj` 的后两维相等，是方阵。这是后面一个 bug 的根源。

### 第 2 步：LoRA 与多租户 LoRA

- LoRA 的基本形式：$W' = W + BA$。A 用 kaiming 初始化，B 初始化为 0。
- `target_modules` 与 `target_parameters` 的区别：前者把 LoRA 挂在 `nn.Linear` 模块上，后者直接挂在 3D 专家参数上。
- 多租户：一份基础权重，多个 LoRA 槽位（slot），每个租户占用一个。切换租户就是切换当前激活的槽位。
- `torch.nn.utils.parametrize`：前向计算时临时算出 $W + BA$，替换原参数。

### 第 3 步：分布式训练中的 FSDP2 与 EP

- FSDP2：参数被切成 DTensor 分片，前向前 all-gather 拼成完整参数，用完再释放。要理解 `to_local()` 与 `full_tensor()` 的区别。
- EP（专家并行）：按专家维度切分，例如 4 个专家分到 2 个 rank，每个 rank 持有 2 个。代码用 `_ep_local_start` 和 `_ep_local_end` 记录本 rank 持有的范围。
- 两者叠加后的问题：LoRA 槽位什么时候建、按哪一维切、保存时按哪一维 gather 回来。

### 第 4 步：Ray 资源调度

- placement group 与 bundle 的概念。
- 两种放置策略：`STRICT_PACK` 要求所有 bundle 在同一台机器上，`STRICT_SPREAD` 要求每个 bundle 在不同机器上。
- 用例子说明为什么“2 台机器各 16 卡”在旧逻辑下凑不出一个 32 卡实例。

### 第 5 步：NPU grouped matmul

- `npu_grouped_matmul` 要求权重布局是 `[E, in, out]`，而 `F.linear` 用的是 `[E, out, in]`。
- 只看 `gate_up_proj` 一个张量，为什么在方阵情况下判断不出布局。

## 阶段二：代码改动（按 PR 描述的四块）

### 第 6 步：跨节点资源分配

- 涉及文件：
  - `twinkle_cs/server/src/twinkle_server/resources/allocation.py`
  - `src/twinkle/infra/_ray/resource_manager.py`
  - `src/twinkle/infra/_ray/ray_helper.py`
  - `twinkle_cs/server/src/twinkle_server/config/training.py`
- 改动内容：每个节点对应一个 bundle，探测每个节点的 IP 和本地设备编号，再按 bundle 把 worker 放到对应节点。
- 审查重点：master 地址怎么选，设备顺序是否一致，配置校验是否完整。

### 第 7 步：NPU MoE 计算

- 涉及文件：`src/twinkle/kernel/ops/moe/npu.py`
- 改动内容：
  - 联合 `gate_up_proj` 和 `down_proj` 两个张量判断布局。
  - 保留模型自定义的门控函数 `_apply_gate`。
  - 参数被 parametrize 时不走权重缓存，避免切换租户后复用上一个租户的专家权重。
- 这一块代码量小、逻辑独立，适合先练手。

### 第 8 步：专家 LoRA 在 EP + FSDP 下的生命周期

- 涉及文件：
  - `src/twinkle/model/multi_lora_target_parameters.py`
  - `src/twinkle/model/multi_lora.py`
  - `src/twinkle/model/transformers/moe/expert_parallel.py`
  - `src/twinkle/model/transformers/strategy/native_fsdp.py`
  - `src/twinkle/model/transformers/multi_lora_transformers.py`
  - `src/twinkle/model/transformers/transformers.py`
- 按时间线讲：
  1. 创建槽位：meta 设备上不初始化（`defer_initial_weights`）。
  2. EP 切分：`clone=False` 时复用原存储。
  3. FSDP 包装。
  4. 前向时激活槽位：`parametrize_slot` 使用 `unsafe=True`，并且要等 FSDP 把参数拼完整之后才执行。
  5. 保存时按专家维度 gather（`_ep_expert_state_dict_gather_dim`）。
  6. 释放槽位时重置为初始权重。
- 这是全 PR 最复杂、风险最高的部分，会花最多时间。

### 第 9 步：示例与测试

- 涉及文件：
  - `cookbook/client/server/transformer/server_config_dsv4_0731_npu_multinode.yaml`
  - `cookbook/client/twinkle/dsv4_multi_lora_sft.py`
  - `tests/moe/test_ep_multi_lora_target_parameters.py`
- 新测试用一个极小的 DSV4 模型验证：两个租户分别训练、分别保存，彼此的权重不会互相覆盖。
- 讨论这些测试覆盖了什么、没覆盖什么。

### 第 10 步：审查清单

把前面各步发现的疑点汇总成可以直接写进 review 的评论点，例如：

- 按 3D 形状判断 gather 维度，会不会误伤其他参数。
- `release_lora` 调整执行顺序后，异常路径是否安全。
- 单节点行为有没有回归。

## 附：与 PR #503 的关系

两个 PR 的 `npu.py`、`expert_parallel.py`、`transformers.py`（EP 存储复用部分）改动逐行相同。`native_fsdp.py` 有分歧：#473 的 `_ep_expert_state_dict_gather_dim` 新增了 `shape` 参数，#503 没有。哪个先合，另一个就需要 rebase 并解决冲突。
