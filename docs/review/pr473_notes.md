# PR #473 Review 学习笔记

学习计划见 [pr473_review_plan.md](./pr473_review_plan.md)。本文按计划顺序记录前置知识和代码讲解。

---

## 第 1 步：MoE 模型结构

### 1.1 从普通 FFN 说起

Transformer 每一层由 attention 和 FFN（前馈网络）组成。现在主流模型的 FFN 是 SwiGLU 结构，有三个线性层：

```python
def ffn(x):                      # x: [hidden]
    gate = gate_proj(x)          # [intermediate]
    up   = up_proj(x)            # [intermediate]
    return down_proj(silu(gate) * up)   # [hidden]
```

所有 token 都经过同一个 FFN。参数量越大，每个 token 的计算量也越大。

### 1.2 MoE：多个 FFN，每个 token 只选几个

MoE（Mixture of Experts，混合专家）把一个 FFN 换成 **E 个小 FFN**，每个小 FFN 叫一个**专家（expert）**。另外加一个 **router**（也叫 gate），负责给每个 token 挑 top-k 个专家：

```
token x ──► router ──► 选出专家 2、3，权重 0.6、0.4
                │
                ├──► expert 2(x) × 0.6 ─┐
                └──► expert 3(x) × 0.4 ─┴─► 加起来作为输出
```

好处是模型总参数量很大（E 个专家），但每个 token 只算 k 个专家，计算量小。

DeepSeek-V4 的默认配置：`n_routed_experts=256`，`num_experts_per_tok=6`。也就是说有 256 个专家，每个 token 选 6 个。此外还有 1 个所有 token 都会经过的共享专家（`shared_experts`），本 PR 不涉及它。

### 1.3 HF 的“打包专家”写法

如果每个专家都是一个独立的 `nn.Linear`，256 个专家就有 256×3 个模块，计算时要循环，速度很慢。新版 HF Transformers 把所有专家的权重**打包成一个 3D 张量**。下面是 DeepSeek-V4 的写法（`transformers/models/deepseek_v4/modeling_deepseek_v4.py`）：

```python
class DeepseekV4Experts(nn.Module):
    def __init__(self, config):
        self.gate_up_proj = nn.Parameter(torch.empty(E, 2 * I, H))   # [E, out, in]
        self.down_proj    = nn.Parameter(torch.empty(E, H, I))       # [E, out, in]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        for expert_idx in 被选中的专家:
            current = self._apply_gate(F.linear(x, self.gate_up_proj[expert_idx]))
            current = F.linear(current, self.down_proj[expert_idx]) * 权重
            ...

    def _apply_gate(self, gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        gate = gate.clamp(max=self.limit)                    # DSV4 特有的截断
        up = up.clamp(min=-self.limit, max=self.limit)
        return self.act_fn(gate) * up
```

要记住三点：

1. **`gate_up_proj` 把 gate 和 up 拼在了一起**，所以输出维度是 `2 * I`。计算后用 `chunk(2)` 拆开。
2. **3D 张量的第 0 维是专家编号**。`gate_up_proj[e]` 就是第 e 个专家的权重矩阵。
3. **后两维遵循 `F.linear` 的约定 `[out, in]`**。`F.linear(x, W)` 计算的是 `x @ W.T`，所以 W 的形状是 `[out_features, in_features]`。

符号约定（后文通用）：

| 符号 | 含义 |
|---|---|
| E | 专家数（num_experts） |
| H | hidden size，模型主干维度 |
| I | 专家的 intermediate size |

对应形状：

| 参数 | 形状 `[E, out, in]` | 作用 |
|---|---|---|
| `gate_up_proj` | `[E, 2I, H]` | H → 2I |
| `down_proj` | `[E, H, I]` | I → H |

### 1.4 DeepSeek-V4 的特殊点：`gate_up_proj` 是方阵

DeepSeek-V4 默认配置为 `hidden_size=4096`、`moe_intermediate_size=2048`，即 **H = 2I**。代入上表：

- `gate_up_proj`：`[E, 2I, H] = [E, 4096, 4096]`，**后两维相等**。
- `down_proj`：`[E, H, I] = [E, 4096, 2048]`，不是方阵。

为什么这很重要？有些计算后端（比如第 5 步要讲的 NPU grouped matmul）需要的布局是 `[E, in, out]`，和 HF 的 `[E, out, in]` 正好相反。代码需要判断“当前张量是哪种布局，要不要转置”。

旧代码只看 `gate_up_proj` 自己的形状：

```python
if gate_up_proj.shape[1] == hidden_dim:      # 第 1 维是 H，认为已经是 [E, in, out]
    不转置
elif gate_up_proj.shape[2] == hidden_dim:    # 第 2 维是 H，认为是 [E, out, in]
    转置
```

对方阵 `[E, 4096, 4096]` 来说，第 1 维就等于 H，于是走了“不转置”分支。但它实际是 `[E, out, in]`，本该转置。**形状对得上，所以不会报错，但算出来的结果是错的。** 这种 bug 很难发现。

### 1.5 小例子（可直接运行）

用很小的维度模拟 DSV4：E=4，H=8，I=4（满足 H=2I），top-k=2，共 3 个 token。

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
E, H, I, K = 4, 8, 4, 2
gate_up = torch.randn(E, 2*I, H)        # [4, 8, 8]  方阵
down    = torch.randn(E, H, I)          # [4, 8, 4]
x = torch.randn(3, H)                   # 3 个 token

# router：给每个 token 打分，选 top-2 专家
router_w = torch.randn(E, H)
scores = torch.sigmoid(x @ router_w.T)
w, idx = scores.topk(K, dim=-1)
w = w / w.sum(-1, keepdim=True)
print(idx.tolist())                     # [[2, 3], [1, 0], [0, 1]]

# 专家计算：逐 token、逐专家
out = torch.zeros_like(x)
for t in range(3):
    for k in range(K):
        e = idx[t, k]
        h = F.linear(x[t], gate_up[e])  # [2I]
        g, u = h.chunk(2)
        a = F.silu(g) * u               # [I]
        out[t] += w[t, k] * F.linear(a, down[e])

# 换成 [E, in, out] 布局时必须转置
gu_g = gate_up.transpose(1, 2)
right = x[0] @ gu_g[idx[0, 0]]          # 正确：转置后再乘
wrong = x[0] @ gate_up[idx[0, 0]]       # 错误：忘了转置
print(right.shape == wrong.shape)       # True   形状一样，不报错
print(torch.allclose(right, wrong))     # False  结果不同
```

我在本地跑过，最后两行输出 `True` 和 `False`。这就是 1.4 说的 bug：方阵情况下转错方向，形状完全一致，结果却是错的。

### 1.6 和 PR #473 的关系

| 本节知识点 | PR 中对应的改动 |
|---|---|
| 打包专家的 3D 权重 `[E, out, in]` | LoRA 要挂在这两个 3D 参数上（`target_parameters`），第 2 步讲 |
| 第 0 维是专家维 | EP 按第 0 维切分专家，保存时也按这一维拼回去，第 3 步讲 |
| `gate_up_proj` 是方阵 | `npu.py` 改为结合 `down_proj` 一起判断布局，第 5、7 步讲 |
| `_apply_gate` 有 DSV4 特有的 clamp | `npu.py` 不再一律使用 `npu_swiglu`，而是保留模型自定义的 `_apply_gate`，第 7 步讲 |

### 1.7 自测问题

1. 一个 token 在 DSV4 的 MoE 层里，会经过多少个路由专家？
2. `gate_up_proj[5]` 表示什么？它的形状是多少？
3. 为什么只看 `gate_up_proj` 的形状，判断不出 DSV4 的权重布局？还需要看哪个张量？

<details>
<summary>参考答案</summary>

1. 6 个路由专家（`num_experts_per_tok=6`），另外还会经过共享专家。
2. 第 5 号专家的 gate+up 合并权重，形状是 `[2I, H]`，DSV4 默认为 `[4096, 4096]`。
3. 因为 2I = H，后两维相等，两种布局的形状完全一样。需要再看 `down_proj`：它是 `[E, H, I]`，H ≠ I，可以区分出布局。

</details>

---

## 第 2 步：LoRA 与多租户 LoRA

### 2.1 LoRA 的基本形式

全量微调要更新整个权重 W。LoRA 冻结 W，只训练两个小矩阵 A、B：

$$W' = W + \Delta W,\quad \Delta W = B A \cdot \text{scaling}$$

| 张量 | 形状 | 初始化 |
|---|---|---|
| W | `[out, in]` | 预训练权重，冻结 |
| A | `[r, in]` | kaiming 均匀分布（随机） |
| B | `[out, r]` | **全 0** |
| scaling | 标量 | `lora_alpha / r` |

r 通常是 8、16、32 这样的小数，远小于 in 和 out，所以可训练参数很少。

**为什么 B 初始化为 0？** 这样一开始 $BA = 0$，模型输出和原模型完全一样，训练从原模型出发。A 不能也是 0，否则 A、B 的梯度都是 0，永远学不动。

这一点在后面很重要：**“重置一个 LoRA”就是把 A 恢复成某个随机初始值、把 B 清零。**

### 2.2 两种挂载方式：`target_modules` 与 `target_parameters`

**`target_modules`：挂在 `nn.Linear` 模块上（常见做法）**

PEFT 把目标 `nn.Linear` 包一层 `LoraLayer`，前向时额外算一条支路：

```python
def forward(self, x):
    result = self.base_layer(x)                        # x @ W.T
    result += lora_B(lora_A(x)) * scaling              # 不需要真的算出 ΔW
    return result
```

**`target_parameters`：直接挂在参数上（本 PR 用的方式）**

第 1 步讲过，MoE 专家的权重是 3D 的 `nn.Parameter`，比如 `gate_up_proj: [E, 2I, H]`，**它根本不是 `nn.Linear`**，没法套上面的写法。只能直接修改权重本身：前向时把 `W + ΔW` 算出来，替换掉原来的 `W`。

对 3D 专家参数，每个专家有自己的一对 A、B：

| 张量 | 形状 |
|---|---|
| W | `[E, out, in]` |
| lora_A | `[E, r, in]` |
| lora_B | `[E, out, r]` |
| ΔW | `[E, out, in]`，按专家逐个计算 B[e] @ A[e] |

twinkle 的实现（`multi_lora_target_parameters.py` 的 `get_delta_weight`）：

```python
torch.einsum('e o r, e r i -> e o i', weight_B, weight_A) * scaling
```

这就是“对每个专家 e，算 `B[e] @ A[e]`”的批量写法。

PR 里服务端配置的 `target_parameters` 是 `mlp.experts.gate_up_proj` 和 `mlp.experts.down_proj`，就是第 1 步讲的那两个 3D 张量。

### 2.3 `torch.nn.utils.parametrize`：前向时临时替换权重

“前向时把 W 换成 W + ΔW”在 PyTorch 里有现成工具：parametrize。

```python
from torch.nn.utils import parametrize

class AddDelta(nn.Module):
    def forward(self, w):          # w 是原始权重
        return w + delta           # 返回的结果会被当作新的权重

parametrize.register_parametrization(lin, "weight", AddDelta())
lin.weight                         # 每次访问都会算一遍 original + delta
lin.parametrizations.weight.original   # 原始权重存在这里
parametrize.remove_parametrizations(lin, "weight", leave_parametrized=False)   # 拆掉，恢复原样
```

注册后发生了三件事：

1. 原始参数被移到 `module.parametrizations.<name>.original`。
2. `module.<name>` 变成一个属性，每次访问时调用 `AddDelta.forward(original)` 现算。
3. 反向传播时，梯度会流到 `delta` 里的可训练参数（也就是 LoRA 的 A、B）。

twinkle 中对应的类是 `LoraParameterProxy`：

```python
class LoraParameterProxy(nn.Module):
    def forward(self, weight):
        return weight + self.LoraWrapper.get_delta_weight(self.slot_name)
```

`activate()` 是一个上下文管理器：进入时注册 parametrization，退出时拆除。所以**只有在 `with activate(slot):` 里面，专家权重才带有 LoRA**。

**要注意的点（第 3、8 步会再讲）**：注册 parametrization 会把参数从原来的位置挪走。而 FSDP 在前向前后也会替换参数（分片 ↔ 完整）。两者都在动“同一个参数”，谁先谁后很关键。PR 里给 `register_parametrization` 加了 `unsafe=True`，并把 `activate` 推迟到专家 forward 内部执行，就是为了处理这个问题。

### 2.4 多租户 LoRA：一份基座，多个槽位

**场景**：两个用户（租户 A、B）都想在 DeepSeek-V4 上训练自己的 LoRA。基座太大，不可能每人一份。于是共享一份冻结的基座，每人只训练自己的 A、B。

**twinkle 的做法：预分配槽位（slot）**

启动时一次性创建 `max_loras` 个槽位，命名为 `lora_0`、`lora_1`……每个槽位都按最大秩 `max_r` 分配空间。租户来了就“借”一个空槽位，走了就“还”回去。

```
启动时：  lora_0 [空]   lora_1 [空]   lora_2 [空]
A 加入：  lora_0 [A]    lora_1 [空]   lora_2 [空]
B 加入：  lora_0 [A]    lora_1 [B]    lora_2 [空]
A 离开：  lora_0 [空,已重置]  lora_1 [B]   lora_2 [空]
```

**为什么要预分配，而不是用到时再创建？**

因为 FSDP 包装模型、创建优化器的时候，参数集合就固定了。训练中途新增参数，就要重新包装 FSDP，代价很大，而且容易出错。预分配后，参数集合从一开始就不变，切换租户只是改“用哪个槽位”。

**租户的秩比 `max_r` 小怎么办？** 只用前 r 行/列：

```python
weight_A = lora_A[slot][:, :r, :]     # [E, r, in]
weight_B = lora_B[slot][:, :, :r]     # [E, out, r]
```

**一个租户的生命周期**（对应 twinkle 中的函数）：

| 阶段 | 函数 | 做什么 |
|---|---|---|
| 建槽位 | `MultiLora.patch` / `TargetParameterLoraManager.patch` | 给每个目标参数创建 `max_loras` 个槽位，A 随机初始化、B 置 0，并**保存一份 A 的初始值** |
| 加入 | `acquire_lora` | 找一个空槽位，记录租户名到槽位的映射，按租户的 r 和 alpha 设置 scaling |
| 训练 | `adapter(tenant)` 上下文 | 激活租户的槽位，前向和反向只涉及这个槽位的 A、B |
| 保存 | `get_state_dict` | 取出该槽位前 r 维的 A、B，存成 PEFT 格式 |
| 离开 | `release_lora` | **把 A 恢复成保存的初始值，B 清零**，槽位变回空闲 |

**为什么要保存 A 的初始值？** 槽位被下一个租户复用时，应该和“全新槽位”一样干净。B 清零很容易，A 必须恢复成某个随机值。twinkle 选择恢复成第一次初始化时的那份值，所以要提前存一份（`_initial_lora_A` / `lora_A_weights`）。

**twinkle 里有两套槽位管理**，本 PR 两套都改了：

| 类 | 文件 | 负责 |
|---|---|---|
| `MultiLora` | `multi_lora.py` | `target_modules` 类型的 LoRA（基于 PEFT 的 `nn.Linear` 包装） |
| `TargetParameterLoraManager` / `TargetParameterLoraWrapper` | `multi_lora_target_parameters.py` | `target_parameters` 类型的 LoRA（3D 专家参数） |

`MultiLora` 持有一个 `TargetParameterLoraManager`，acquire 和 release 时会一起调用。

### 2.5 小例子（可直接运行）

模拟两个槽位挂在 3D 专家参数 `down_proj: [E, H, I]` 上，租户 A 用 `lora_0`（r=2），租户 B 用 `lora_1`（r=4）。

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils import parametrize
torch.manual_seed(0)

E, H, I, max_r = 4, 8, 4, 4
class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = nn.Parameter(torch.randn(E, H, I), requires_grad=False)  # [E, out, in] 冻结
    def forward(self, x, e):
        return F.linear(x, self.down_proj[e])
experts = Experts()

# 预分配两个槽位，都按 max_r 分配
slots = {}
for name in ["lora_0", "lora_1"]:
    a = nn.Parameter(torch.empty(E, max_r, I)); nn.init.kaiming_uniform_(a, a=math.sqrt(5))
    b = nn.Parameter(torch.zeros(E, H, max_r))
    slots[name] = (a, b)
cfg = {"lora_0": (2, 4.0), "lora_1": (4, 8.0)}      # 每个租户自己的 (r, alpha)

class Proxy(nn.Module):                               # 对应 LoraParameterProxy
    def __init__(self, slot): super().__init__(); self.slot = slot
    def forward(self, w):
        a, b = slots[self.slot]; r, alpha = cfg[self.slot]
        delta = torch.einsum('eor,eri->eoi', b[:, :, :r], a[:, :r, :]) * (alpha / r)
        return w + delta

def run(slot, x, e):                                  # 对应 activate(slot)
    parametrize.register_parametrization(experts, "down_proj", Proxy(slot))
    try:
        return experts(x, e)
    finally:
        parametrize.remove_parametrizations(experts, "down_proj", leave_parametrized=False)

xi = torch.randn(2, I)
opt = torch.optim.SGD(list(slots["lora_0"]), lr=0.1)  # 租户 A 的优化器只管 lora_0
loss = run("lora_0", xi, 1).pow(2).mean(); loss.backward(); opt.step()

print(experts.down_proj.grad is None)                 # True  基座没有梯度
print(slots["lora_0"][1].abs().sum() > 0)             # True  A 的 B 矩阵被更新了
print(slots["lora_1"][1].abs().sum() == 0)            # True  B 的槽位没被碰
print(torch.allclose(run("lora_1", xi, 1),
                     F.linear(xi, experts.down_proj[1])))  # True  B 的 LoRA 还是 0，等于基座
```

我在本地跑过，四行输出都是 `True`。这几行验证的就是多租户的核心要求：**共享基座不变，各租户的 LoRA 互不干扰。**

### 2.6 和 PR #473 的关系

| 本节知识点 | PR 中对应的改动 |
|---|---|
| 建槽位时 A 要随机初始化并保存初始值 | 模型先在 meta 设备上创建，没有真实数据，无法初始化。PR 新增 `defer_initial_weights`：建槽位时先不存初始值，等权重真正落到设备上（FSDP 分片后）再调用 `save_initial_weights()` 存**本地分片**的值。第 8 步讲 |
| `release` 要把 A 恢复成初始值 | `reset_slot` 新增分支：如果存的是本地分片，就直接拷到 `param.to_local()` 上，不再自己切 EP 范围。第 8 步讲 |
| parametrize 会挪动参数 | `activate` 拆成 `activate` 和 `parametrize_slot`。装了 EP forward 的模块只记录当前槽位，真正的注册放到专家 forward 内部，而且加了 `unsafe=True`。第 8 步讲 |
| `release_lora` 的执行顺序 | PR 把“清空租户信息”挪到“重置权重”之后，并去掉了 `try/except ValueError`。第 10 步审查时要看这个改动对异常路径的影响 |
| 保存/加载 A、B | `set_state_dict` 改为先校验 A、B 两个张量都合法，再一起写入；新增 `checkpoint_keys` 兼容旧版多一层 `base_model.model.` 前缀的 key |

### 2.7 自测问题

1. LoRA 中 B 初始化为 0 有什么作用？A 能不能也初始化为 0？
2. 为什么 MoE 专家权重不能用 `target_modules` 挂 LoRA，而要用 `target_parameters`？
3. 租户 r=8、`max_r=32`，槽位里 `lora_A` 的形状是多少？实际参与计算的是哪一部分？
4. 租户离开后，它的槽位要做什么处理？为什么需要提前保存 A 的初始值？

<details>
<summary>参考答案</summary>

1. 让初始时 $\Delta W = 0$，模型从原模型出发。A 不能为 0，否则 A、B 的梯度都是 0，训练不动。
2. 专家权重是 3D 的 `nn.Parameter`，不是 `nn.Linear` 模块。只能在参数层面替换成 $W + \Delta W$。
3. 槽位形状是 `[E, 32, in]`，实际只用 `[:, :8, :]`。
4. A 恢复成初始值，B 清零，让槽位回到全新状态，供下一个租户复用。A 的初始值是随机的，不提前存一份就无法恢复。

</details>

---

## 第 3 步：分布式训练中的 FSDP2 与 EP

### 3.1 为什么需要两种并行

DeepSeek-V4-Flash 的 BF16 权重远超单张卡的显存。PR 里一个模型实例要用 32 张 NPU（2 台机器 × 16 张）。需要解决两件事：

1. **权重放不下**：要把每个参数切开，每张卡只存一部分。这是 FSDP 做的事。
2. **专家太多**：256 个专家如果每张卡都要算全部，计算和显存都浪费。更好的做法是每张卡只负责一部分专家，token 发到对应的卡上去算。这是 EP 做的事。

### 3.2 FSDP2：参数切片，用时拼回

FSDP（Fully Sharded Data Parallel）的思路：**平时每张卡只存参数的 1/N，计算时临时拼完整，算完立刻丢掉。**

FSDP2 是 PyTorch 新版 FSDP，接口是 `fully_shard(module, mesh=...)`。被包装后，参数会变成 **DTensor**（分布式张量）：

```python
d = distribute_tensor(full, mesh, [Shard(0)])   # 按第 0 维切到各卡
d.shape            # 逻辑上的完整形状，例如 (4, 3)
d.to_local()       # 本卡实际持有的那一片，例如 (2, 3)
d.full_tensor()    # 所有卡通信拼回完整张量（集合通信，所有卡都要调用）
```

我用 2 个进程在 CPU 上跑过（gloo 后端），`full = arange(12).reshape(4, 3)`，按第 0 维切：

```
rank0 global shape=(4, 3) local=[[0,1,2],[3,4,5]]
rank1 global shape=(4, 3) local=[[6,7,8],[9,10,11]]
full_tensor equals original: True
```

**一层的前向和反向过程**：

```
前向前：all-gather    各卡的分片 → 完整参数（unshard）
前向：  用完整参数计算
前向后：丢掉完整参数，只留分片（reshard）
反向前：再 all-gather 一次
反向后：reduce-scatter  梯度求和后再切开，每卡只留自己那片的梯度
```

**审查时要记住的两点**：

- **`to_local()` 与 `full_tensor()` 不一样**。前者只是本卡的一片，后者需要通信。保存、重置这类操作用的是哪一个，结果完全不同。
- **前向期间，模块上的参数会被 FSDP 换掉**：前向前换成完整张量，前向后换回分片。第 2 步讲的 parametrize 也会挪动参数。两者叠在一起时，谁先发生非常关键。

### 3.3 EP：每张卡只管一部分专家

EP（Expert Parallel，专家并行）：把 E 个专家**按第 0 维（专家维）**平均分到 `ep_size` 张卡上。

例子：4 个专家，`ep_size=2`：

```
EP rank 0：专家 0、1     gate_up_proj 本地形状 [2, 2I, H]
EP rank 1：专家 2、3     gate_up_proj 本地形状 [2, 2I, H]
```

twinkle 的实现（`expert_parallel.py` 的 `shard_experts`）：

```python
experts_per_rank = num_experts // ep_world_size
local_start = ep_rank * experts_per_rank
local_end   = local_start + experts_per_rank
experts.gate_up_proj = nn.Parameter(gate_up_proj.data[local_start:local_end].clone())
block.experts._ep_local_start = local_start        # 后面很多地方靠这两个属性判断“是否做了 EP”
block.experts._ep_local_end   = local_end
```

注意这里**换了一个新的 `nn.Parameter` 对象**。任何提前拿到旧参数引用的东西（比如优化器、parametrize）都会失效。

**token 怎么送到正确的卡上？** twinkle 替换了 MoE block 的 forward（`patch_forward`），流程是：

```
1. router            每张卡给自己的 token 选专家
2. all_to_all        把 token 发到“持有该专家的卡”
3. block.experts(…)  每张卡用本地专家计算收到的 token
4. all_to_all        把结果发回 token 原来所在的卡，按路由权重加权求和
```

第 3 步特意通过 `block.experts(...)`（即 `nn.Module.__call__`）调用，而不是直接调函数。这样 FSDP 注册在 experts 模块上的 unshard/reshard 钩子才会触发。专家的实际计算是 `_install_ep_forward` 装上去的 `ep_forward`。

### 3.4 EP + FSDP 叠加：二维网格

专家参数既要按 EP 切，又要按 FSDP 切。twinkle 把所有卡排成二维网格 `[ep, ep_fsdp]`（`native_fsdp.py` 的 `_build_ep_fsdp_device_mesh`）：

```python
mesh = np.arange(world_size).reshape(ep_size, ep_fsdp_size)   # 维度名 ('ep', 'ep_fsdp')
```

以 PR 测试用的配置为例：4 张卡，`ep_size=2`，`ep_fsdp_size=2`：

```
             ep_fsdp=0   ep_fsdp=1
ep=0  →      rank 0      rank 1        持有专家 0、1
ep=1  →      rank 2      rank 3        持有专家 2、3
```

- **同一行的卡持有相同的专家**，它们之间再用 FSDP 切分这些专家参数。因为第 0 维已经被 EP 用掉了，所以按**第 1 维**切（代码里是 `shard_placement_fn=lambda param: Shard(1)`）。
- **同一列的卡组成 EP 组**（`mesh['ep']`）。all_to_all 发 token、保存时收集专家，都在这个组里做。
- **非专家参数**（attention 等）不走这套网格，而是用普通的 FSDP 在全部 4 张卡上切分。专家参数被放进 `ignored_params`，避免被切两次。

以 `gate_up_proj: [4, 2I, H]` 为例，rank 0 上的变化：

| 阶段 | rank 0 本地形状 | 说明 |
|---|---|---|
| 原始 | `[4, 2I, H]` | 完整 |
| EP 切分后 | `[2, 2I, H]` | 只留专家 0、1 |
| FSDP `Shard(1)` 后 | `[2, I, H]` | 第 1 维再切一半，另一半在 rank 1 |

### 3.5 大模型的加载：`memory_efficient_init`

如果每张卡都先完整加载模型再切分，内存会爆。twinkle 的 `memory_efficient_init` 是这样做的：

```
1. 只有源 rank（rank 0）加载真实权重，其他卡只在 meta 设备上建一个“空壳”（只有形状，没有数据）
2. （开启 EP 时）rank 0 先对完整权重拍一份快照（capture_pre_ep_state），因为 EP 切分会丢掉其他卡的专家
3. 做 EP 切分、fully_shard，把模型结构切好
4. rank 0 按每张卡应得的分片，把权重广播或分发出去（_broadcast_sharded_state_dict）
```

**和 LoRA 的关系**：第 2 步讲过，LoRA 槽位建好后要随机初始化 A 并存初始值。但在 meta 设备上，A 没有真实数据，无法初始化，也无法保存。这就是 PR 引入 `defer_initial_weights` 的原因：先不存，等第 4 步分发完、每张卡有了真实分片后，再存**本地分片**作为初始值。

原代码在 `MultiLoraTransformersModel` 里直接禁止了这个组合：

```python
if self._memory_efficient_init:
    raise NotImplementedError('Expert parallel is not supported with memory_efficient_init')
```

本 PR 删掉了这个限制。DSV4 太大，必须同时开 EP 和 `memory_efficient_init`。

### 3.6 保存：把各卡的专家收集回来

保存 LoRA 时，要把每张卡上的专家分片拼回完整的 `[E, ...]`。代码（`native_fsdp.py`）：

```python
local = torch_util.to_local_tensor(tensor)      # 先取本卡分片（FSDP 部分已处理）
gathered = [torch.empty_like(local) for _ in range(ep_world_size)]
dist.all_gather(gathered, local, group=ep_group)
torch.cat(gathered, dim=_ep_expert_state_dict_gather_dim(name))   # 沿哪一维拼？
```

**沿哪一维拼**由 `_ep_expert_state_dict_gather_dim` 决定。原代码只看参数名：

```python
def _ep_expert_state_dict_gather_dim(name):
    if '_twinkle_lora_' in name: return 0
    if 'lora_B' in name:         return 1     # 为 PEFT 的 2D 扁平格式设计：B 是 [out, r*E]
    return 0
```

这条规则是为 PEFT 自己的格式写的：PEFT 会把专家 LoRA 压扁成 2D，B 的形状是 `[out, r*E]`，专家在第 1 维。但 twinkle 的 `target_parameters` 槽位导出的 B 是 3D 的 `[E, out, r]`，专家在第 0 维。如果 key 里没有 `_twinkle_lora_`（比如已经换成 PEFT 格式的 `...lora_B.weight`），就会被错误地沿第 1 维拼接。

小例子：4 个专家分到 2 张卡，`lora_B` 每张卡是 `[2, 6, 2]`：

```python
full_B = torch.randn(4, 6, 2)
shards = [full_B[0:2], full_B[2:4]]
torch.cat(shards, dim=0).shape   # (4, 6, 2)   正确，和 full_B 完全相等
torch.cat(shards, dim=1).shape   # (2, 12, 2)  错误，专家数变成 2，out 变成 12
```

我在本地跑过，结果和注释一致。**PR 的修复是同时看形状**：3D 张量一律沿第 0 维拼接。

```python
def _ep_expert_state_dict_gather_dim(name, shape=None):
    if (shape is not None and len(shape) == 3) or '_twinkle_lora_' in name:
        return 0
    ...
```

### 3.7 和 PR #473 的关系

| 本节知识点 | PR 中对应的改动 |
|---|---|
| FSDP 前向时替换参数，parametrize 也挪参数 | `_install_ep_forward` 新增 `forward_with_lora`：在专家 forward **内部**（FSDP 已经 unshard 之后）才注册 LoRA parametrization |
| `to_local()` 只是本卡分片 | `save_initial_weights` 和 `reset_slot` 都用 `to_local()` 存取初始值。`_reset_parameter` 同理。审查时要确认“存”和“恢复”用的是同一片 |
| EP 切分会换成新的 Parameter | `_shard_tensor_experts` 新增 `clone=False` 选项：rank 0 已有 pre-EP 快照时，直接复用原存储、不再 clone，节省内存（`can_reuse_pre_ep_tensor_storage`）。LoRA 的 A、B 改为保留原来的 `requires_grad` |
| `memory_efficient_init` 的快照和分发 | 快照从 clone 改为 detach 引用（省一份内存），分发结束后在 `finally` 里释放。LoRA 槽位在 EP 之前就已建好，所以改为从快照（完整专家维）里取 LoRA 源数据再分发 |
| 保存时的 gather 维度 | `_ep_expert_state_dict_gather_dim` 加入 `shape` 判断。多租户保存新增 `_tenant_state_dict`，对专家 LoRA 显式做 EP 收集 |
| CPU 测试用 gloo 后端 | gloo 不支持 FSDP 自定义梯度除数的融合规约，PR 在 CPU 上打开 `set_force_sum_reduction_for_comms` |

**第 10 步审查要回头看的问题**：`len(shape) == 3` 这条规则会作用于所有调用 `_ep_expert_state_dict_gather_dim` 的地方。如果有 3D 张量的专家维不在第 0 维（比如 PEFT 原生格式里其他形状的参数），会不会被误判？

### 3.8 自测问题

1. FSDP2 里 `to_local()` 和 `full_tensor()` 的区别是什么？哪个需要通信？
2. 8 个专家，4 张卡，`ep_size=2`、`ep_fsdp_size=2`。rank 3 持有哪些专家？它和谁在同一个 EP 组里？
3. 为什么专家参数的 FSDP 是按第 1 维切，而不是第 0 维？
4. `memory_efficient_init` 下，为什么 LoRA 的初始值不能在建槽位时保存？
5. 3D 的 `lora_B: [E, out, r]` 被沿第 1 维 all-gather 拼接，会得到什么？

<details>
<summary>参考答案</summary>

1. `to_local()` 返回本卡分片，不通信。`full_tensor()` 通过 all-gather 拼回完整张量，需要所有卡一起调用。
2. 网格为 `[[0,1],[2,3]]`，rank 3 在 ep=1 这一行，持有专家 4–7。它的 EP 组是同一列：rank 1 和 rank 3。
3. 第 0 维已经被 EP 用来分专家了，同一行的卡持有相同的专家，所以 FSDP 只能切剩下的维度。
4. 非源 rank 的模型在 meta 设备上，没有真实数据。要等 rank 0 把权重分发下来、本地分片真正存在之后，才能存。
5. 专家数不变（仍是本地专家数），`out` 维变成 `ep_size` 倍，形状和内容都错了。

</details>

---

## 第 4 步：Ray 资源调度

### 4.1 Ray 在这里做什么

twinkle 的 C/S 服务端用 Ray 管理集群：多台机器各启动一个 Ray 节点，Ray 统一记录每个节点上有多少 CPU、GPU、NPU。服务端要部署一个模型实例时，向 Ray 申请一组设备，然后在这些设备上启动训练 worker（Ray actor）。每个 worker 就是一个 PyTorch 分布式进程（一个 rank）。

本节只讲四个概念：**placement group、bundle、放置策略、bundle_index**。

### 4.2 placement group 和 bundle

**bundle**：一份资源需求，比如 `{"NPU": 16, "CPU": 8}`。**一个 bundle 必须放在同一个节点上**，不能拆开。

**placement group（PG）**：多个 bundle 组成的一次资源预留。PG 创建成功（`pg.ready()`）就表示这些资源已经为你锁定，别人用不了。

```python
from ray.util.placement_group import placement_group
pg = placement_group([{"NPU": 16, "CPU": 8}, {"NPU": 16, "CPU": 8}], strategy="STRICT_SPREAD")
ray.get(pg.ready())     # 等资源预留成功
```

### 4.3 放置策略：`STRICT_PACK` 与 `STRICT_SPREAD`

PG 里有多个 bundle 时，策略决定这些 bundle 怎么分布在节点上：

| 策略 | 含义 |
|---|---|
| `STRICT_PACK` | 所有 bundle **必须在同一个节点**上 |
| `STRICT_SPREAD` | 每个 bundle **必须在不同节点**上 |
| `PACK` / `SPREAD` | 尽量这样做，做不到也行 |

**原代码的问题**：`DevicePool._create_group` 永远只建 1 个 bundle，数量就是全部设备，策略是 `STRICT_PACK`：

```python
bundle = {resource: count, ...}           # count = 32
placement_group([bundle], strategy='STRICT_PACK')
```

一个 bundle 不能跨节点，而两台机器各只有 16 张 NPU，没有任何节点能满足 32 张。这个 PG 永远无法 ready，最后超时报错。

**PR 的做法**：拆成 `num_nodes` 个 bundle，每个 bundle 的数量是 `num_devices // num_nodes`，多节点时用 `STRICT_SPREAD`：

```python
[bundle.copy() for _ in range(num_nodes)]                         # 2 个 {"NPU": 16}
strategy='STRICT_SPREAD' if num_nodes > 1 else 'STRICT_PACK'      # 单节点行为不变
```

### 4.4 bundle_index：把任务钉到指定 bundle 上

PG 建好后，在里面启动任务或 actor 时，要通过调度策略指定放在哪儿：

```python
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
PlacementGroupSchedulingStrategy(placement_group=pg)                                  # 放在 PG 内任意 bundle
PlacementGroupSchedulingStrategy(placement_group=pg, placement_group_bundle_index=1)  # 必须放在第 1 个 bundle
```

不写 `bundle_index`（默认 -1）时，Ray 可以把任务放到 PG 里的**任意一个** bundle 上。单节点时只有一个 bundle，无所谓；多节点时就会出问题，见 4.6。

### 4.5 小例子（可直接运行）

用 `ray.cluster_utils.Cluster` 在本机模拟 2 个节点，每个节点 4 张“NPU”（自定义资源），然后申请 8 张：

```python
import ray
from ray.cluster_utils import Cluster
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

cluster = Cluster(initialize_head=True, head_node_args={"num_cpus": 2, "resources": {"NPU": 4}})
cluster.add_node(num_cpus=2, resources={"NPU": 4})
ray.init(address=cluster.address)

# 旧做法：1 个 bundle 要 8 张，STRICT_PACK
pg = placement_group([{"NPU": 8, "CPU": 1}], strategy="STRICT_PACK")
ready, _ = ray.wait([pg.ready()], timeout=5)
print("STRICT_PACK 1x8 ready:", bool(ready))
remove_placement_group(pg)

# 新做法：2 个 bundle 各 4 张，STRICT_SPREAD
pg = placement_group([{"NPU": 4, "CPU": 1}, {"NPU": 4, "CPU": 1}], strategy="STRICT_SPREAD")
ready, _ = ray.wait([pg.ready()], timeout=30)
print("STRICT_SPREAD 2x4 ready:", bool(ready))

@ray.remote(num_cpus=0.01)
def where():
    return ray.get_runtime_context().get_node_id()[:6]

for i in range(2):
    s = PlacementGroupSchedulingStrategy(placement_group=pg, placement_group_bundle_index=i)
    print(f"bundle {i} -> node", ray.get(where.options(scheduling_strategy=s).remote()))
s = PlacementGroupSchedulingStrategy(placement_group=pg)     # 不指定 bundle_index
print("no bundle_index, 6 tasks ->", sorted(ray.get([where.options(scheduling_strategy=s).remote() for _ in range(6)])))
```

我在本地 Ray 2.59.0 上跑过，输出如下：

```
nodes: [('97943f', 4.0), ('a295db', 4.0)]
STRICT_PACK 1x8 ready: False
STRICT_SPREAD 2x4 ready: True
bundle 0 -> node 97943f
bundle 1 -> node a295db
no bundle_index, 6 tasks -> ['a295db', 'a295db', 'a295db', 'a295db', 'a295db', 'a295db']
```

（日志里会有几行 `No module named 'acl'`，这是 Ray 探测昇腾环境的输出，可以忽略。）

三个结论：

1. 1 个 8 卡的 bundle，在两台 4 卡机器上**永远分配不出来**。
2. 拆成 2 个 4 卡的 bundle 并使用 `STRICT_SPREAD`，可以成功，而且两个 bundle 分别落在两个节点上。
3. 不指定 `bundle_index` 时，6 个任务**全部落在同一个节点**上。如果这些任务是训练 worker，一半的 worker 就跑到了错误的机器上。

### 4.6 多节点下的“设备编号”问题

Ray 返回的设备编号是**节点本地**的。两台机器各 16 张卡，编号都是 `0..15`：

```
节点 A：0, 1, ..., 15
节点 B：0, 1, ..., 15
拼成一个列表：[0..15, 0..15]   ← 出现重复编号
```

原代码把设备当成一个扁平列表处理，会引发两个问题：

- 校验 `len(set(devices)) != count` 会失败，因为编号有重复。
- 切成 worker 时，“第 17 个 worker 用设备 0”这个信息不够用：没说是**哪个节点**的设备 0。

PR 的做法是引入 `NodeAllocation`，**设备编号和节点绑定在一起**：

```python
@dataclass(frozen=True)
class NodeAllocation:
    """Local device IDs are meaningful only within their Ray bundle."""
    bundle_index: int
    node_id: str
    node_ip: str
    node_name: str
    devices: tuple[str, ...]
```

后续每个 worker 的 placement 都带上 `bundle_index` 和 `node_ip`，启动 actor 时用 `placement_group_bundle_index` 把它钉在对应节点上。

### 4.7 worker 怎么知道自己是谁

每个 worker 启动时，twinkle 通过环境变量告诉它分布式信息（`ray_helper.py` 的 `_create_workers`）：

| 环境变量 | 含义 | 多节点时要注意 |
|---|---|---|
| `WORLD_SIZE` / `RANK` | 总进程数 / 本进程编号 | 按 placement 顺序编号，跨节点连续 |
| `ASCEND_RT_VISIBLE_DEVICES` | 本进程能看到哪几张 NPU | 必须是**本节点**的编号 |
| `MASTER_ADDR` / `MASTER_PORT` | rank 0 的地址，所有进程连它来建立通信组 | 必须是其他节点**能访问到**的 IP |
| `TWINKLE_NODE_IP` | 本 worker 所在节点的 IP | 来自 `placement['node_ip']` |

**MASTER_ADDR 的坑**：单节点时，MASTER_ADDR 写哪个网卡的 IP 都能连上。多节点时必须是跨机可达的 IP。一台服务器常有多块网卡（管理网、业务网、RoCE 网），随便取一个可能连不通。PR 在多节点时改用 `ray.util.get_node_ip_address()`，也就是 Ray 启动时选定的节点 IP；单节点仍用原来的 `find_node_ip()`。同时，探测 master 地址的任务也用 `bundle_index` 钉在第 0 个 bundle 上，保证拿到的是 rank 0 所在节点的 IP。

### 4.8 和 PR #473 的关系

| 本节知识点 | PR 中对应的改动 |
|---|---|
| 一个 bundle 不能跨节点 | `_create_group` 改为 `num_nodes` 个 bundle，多节点用 `STRICT_SPREAD` |
| 设备编号是节点本地的 | 新增 `NodeAllocation`。`_probe_allocation` 在每个 bundle 上各跑一次，分别检查每个节点的设备数和是否重复 |
| 不指定 `bundle_index` 会乱放 | `from_allocation` 生成的每个 placement 带 `bundle_index`。`_create_workers` 和 `get_master_id_port` 都按 `bundle_index` 调度 |
| MASTER_ADDR 必须跨机可达 | 多节点时使用 `ray.util.get_node_ip_address()` |
| 配置入口 | `TrainingArguments` 新增 `num_nodes`，并校验 `num_devices` 能被整除、`ranks == num_nodes * nproc_per_node` |

**第 6、10 步要细看的问题**：

- 单节点路径（`num_nodes=1`、`bundle_index=-1`）是否和原来完全一致？
- 多节点时 `from_allocation` 跳过了 `_publish_addresses()`，`node_ip` 改由 `NodeAllocation` 提供。这两条路径给出的 IP 是否一致？
- `execute == 'peer'` 分支的执行顺序被调整过，需要确认 master 地址仍然取自正确的 placement。

### 4.9 自测问题

1. 一个 bundle 能不能跨两个节点？`STRICT_PACK` 和 `STRICT_SPREAD` 有什么区别？
2. 两台机器各 16 张 NPU，要部署一个 32 卡实例，PG 应该怎么申请？
3. 在多 bundle 的 PG 里启动 actor 时，如果不指定 `placement_group_bundle_index`，会出现什么问题？
4. 为什么多节点时不能用一个扁平的设备编号列表？

<details>
<summary>参考答案</summary>

1. 不能。`STRICT_PACK` 要求所有 bundle 在同一节点，`STRICT_SPREAD` 要求每个 bundle 在不同节点。
2. 申请 2 个 bundle，每个 `{"NPU": 16, ...}`，策略为 `STRICT_SPREAD`。
3. Ray 可能把 actor 放到任意一个 bundle 上（例子里 6 个任务全落在同一个节点）。worker 会跑到错误的节点，看到的设备也不对。
4. 设备编号是节点本地的，两个节点都从 0 开始，编号会重复。只有和节点（bundle）绑定，编号才有意义。

</details>

---

## 第 5 步：NPU grouped matmul

### 5.1 问题：逐个专家算太慢

第 1 步里 HF 的参考实现是一个 Python 循环：

```python
for expert_idx in 被选中的专家:
    current = F.linear(x[该专家的 token], gate_up_proj[expert_idx])
```

256 个专家就要发起几百次小矩阵乘法，每次都有调度开销，设备利用率很低。

**grouped matmul（分组矩阵乘）**：先把 token **按专家排好序**，再用**一次** kernel 完成所有专家的矩阵乘法。

```
排序后的 token：[t0 t1 | (空) | t2 t3 t4]     每个专家的 token 数 counts = [2, 0, 3]
                 专家0    专家1    专家2
一次调用：out = grouped_matmul(x, weight[E, in, out], counts)
等价于：  out[0:2] = x[0:2] @ weight[0]
          out[2:5] = x[2:5] @ weight[2]
```

### 5.2 昇腾 NPU 上的几个算子

twinkle 的 NPU 实现（`kernel/ops/moe/npu.py` 的 `npu_packed_moe_experts_forward`）由四个 `torch_npu` 算子组成：

| 算子 | 作用 |
|---|---|
| `npu_moe_token_permute` | 把 token 按专家排序（第 5.1 节的“排好序”） |
| `npu_grouped_matmul` | 分组矩阵乘，包在 `GmmFunction` 里以支持反向传播 |
| `npu_swiglu` | 融合算子，计算 `silu(gate) * up` |
| `npu_moe_token_unpermute` | 把结果还原成原来的 token 顺序，并乘上路由权重 |

前向流程：

```python
permuted, row_ids_map = npu_moe_token_permute(hidden_states, router_indices)   # 排序
gate_up_weight, down_weight = _get_cached_expert_weights(...)                  # 取权重并转成 GMM 布局
intermediate = GmmFunction.apply(permuted, tokens_per_expert, gate_up_weight)  # [N, 2I]
activated    = npu_swiglu(intermediate, dim=-1)                                # [N, I]
output       = GmmFunction.apply(activated, tokens_per_expert, down_weight)    # [N, H]
next_states  = npu_moe_token_unpermute(output, row_ids_map, probs=routing_weights)
```

twinkle 里有**两条路径**会用到 grouped matmul，它们共用同一个取权重的函数 `_get_cached_expert_weights`：

| 路径 | 文件 | 何时使用 |
|---|---|---|
| 非 EP | `kernel/ops/moe/npu.py` 的 `npu_packed_moe_experts_forward` | 不开 EP 时替换 experts 的 forward |
| EP | `kernel/ops/ep/npu.py` 的 `NpuEpExpertsGmm.forward` | 开 EP 时，在第 3 步讲的 all_to_all 之后计算本地专家 |

### 5.3 权重布局：`[E, out, in]` 与 `[E, in, out]`

第 1 步讲过，HF 存的是 `F.linear` 布局 `[E, out, in]`。而 `npu_grouped_matmul` 计算的是 `x @ weight[e]`，需要 `[E, in, out]` 布局。所以一般要转置。

`_normalize_packed_expert_weights` 负责判断“现在是哪种布局，要不要转置”。**原代码对两个张量分别判断**：

```python
if gate_up_proj.shape[1] == hidden_dim:   gate_up 不转置
elif gate_up_proj.shape[2] == hidden_dim: gate_up 转置
if down_proj.shape[2] == hidden_dim:      down 不转置
elif down_proj.shape[1] == hidden_dim:    down 转置
```

DSV4 的 `gate_up_proj` 是方阵 `[E, H, H]`（因为 2I = H），第 1 维就等于 H，于是被判为“不转置”。但 `down_proj` 不是方阵，判断正确，被转置了。**结果两个张量一个转了、一个没转**，形状都能对上，计算结果却是错的。

**PR 的做法：两个张量一起判断，只能有一种布局**：

```python
linear_layout  = gate_up.shape[2] == H and down.shape[1] == H   # 都是 [E, out, in]
grouped_layout = gate_up.shape[1] == H and down.shape[2] == H   # 都是 [E, in, out]
if linear_layout == grouped_layout:      # 两种都像，或两种都不像
    raise RuntimeError(...)              # 宁可报错，也不猜
if linear_layout: 两个都转置
else:             两个都不转置
```

`down_proj` 的形状是 `[E, H, I]` 或 `[E, I, H]`，因为 H ≠ I，它总能区分出布局。

### 5.4 DSV4 的门控函数和普通 SwiGLU 不一样

`npu_swiglu` 算的是标准的 `silu(gate) * up`。但第 1 步看过，DSV4 的 `_apply_gate` 多了截断：

```python
gate = gate.clamp(max=self.limit)
up   = up.clamp(min=-self.limit, max=self.limit)
return self.act_fn(gate) * up
```

如果直接用 `npu_swiglu`，数值较大时结果就不对了。

HF 会给很多 MoE 类注入一个默认的 `_default_apply_gate`，它和 `npu_swiglu` 等价。所以正确的规则是：**有自定义 `_apply_gate` 就用它，只有默认实现时才用融合算子**。

EP 路径（`ep/npu.py`）在 main 上已经这样做了。PR 把同样的判断补到了非 EP 路径（`moe/npu.py`）：

```python
apply_gate = getattr(self, '_apply_gate', None)
if apply_gate is not None and getattr(apply_gate, '__name__', '') != '_default_apply_gate':
    activated = apply_gate(intermediate)
else:
    activated = torch_npu.npu_swiglu(intermediate, dim=-1)
```

### 5.5 权重缓存与多租户 LoRA 的冲突

转置和 dtype 转换都有开销。`_get_cached_expert_weights` 在**不需要梯度**时会缓存转好的权重，用张量的版本号 `_version` 判断是否失效：

```python
if not requires_grad and hasattr(self, '_npu_expert_cache'):
    cached_dtype, cached_gv, cached_dv, cached = self._npu_expert_cache
    if cached_dtype == target_dtype and cached_gv == self.gate_up_proj._version and ...:
        return cached          # 直接复用
```

`_version` 是 PyTorch 给每个张量维护的计数器，**原地修改**（`copy_`、`add_` 等）一次就加 1。所以对普通参数来说，“版本号没变”就等于“内容没变”。

**但 parametrize 打破了这个前提**。第 2 步讲过，挂上 LoRA 后，`self.gate_up_proj` 每次访问都是**新算出来的张量** `W + ΔW`。新张量的版本号总是从 0 开始。于是：

1. 租户 A 评估（`no_grad`，`requires_grad=False`），缓存了 A 的 `W + ΔW_A`，版本号记为 0。
2. 切到租户 B 评估，`self.gate_up_proj` 是 `W + ΔW_B`，版本号也是 0。
3. 缓存判断“版本号一致”，**返回了租户 A 的权重**。

PR 的修复是：模块被 parametrize 时不使用缓存。

```python
if torch.nn.utils.parametrize.is_parametrized(self):
    return _normalize_packed_expert_weights(self, target_dtype, hidden_dim)
```

训练时 LoRA 需要梯度，`requires_grad=True`，本来就不走缓存。所以这个 bug 主要出现在**评估、推理等 `no_grad` 场景**。

### 5.6 小例子（可直接运行，纯 CPU）

```python
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils import parametrize
torch.manual_seed(0)
E, H, I = 3, 8, 4

# 1) grouped matmul 的参考实现
def grouped_mm_ref(x, counts, w_ein):            # x [N, in], w [E, in, out]
    outs, s = [], 0
    for e, c in enumerate(counts.tolist()):
        outs.append(x[s:s+c] @ w_ein[e]); s += c
    return torch.cat(outs)
counts = torch.tensor([2, 0, 3])
x = torch.randn(5, H)
gate_up = torch.randn(E, 2*I, H)                 # HF 布局 [E, out, in]，这里是方阵
y = grouped_mm_ref(x, counts, gate_up.transpose(1, 2))
ref = torch.cat([x[0:2] @ gate_up[0].T, x[2:5] @ gate_up[2].T])
print(torch.allclose(y, ref))                    # True

# 2) 布局判断：旧规则 vs 新规则
def old_rule(gu, dn, h):
    return ("keep" if gu.shape[1] == h else "transpose",
            "keep" if dn.shape[2] == h else "transpose")
def new_rule(gu, dn, h):
    linear = gu.shape[2] == h and dn.shape[1] == h
    grouped = gu.shape[1] == h and dn.shape[2] == h
    if linear == grouped: return "error"
    return ("transpose", "transpose") if linear else ("keep", "keep")
down = torch.randn(E, H, I)
print(old_rule(gate_up, down, H), new_rule(gate_up, down, H))
# ('keep', 'transpose') ('transpose', 'transpose')   旧规则漏转了 gate_up

# 3) DSV4 门控 ≠ 普通 SwiGLU
h = torch.randn(4, 2*I) * 5
g, u = h.chunk(2, dim=-1)
print(torch.allclose(F.silu(g) * u, F.silu(g.clamp(max=1.0)) * u.clamp(-1.0, 1.0)))   # False

# 4) parametrize 让版本号失效
class Ex(nn.Module):
    def __init__(self): super().__init__(); self.w = nn.Parameter(torch.zeros(2, 2))
class Add(nn.Module):
    def __init__(self, v): super().__init__(); self.v = v
    def forward(self, w): return w + self.v
m = Ex()
with torch.no_grad():
    parametrize.register_parametrization(m, "w", Add(1.0)); a = m.w      # 租户 A
    parametrize.remove_parametrizations(m, "w", leave_parametrized=False)
    parametrize.register_parametrization(m, "w", Add(2.0)); b = m.w      # 租户 B
print(a[0, 0].item(), b[0, 0].item(), a._version == b._version)          # 1.0 2.0 True
```

我在本地跑过，输出与注释一致：

```
grouped == per-expert linear: True
HF layout   old: ('keep', 'transpose')  new: ('transpose', 'transpose')
GMM layout  old: ('keep', 'keep')       new: ('keep', 'keep')
plain swiglu == dsv4 gate: False
tenant A w[0,0]= 1.0 tenant B w[0,0]= 2.0 versions equal: True
```

第 2 行说明旧规则在 HF 布局下只转了 `down_proj`、漏转了 `gate_up_proj`。最后一行说明两个租户的权重内容不同，版本号却相同，靠版本号做缓存会出错。

### 5.7 和 PR #473 的关系

本节内容就是 PR 中 `kernel/ops/moe/npu.py` 的全部改动（第 7 步会对照 diff 再过一遍）：

| 本节知识点 | PR 中对应的改动 |
|---|---|
| 方阵导致布局判断错误 | `_normalize_packed_expert_weights` 改为两个张量联合判断，有歧义时报错。EP 和非 EP 两条路径都会受益 |
| DSV4 有自定义门控 | `npu_packed_moe_experts_forward` 遇到自定义 `_apply_gate` 时使用它，与 EP 路径的规则保持一致 |
| 版本号缓存被 parametrize 骗过 | `_get_cached_expert_weights` 在模块被 parametrize 时跳过缓存 |

**第 10 步要看的问题**：

- 新的布局判断在什么情况下会因为“两种布局都匹配”而报错？（第 7 步给出结论：只要 I > 0 就不会出现）
- `is_parametrized(self)` 检查的是整个模块。只给其中一个参数挂 LoRA 时，另一个参数也不再走缓存，这样是否可以接受？

### 5.8 自测问题

1. grouped matmul 相比逐个专家计算，好处是什么？它需要哪些输入？
2. 为什么旧代码在 DSV4 上会“一个转置、一个不转置”？新代码靠什么区分布局？
3. 什么情况下可以用 `npu_swiglu` 代替 `_apply_gate`？
4. 为什么基于 `_version` 的缓存，在多租户 LoRA 下会返回其他租户的权重？训练时为什么不会触发这个问题？

<details>
<summary>参考答案</summary>

1. 一次 kernel 算完所有专家，减少调度开销。输入是按专家排好序的 token、每个专家的 token 数，以及 `[E, in, out]` 布局的权重。
2. `gate_up_proj` 是方阵，第 1 维恰好等于 H，被误判为已是 GMM 布局；`down_proj` 不是方阵，判断正确。新代码要求两个张量同时满足同一种布局，靠非方阵的 `down_proj` 区分。
3. 只有模块没有 `_apply_gate`，或者只有 HF 默认的 `_default_apply_gate`，并且激活函数是 SiLU 时。
4. parametrize 每次访问都返回新张量，版本号都是 0，缓存无法区分不同租户。训练时 LoRA 参数需要梯度，`requires_grad=True`，本来就不走缓存。

</details>

---

## 第 6 步：跨节点资源分配（代码讲解）

> 对照的是 PR 最新 head `52a57e08`。第 6 步涉及的文件在 `97d167ba` 之后只有 `model/pool/router.py` 新增了 `target_parameters` 校验（属于第 8 步），其余没有变化。

### 6.1 整体链路

一个训练实例从配置到 worker 启动，经过下面这条链。PR 在每一环都加了“节点”这个维度：

```
YAML (num_nodes / nproc_per_node / device_group.ranks)
  │  config/training.py        校验 + 算出 num_devices
  ▼
RayInstanceDriver.allocate     model/pool/driver.py
  │  DevicePool.allocate       resources/allocation.py   建 PG（num_nodes 个 bundle），每个 bundle 跑一次 probe
  ▼
InstanceRecord.nodes           state/training_records.py  把 NodeAllocation 持久化
  │  controller.py             白名单加 'nodes'
  ▼
RayInstanceDriver.deploy → ModelManagement.__init__ → initialize_training_runtime
  │  ResourceManager.from_allocation(nodes=...)           infra/_ray/resource_manager.py  生成带 bundle_index 的 placement
  ▼
RayHelper._create_workers      infra/_ray/ray_helper.py   按 bundle_index 放 actor，MASTER_ADDR 取 bundle 0 的节点 IP
```

### 6.2 配置入口：`config/training.py`

新增字段 `num_nodes: int = 1`（`gt=0, strict=True`），两处校验：

```python
# TrainingModeConfig._validate_resources
if self.num_devices % self.num_nodes:
    raise ValueError('num_devices must be divisible by num_nodes')

# TrainingModelConfig（把 YAML 的 args 转成内部 config）
num_devices = args.device_group.get('ranks', args.num_nodes * args.nproc_per_node)
if args.num_nodes > 1 and num_devices != args.num_nodes * args.nproc_per_node:
    raise ValueError('device_group.ranks must equal num_nodes * nproc_per_node for multi-node training')
```

- 单节点：没写 `ranks` 时 `num_devices = 1 * nproc_per_node`，和原来一样；写了 `ranks` 也不做额外检查（原来允许 `ranks < nproc_per_node`，现在仍允许）。
- 多节点：要求每个节点用满 `nproc_per_node` 张卡，不支持“2 台机器各用 12 张”以外的不均匀分配。

同文件还加了 `fsdp_config`、`memory_efficient_init`、`target_parameters` 三个字段及其 backend 校验，属于第 8 步内容。

注意 `num_nodes` **没有**加 backend 限制，`megatron` 和 `mock` 也能配多节点（见 6.8 第 3 条）。

### 6.3 申请资源：`resources/allocation.py`

**`_create_group`**：

```python
candidates = [node for node in ray.nodes() if node.get('Alive') and node['Resources'].get(resource, 0) >= count]
if not candidates and num_nodes == 1:
    raise CapacityUnavailableError('No single-node allocation available ...')   # 单节点报错文案不变
if len(candidates) < num_nodes:
    raise CapacityUnavailableError(f'Need {num_nodes} Ray nodes with {count} {resource} each, found ...')
...
return placement_group(
    [bundle.copy() for _ in range(num_nodes)],
    strategy='STRICT_SPREAD' if num_nodes > 1 else 'STRICT_PACK',
    bundle_label_selector=[node_selector] * num_nodes if node_selector else None)
```

- `count` 在 `allocate` 里已经改成 `num_devices // num_nodes`，所以这里的 `count` 是**每个节点**的卡数。
- `candidates` 看的是节点**总资源**（`Resources`），不是空闲资源。这是原有行为：快速排除“根本不可能”的情况，真正能不能分到由 `pg.ready()` 超时决定。
- `bundle_label_selector` 必须和 bundle 数一一对应，所以乘以 `num_nodes`。

**`allocate` 里的 probe**：

```python
for index in range(num_nodes):
    strategy = PlacementGroupSchedulingStrategy(placement_group=pg, placement_group_bundle_index=index)
    probes.append(probe.options(**options, scheduling_strategy=strategy).remote(resource, device_type, index, count))
nodes = await asyncio.wait_for(asyncio.gather(*probes), self.shutdown_timeout)
```

- 每个 bundle 跑一次 `_probe_allocation`，每个 probe 申请 `{NPU: count}`，正好占满该 bundle，Ray 会给它设置本节点的 `ASCEND_RT_VISIBLE_DEVICES`，从而拿到真实设备编号。
- probe 返回 `NodeAllocation(bundle_index, node_id, node_ip, node_name, devices)`，其中 `node_ip = ray.util.get_node_ip_address()`。
- 之后逐节点检查：节点 id 两两不同、每个节点设备数等于 `count` 且不重复。原来的“全局去重”换成了“节点内去重”，解决了 4.6 讲的编号重复问题。
- CPU 资源时 `devices = range(count)`，每个节点都是 `0..count-1`，节点内不重复即可。

**返回值的两种形态**：

| | `node_id` / `node_name` | `devices` | `nodes` |
|---|---|---|---|
| 单节点 | 有值 | 本节点设备 | `()` |
| 多节点 | `None` | 按 bundle 顺序拼接（会有重复编号） | `NodeAllocation` 元组 |

单节点刻意保持旧形态（`nodes=()`），下游所有 `if nodes` / `if not allocation_nodes` 分支都靠它走回旧路径。

### 6.4 持久化与传递：`training_records.py`、`controller.py`、`driver.py`

- `InstanceRecord` 新增 `nodes: tuple[NodeAllocation, ...] = ()`。pydantic 能直接处理 dataclass：`model_dump()` 转成 dict，`model_validate()` 再转回 `NodeAllocation`，所以 memory / Redis 两种持久化都能来回。
- `controller.py` 的允许字段白名单加上 `'nodes'`，否则 `allocate` 返回的 `nodes` 会被当成未知字段拒绝。
- `driver.py`：
  - `allocate` 把 `num_nodes` 传给 `DevicePool`，返回值带上 `nodes`。
  - `deploy` 时 `nproc_per_node = num_devices // num_nodes`（以前是 `num_devices`），`num_nodes` 从 kwargs 里排除，不传给模型构造函数。
  - `allocation_nodes=instance.nodes` 传给 `build_model_app`。

### 6.5 生成 placement：`ResourceManager.from_allocation`

这是 C/S 路径专用的构造方式：资源已经由 `DevicePool` 申请好，这里只负责把设备切成 worker。

```python
for node in nodes or (None, ):                       # 单节点：循环一次，node=None
    local_devices = list(node.devices) if node else devices
    if len(local_devices) % width:                   # 按节点检查能否被 gpus_per_worker 整除
        raise ValueError(...)
    for index in range(0, len(local_devices), width):
        placement = {'placement_group': pg, 'ray_address': ray_address}
        if not is_cpu:
            placement['gpu_rank'] = local_devices[index:index + width]
        if node:
            placement.update(bundle_index=node.bundle_index, node_ip=node.node_ip)
        placements.append(placement)
group.ranks = list(range(len(placements)))
...
if not nodes:
    manager._publish_addresses()                     # 单节点：沿用旧逻辑补 node_ip
```

要点：

- **一个 worker 不会跨节点**：按节点切分 `gpus_per_worker`，节点内不能整除就报错。
- **rank 顺序 = bundle 顺序 × 节点内设备顺序**。rank 0..15 在 bundle 0，16..31 在 bundle 1。
- **`node_ip` 两种来源**：多节点用 probe 时的 `ray.util.get_node_ip_address()`，单节点用 `_publish_addresses()` 里查 `ray.nodes()` 的 `NodeManagerAddress`。两者都是 Ray 为该节点选定的地址，正常情况下相同。
- CPU 分支和原来等价：原来 CPU 每个设备一个 placement，现在 `width=1` 后效果一样。
- 开头的 `[...flatten...] != devices` 校验确保 `devices` 和 `nodes` 是同一次分配的结果。

### 6.6 启动 worker：`ray_helper.py`

**`get_master_id_port`**：

```python
def get_master_id_port(placement_group, bundle_index=-1):
    @ray.remote
    def get_node_address():
        return (ray.util.get_node_ip_address() if bundle_index >= 0 else find_node_ip()), find_free_port()
    strategy = PlacementGroupSchedulingStrategy(placement_group=pg, placement_group_bundle_index=bundle_index)
```

- 探测任务被钉在 master placement 所在的 bundle 上，拿到的就是 rank 0 节点的 IP 和空闲端口。
- IP 选择规则：有 `bundle_index`（多节点 C/S）就用 Ray 的节点 IP，否则沿用 `find_node_ip()`（按网卡名猜）。

**`_create_workers` 中 `execute` 分支的重排**：

```python
# 旧
if execute == 'peer':
    placements = placements[peer_slice]
    ip, port = get_master_id_port(placements[0]['placement_group'])
    ip, port = add_or_get_config(...)
else:
    if execute == 'first': placements = placements[:1]
    ip, port = get_master_id_port(placements[0]['placement_group'])

# 新
if execute == 'peer':   placements = placements[peer_slice]
elif execute == 'first': placements = placements[:1]
master = placements[0]
ip, port = get_master_id_port(master['placement_group'], master.get('bundle_index', -1))
if execute == 'peer':   ip, port = add_or_get_config(...)
```

逐分支对比，三种 `execute`（`peer` / `first` / `all`）选出的 master 都还是“切片后的第 0 个 placement”，`peer` 仍然用 `add_or_get_config` 共享地址。只是消除了重复代码，再把 `bundle_index` 传进去，**行为等价**。

**actor 调度**：每个 worker 用 `placement_group_bundle_index=placement.get('bundle_index', -1)` 调度。单节点没有 `bundle_index`，-1 即“任意 bundle”，和原来一样；多节点时每个 worker 被钉到自己设备所在的节点。

### 6.7 其他小改动

- `model/app.py`：多节点时 `gpu_devices=()`，`compute_node=allocation_node` 为 `None`。这两个值只用于 task queue 的 telemetry span 属性（`twinkle.compute_node` / `twinkle.compute_gpus`），多节点下这两个属性不再上报，不影响功能。
- `model/runtime.py`：`initialize_training_runtime` 多一个 `nodes` 参数，透传给 `from_allocation`。
- `init_twinkle_runtime` 里的 `ResourceManager(nproc_per_node, ...)` 只在 `RayHelper.resource_manager is None` 时创建。C/S 路径已经用 `from_allocation` 设置好了，所以 `nproc_per_node` 在这里基本不起作用，传 `num_devices // num_nodes` 只是为了语义正确。
- 测试：3 个单测只是给 mock 的 `get_master_id_port` 加了 `bundle_index` 参数。`fragmentation_probe.py`（集成测试）新增 `check_multinode`：用 `ray.cluster_utils.Cluster` 起 2 个各 2 张逻辑 GPU 的节点，验证 rank 顺序、rank 0/1 与 2/3 分在两个节点、`(node, device)` 不重复、所有 worker 的 `MASTER_ADDR` 都是 rank 0 节点的 IP。
- `test_training_config.py` 新增 cookbook YAML 的解析测试，断言 `num_nodes=2`、`num_devices=32`。

### 6.8 审查发现（留给第 10 步汇总）

1. **MASTER_ADDR 的选择规则依赖一个无关字段**。`get_master_id_port` 用“有没有 `bundle_index`”决定用 Ray IP 还是 `find_node_ip()`。但 master placement 本身已经带 `node_ip`（单节点来自 `_publish_addresses`，多节点来自 probe），完全可以直接用 `master['node_ip']`，探测任务只负责找端口。这样单/多节点、C/S 与非 C/S 用同一条规则，也顺带修掉单节点多网卡时 `find_node_ip()` 可能选错网卡的问题。可作为建议提出，不阻塞。
2. **`node_ip` 两种来源**：`ray.util.get_node_ip_address()` 与 `ray.nodes()` 的 `NodeManagerAddress`。正常一致，但同一概念在两个地方用两种 API 取，容易以后分叉。可建议多节点也走 `_publish_addresses` 的同一函数，或让 `_allocation_address` 复用。
3. **`num_nodes` 没有限制 backend**。`validate_backend` 对 `fsdp_config` 等都加了 `transformers` 限制，但 `num_nodes > 1` 对 megatron 是否可用没有验证。`driver.deploy` 里 megatron LoRA 会把 Serve replica 钉到 `instance.node_id` 所在节点以便发布本地 checkpoint 快照；多节点时 `node_id=None`，这段直接被跳过，checkpoint 发布可能跨节点读不到文件。建议要么在 `validate_backend` 里拒绝 `megatron + num_nodes > 1`，要么说明并验证。
4. **`state` 层引用 `twinkle.infra._ray.resource_manager.NodeAllocation`**：服务端持久化模型依赖 infra 的私有模块（`_ray`）。已有先例（`allocation.py` 引用 `_gpu_placement_group_cpus`），但持久化 schema 绑定私有路径，以后 infra 重构会影响已存储的记录。轻微，可提。
5. **单节点回归**：逐项核对过，`num_nodes=1` 时 PG 形态、报错文案、`DeviceAllocation` 字段、`from_allocation` 输出、`_publish_addresses`、master 探测（`find_node_ip`）、actor 调度（`bundle_index=-1`）都和原来一致。唯一变化是 `get_master_id_port` 改用 `scheduling_strategy=PlacementGroupSchedulingStrategy(...)` 传 PG，而不是 `.options(placement_group=...)`，两者等价。
6. **测试覆盖**：多节点只有集成测试（需要 Ray，不在 PR 级 CPU 测试里），`from_allocation(nodes=...)`、`TrainingModelConfig` 的多节点校验、`DevicePool._create_group` 的报错分支都没有单测。可以建议补几个不起 Ray 的小单测（`from_allocation` 可 mock `ray.get_runtime_context`）。

### 6.9 自测问题

1. 多节点时 `DeviceAllocation.devices` 里会有重复编号，为什么不会出错？
2. rank 和节点是怎么对应的？rank 17 在哪个节点、用哪张卡？（2 节点 × 16 卡，`gpus_per_worker=1`）
3. `execute` 分支重排后，`peer` 模式下 master 地址取自哪个 placement？和原来一样吗？
4. 单节点路径靠什么条件保证完全走旧逻辑？

<details>
<summary>参考答案</summary>

1. 多节点时下游不再按扁平的 `devices` 切分，而是用 `nodes` 里每个节点自己的设备列表；`devices` 只用来校验和 `nodes` 拼起来一致。
2. rank 按 bundle 顺序编号：0..15 在 bundle 0，16..31 在 bundle 1。rank 17 在 bundle 1 所在节点，用该节点 `devices[1]`（本节点编号，通常是 1）。
3. 取自 `peer` 切片后的第 0 个 placement，并通过 `add_or_get_config` 让同一个 key 的调用者共享，和原来一致。
4. `num_nodes=1` 时 `DevicePool` 返回 `nodes=()`，`from_allocation` 走 `node=None` 分支、调用 `_publish_addresses()`，placement 不带 `bundle_index`，后续都取默认值 -1。

</details>

---

## 第 7 步：NPU MoE 计算（代码讲解）

> 文件：`src/twinkle/kernel/ops/moe/npu.py`，+28 / -12。原理见第 5 步，这里只对照 diff 看实现和边界。

### 7.1 这个文件在哪条路径上被调用

| 路径 | 入口 | 用到本文件的函数 |
|---|---|---|
| 非 EP | `kernel/ops/moe/__init__.py` 注册的 `moe_experts` 的 npu 实现，`kernelize` 时替换 experts 的 `forward` | `npu_packed_moe_experts_forward` → `_get_cached_expert_weights` → `_normalize_packed_expert_weights` |
| EP | `kernel/ops/ep/npu.py` 的 grouped-matmul 路径 | 直接调用 `_get_cached_expert_weights`，门控规则在该文件内自己实现 |

所以 `_normalize_packed_expert_weights` 和 `_get_cached_expert_weights` 的修改两条路径都受益，`_apply_gate` 的修改只影响非 EP 路径（EP 路径本来就是这个规则）。

### 7.2 布局判断：`_normalize_packed_expert_weights`

```python
if gate_up_proj.ndim != 3 or down_proj.ndim != 3:
    raise RuntimeError(...)
linear_layout     = gate_up_proj.shape[2] == hidden_dim and down_proj.shape[1] == hidden_dim   # [E, out, in]
grouped_mm_layout = gate_up_proj.shape[1] == hidden_dim and down_proj.shape[2] == hidden_dim   # [E, in, out]
if linear_layout == grouped_mm_layout:
    raise RuntimeError('Unable to determine packed expert weight layout ...')
if linear_layout:
    gate_up_weight, down_weight = gate_up_proj.transpose(1, 2), down_proj.transpose(1, 2)
else:
    gate_up_weight, down_weight = gate_up_proj, down_proj
```

改动点：

- 旧代码两个张量**各自**判断，DSV4 的方阵 `gate_up_proj` 被误判成 GMM 布局。新代码要求两个张量**同时**满足同一种布局。
- 新增 `ndim` 检查：如果传进来的是 2D（比如被错误展平的权重），会给出明确报错，而不是在后面的 `shape[2]` 处报 IndexError。
- 两种布局都不匹配时报错，信息里带了两个张量的形状和 `hidden_dim`。

**“两种布局都匹配”会不会出现？** 记 H = hidden，I = intermediate。HF 布局下 `gate_up = [E, 2I, H]`，`down = [E, H, I]`：

- `grouped_mm_layout` 要求 `gate_up.shape[1] == H`（即 2I = H）且 `down.shape[2] == H`（即 I = H）。
- 两个条件同时成立需要 2I = I，也就是 I = 0。

所以只要 I > 0，两个布局不可能同时成立，`linear_layout == grouped_mm_layout` 只会在“两个都不匹配”时为真。第 5 步 5.7 里“H = I 时会报错”的担心不成立（H = I 时 `gate_up` 是 `[E, 2H, H]`，不是方阵，判断唯一），已在 5.7 中修正。

### 7.3 缓存：`_get_cached_expert_weights`

```python
if torch.nn.utils.parametrize.is_parametrized(self):
    return _normalize_packed_expert_weights(self, target_dtype, hidden_dim)
```

- 原缓存条件：权重 `requires_grad=False`，并且 `_version` 没变。
- 被 parametrize 时，每次访问 `self.gate_up_proj` 都会重新计算一个新张量，`_version` 都是 0，缓存会把租户 A 的合并权重返回给租户 B（5.6 的例子演示过）。
- 训练时 LoRA 参数 `requires_grad=True`，本来就不走缓存。真正会出错的是**无梯度的评估/推理**（`forward_only`），这时 base 权重不需要梯度，旧逻辑会命中缓存。
- 代价：只要模块上挂了任何 parametrization，两个张量都不再缓存，每次 forward 都要重做 `.to(dtype)` 和转置。只影响带专家 LoRA 的评估路径，属于正确性优先，可以接受。

### 7.4 门控：`npu_packed_moe_experts_forward`

```python
apply_gate = getattr(self, '_apply_gate', None)
if apply_gate is not None and getattr(apply_gate, '__name__', '') != '_default_apply_gate':
    activated = apply_gate(intermediate)                    # DSV4：带 clamp 的自定义门控
else:
    activated = torch_npu.npu_swiglu(intermediate, dim=-1)  # silu(gate) * up
```

和 `kernel/ops/ep/npu.py` 中 EP 路径的写法逐字一致。

### 7.5 审查发现

1. **布局判断的修复是对的**，并且对 EP / 非 EP 两条路径都生效。上面已经证明不会出现“两种布局都匹配”的误报。
2. **非 EP 路径缺少 `act_fn` 检查（原有问题，不是本 PR 引入的）**。EP 路径的 `ineligible_reason` 在“没有自定义门控”时还会检查 `act_fn` 是否为 SiLU，不是就退回逐专家循环。非 EP 路径没有这个检查：默认门控 + 非 SiLU 激活的模型会被 `npu_swiglu` 静默算错。本 PR 只处理了“自定义门控”这一半，可以顺带提一下，也可以另开 issue。
3. **用 `__name__ == '_default_apply_gate'` 识别默认门控**比较脆弱（依赖 transformers 内部函数名），但和 EP 路径保持一致，可接受。两处相同的判断可以抽成一个小函数，避免以后只改一处。
4. **测试**：没有新增针对 `npu.py` 的单测。布局判断和门控选择都可以在 CPU 上用假的 grouped-matmul 测（不需要 `torch_npu`），例如对 `_normalize_packed_expert_weights` 用 DSV4 形状 `[E, H, H]` + `[E, H, H/2]` 断言两个张量都被转置。

### 7.6 自测问题

1. `linear_layout` 和 `grouped_mm_layout` 什么时候会同时为 True？
2. 为什么训练时旧缓存不会出错，而评估时会？
3. 本 PR 修改 `_apply_gate` 判断后，EP 和非 EP 路径还有什么行为差别？

<details>
<summary>参考答案</summary>

1. 需要 2I = H 且 I = H，只有 I = 0 才成立，实际不会发生。
2. 训练时专家权重或 LoRA 参数需要梯度，`requires_grad=True`，不走缓存；评估时都不需要梯度，旧逻辑会按 `_version` 命中缓存，而 parametrize 生成的张量 `_version` 总是 0。
3. EP 路径在默认门控时还会检查 `act_fn` 是否为 SiLU，不满足就退回循环实现；非 EP 路径没有这个检查。

</details>

---

## 第 8 步：专家 LoRA 在 EP + FSDP 下的生命周期（代码讲解）

> 对照 PR 最新 head `52a57e08`。注意：学习计划里写的“`parametrize_slot` 使用 `unsafe=True`，并且要等 FSDP 把参数拼完整之后才执行”是 `97d167ba` 时的实现。之后的提交 `8c67d618`（restore eager expert LoRA activation）把它改回了**进入租户上下文时立即挂 parametrization**，`expert_parallel.py` 里的 `forward_with_lora` 也删掉了。下面按最新代码讲。

### 8.1 一个专家 LoRA 槽位的时间线

```
MultiLoraTransformersModel.__init__
  ├─ 加载模型：memory_efficient_init 时非源 rank 在 meta 上建空模型
  ├─ MultiLora(defer_initial_weights=memory_efficient_init)
  ├─ patch(target_modules)                       普通 LoRA 槽位
  ├─ patch_target_parameters(target_parameters)  ① 构造时就建好所有专家 LoRA 槽位
  └─ memory_efficient_init 时跳过 save_initial_weights
第一次进入租户上下文 / get_state_dict / remove_adapter
  └─ _lazy_wrap_model
       ├─ capture_pre_ep_state_if_needed          ② 源 rank 抓一份 EP 前的完整 state_dict
       ├─ apply_expert_parallel(clone=False)      ③ 按专家切分，复用原存储
       ├─ strategy.wrap_model                     ④ FSDP 包装 + 从源 rank 广播/scatter 权重
       └─ save_initial_weights（普通 + 专家）     ⑤ 记录“包装后本 rank 的本地分片”作为重置基准
训练：adapter(tenant)
  └─ wrapper.activate(slot)                       ⑥ 挂 parametrization：W' = W + B·A·scaling
clip_grad_and_step                                ⑦ 只处理本租户的参数，专家梯度额外除以 world_size
save / load                                       ⑧ 权重和 optimizer state 跨 EP gather / slice
remove_adapter → release_lora                     ⑨ 重置为初始权重并清梯度，最后才把槽位标记为空闲
```

下面按编号讲。

### 8.2 ① 构造时预分配槽位

**原来**：租户 `add_adapter_to_model` 时才调用 `_ensure_target_parameter_lora_installed`，要求“必须在 FSDP 包装前”，而且 `memory_efficient_init` + EP 直接 `NotImplementedError`。

**现在**：`MultiLoraTransformersModel(target_parameters=[...])` 在构造时就调用 `patch_target_parameters`，给每个匹配到的 3D 专家参数挂一个 `TargetParameterLoraWrapper`，里面有 `max_loras` 个槽位，每个都按 `max_r` 分配。服务端从配置 `LoraArguments.target_parameters` 传进来（`app.py` 把它加入 `_LORA_ONLY_CTOR_KWARGS`）。

`TargetParameterLoraManager.patch` 的变化：

- 原来只要匹配到**任意**一个参数就算成功；现在逐项检查，有任何一个 `target_parameters` 条目没匹配到就报错（防止拼写错误被静默忽略）。
- `_assign_peft_key_prefixes(model)`：模型已经是 `PeftModel` 时，`module_name` 本身就带 `base_model.model.` 前缀，不再重复拼接。这就是 PR 描述里“checkpoint 参数名重复拼接 PEFT 前缀”的修复。
- 租户注册时 `acquire` 调用 `_validate_targets`：租户的 `target_parameters` 必须和构造时**集合相等**，或者不传。`router.py` 在服务端入口也做了同样的检查，提前拒绝请求。

`TargetParameterLoraWrapper._init_slots` 的变化：

```python
device = parameter.device                      # 原来 meta 会改成 'cpu'，现在保留 meta
...
if not parameter.is_meta:
    nn.init.kaiming_uniform_(self.lora_A[slot_name], a=math.sqrt(5))
    nn.init.zeros_(self.lora_B[slot_name])
    if not defer_initial_weights:
        self._initial_lora_A[slot_name] = self.lora_A[slot_name].detach().to('cpu', copy=True)
```

- meta 上的模型（非源 rank）不再在 CPU 上分配一份完整的专家 LoRA，等第 ④ 步从源 rank 拿。DSV4 有 256 个专家 × 多层，原来每个 rank 都要在 CPU 上分配全量槽位。
- `defer_initial_weights=True` 时不在这里记录初始值，留到 ⑤。

### 8.3 ②③ 抓快照与 EP 切分

`capture_pre_ep_state_if_needed`：

```python
snapshot = {name: value.detach().cpu() ...}    # 原来是 clone_state_dict_to_cpu（深拷贝）
```

模型本来就在 CPU 上，`detach().cpu()` 不复制，只是**持有引用**。后面 EP 切分和 `model.to('meta')` 会把模型里的参数换掉，但快照里的引用让这块 CPU 存储继续活着，直到 ④ 广播完。省掉了一份完整模型大小的 CPU 内存。

`_shard_tensor_experts(..., clone=False)`：

```python
def local_shard(parameter):
    shard = parameter.detach()[start:end]
    return nn.Parameter(shard.clone() if clone else shard, requires_grad=parameter.requires_grad)
```

- 只有 `NativeFSDPStrategy.can_reuse_pre_ep_tensor_storage()` 为真（有快照、走源 rank 广播）时才 `clone=False`。此时切出来的是快照存储上的**视图**，不再复制本 rank 的专家。
- 安全性：源 rank 在 ④ 里马上把模型搬到 meta，视图被丢弃；非源 rank 本来就在 meta 上，视图不占内存。中间没有对这些视图做原地写。
- 同时修了一个小问题：原来 `nn.Parameter(x)` 默认 `requires_grad=True`，冻结的 base 专家权重切分后会变成可训练。现在保留原来的 `requires_grad`。
- 专家 LoRA 槽位（`lora_A` / `lora_B`）也走同一个 `local_shard`。

### 8.4 ④ FSDP 包装时的权重分发（`native_fsdp.py` `wrap_model`）

```python
if is_source_rank:
    adapter_source_sd = _collect_adapter_source_state(model.state_dict())   # EP 切分后的本地 LoRA
    adapter_full_sd = _collect_adapter_source_state(original_sd)            # EP 切分前的完整 LoRA
    adapter_full_sd.update(self._adapter_full_state_dict or {})
```

- 专家 LoRA 槽位在 EP 之前就存在，所以 EP 前快照里有它们的**完整专家维度**。源 rank 从这里按 EP rank 把对应的专家段 scatter 出去，各 rank 拿到的初始 A 一致（来自同一个源）。
- 非源 rank 对 EP adapter 参数不再分配 `full_tensor`（`full_tensor = None if is_ep_adapter_param`），只收自己那段。
- `try/finally` 里清掉快照、`original_sd`、两份 adapter dict，确保广播一结束就释放 CPU 内存，异常路径也不泄漏。
- `_collect_adapter_source_state` 去掉了 `.clone()`，同样是省内存。

**多节点的关键修复**：

```python
local_group = dist.new_group(ranks=local_ranks, use_local_synchronization=True)
```

`local_ranks` 是本节点的 rank。默认的 `new_group` 要求**所有 rank** 用相同的 `ranks` 参数调用；两台机器各自用自己的 `[0..15]` / `[16..31]` 调用，参数不一致，会卡住或建错组。`use_local_synchronization=True` 只要求组内成员调用，多节点下才能正确建出“每节点一个组”。单节点时只有一个组，行为不变。

`_ep_expert_state_dict_gather_dim(name, shape)`：

```python
if (shape is not None and len(shape) == 3) or '_twinkle_lora_' in name:
    return 0
if 'lora_B' in name:
    return 1
return 0
```

- 3D 张量的专家维一定在第 0 维（base 专家权重、`_twinkle_lora_` 槽位、它们的 optimizer state 都是），按形状判断比按名字更稳。
- 调用方传进来的名字都已经先被判定为“EP 专家参数”（来自 `_detect_ep_expert_names` 或 `expert_shard_specs`），所以不会误伤普通 3D 参数。2D 的 PEFT `ParamWrapper` LoRA 仍按名字：`lora_B` 在第 1 维。

### 8.5 ⑤ 包装后记录重置基准

```python
# MultiLoraTransformersModel._lazy_wrap_model
super()._lazy_wrap_model()
self.multi_adapter.save_initial_weights()
for wrapper in self.multi_adapter.target_parameter_manager.wrappers:
    wrapper.save_initial_weights()          # 新增
```

`TargetParameterLoraWrapper.save_initial_weights` 保存的是 `param.to_local()` 的 CPU 副本，并设置 `_initial_weights_are_local = True`。之后 `reset_slot` 直接把这份**本地分片**写回本地分片，不用再关心 EP 范围和 FSDP 切分。

普通 LoRA 一侧对称：`MultiLora._reset_parameter` 在 `defer_initial_weights` 时也读写 `to_local()`，保存和恢复用的是同一个物理分片。

`reset_slot` 现在在没有初始值时**直接报错**，不再“现场 kaiming 初始化一个”：原来的写法在不同 rank 上会生成不同的随机值，静默破坏一致性。

### 8.6 ⑥ 前向时激活槽位

```python
# MultiLoraTransformersModel._adapter_context
if EP 或 memory_efficient_init:
    self._lazy_wrap_model()          # 先包装，再挂 parametrization
with self.multi_adapter.adapter(adapter_name) as slot_name: ...

# TargetParameterLoraWrapper.activate
register_parametrization(module, param_name, LoraParameterProxy(self, slot_name))
with nn.utils.parametrize.cached():
    yield
remove_parametrizations(module, param_name, leave_parametrized=False)
```

- 必须先包装：EP 会**替换**专家参数对象，FSDP 会把参数换成 DTensor。如果先挂 parametrization 或先让 optimizer 记住旧参数对象，包装后就对不上了。
- `LoraParameterProxy.forward(w) = w + get_delta_weight(slot)`，在 EP 下用本地全部专家：`lora_A[slot][:, :r, :]`。
- **最新 head 是“进入上下文就挂”**，不再等 FSDP unshard。我在本机用 torch 2.8 CPU + gloo、2 个进程做了一个小实验：专家模块单独 `fully_shard(Shard(1))`、LoRA 参数在同一个 FSDP 单元里，分别测“被 FSDP 忽略的参数（对应 `ep_fsdp=1`）”、“立即挂”、“forward 里再挂（旧实现）”三种方式，三者输出都等于 W+ΔW 的结果，LoRA 都拿到了梯度。所以这次回退在 FSDP2 下没有发现功能问题。
- 两个租户各自的 `forward_backward` 在各自的上下文里执行，上下文退出时 `leave_parametrized=False` 移除 parametrization，base 权重不会被改。

### 8.7 ⑦ 梯度归一化与租户隔离（`grad_clip.py`、`get_ep_clip_kwargs`）

**租户隔离**：

```python
selected = {id(p) for p in parameters if p.requires_grad and p.grad is not None}   # 本租户的参数
ep_params     = [p for p in ep_param_groups['ep']     if id(p) in selected]
non_ep_params = [p for p in ep_param_groups['non_ep'] if id(p) in selected]
```

`model._ep_param_groups` 是**整个模型**的参数分组，包含所有租户的槽位。原来 EP 路径直接用它，导致租户 A 做 `clip_grad_and_step` 时，会把租户 B 还没 step 的梯度也除以 A 的 `num_tokens` 并参与 A 的梯度范数和裁剪。现在先和本租户的 `parameters` 取交集。

**专家梯度的额外除数**：

```python
# get_ep_clip_kwargs
if ep_fsdp.size() == 1:
    ep_clip_kwargs['ep_grad_divisor'] = self.device_mesh.world_size
# normalize_and_clip_grad_norm
_normalize_grads(ep_params, num_tokens * ep_grad_divisor)
_normalize_grads(non_ep_params, num_tokens)
```

为什么需要：

- 非专家参数由 FSDP reduce-scatter，梯度在所有 rank 上取**平均**（除以 world_size）。
- `ep_fsdp > 1` 时，专家模块单独 `fully_shard` 并 `set_gradient_divide_factor(world_size)`，也除了 world_size。
- `ep_fsdp == 1`（cookbook 配置 `ep_size = fsdp_size = 32`）时，专家参数被 FSDP 忽略，没有任何 reduce。每个 EP rank 的专家梯度来自所有 rank 经 all-to-all 发过来的 token，是**求和**，没有除以 world_size。
- 所以这时专家梯度比非专家大 world_size 倍，32 卡下就是 32 倍，会直接影响梯度范数、裁剪和学习效果。补一个除数就和其他参数对齐了。

`num_tokens <= 0` 时置为 1 的逻辑从 `_normalize_grads` 挪到入口，行为不变。

### 8.8 ⑧ 保存与恢复

**权重**（`_tenant_state_dict`）：`get_state_dict` 和保存都改走这个函数，对每个 EP 切分过的 wrapper，把 `lora_A` / `lora_B` 先 `to_local_tensor`（DTensor 时是 `full_tensor`，拼出 EP 内的完整分片）再沿专家维 all-gather，得到全部专家。`load` 前调用 `validate_checkpoint`，要求两个 key 都在且第 0 维等于总专家数，避免加载只含部分专家的旧 checkpoint。

**optimizer state**（回应了 kevssim 在 PR 上的评论，作者已修）：

- 保存：有 EP 专家参数时，`full_state_dict=False`、`cpu_offload=False`，拿到各 rank 自己的 state。`_gather_ep_optimizer_state` 先在 EP 组内 `all_gather_object` 比对每个专家参数的 state 字段、形状、dtype、`step`，不一致就报错；然后逐个张量 `full_tensor`（FSDP 内拼）+ 由 `ep_fsdp` 局部 rank 0 沿专家维 gather，只有 master 留下结果。一次只物化一个张量，控制峰值内存。
- 加载：每个 rank 都 `torch.load(mmap=True)` 读完整文件，`_slice_ep_optimizer_state` 按本 EP rank 切出自己的专家段（先校验专家维长度等于 `width * ep_size`，旧的只含 EP rank 0 的 checkpoint 会报错），`broadcast_from_rank0=False`。
- `_optimizer_param_name_mapping`：`TargetParameterLoraWrapper` 的参数名以槽位名结尾（`...lora_A.lora_1`，没有 `.weight`），原来只替换 `.lora_1.`，现在也处理结尾的情况。换槽恢复不再报 `Missing optimizer state`。
- `tests/transformers/test_native_fsdp_strategy.py` 用 4 进程 gloo、`ep=4` 和 `ep=2` 两种网格，验证换槽后恢复的 `exp_avg` / `exp_avg_sq` / `step` 逐位一致，再走一步参数也逐位一致。

### 8.9 ⑨ 注册与释放的顺序

```python
# acquire_lora：先校验并配置专家槽位，成功后才写 tenant 字段
self.target_parameter_manager.acquire(...)
_available_lora.tenant_config = config
_available_lora.tenant_adapter_name = tenant_adapter_name

# release_lora：先重置，最后才标记空闲
self._load_initial_weights(_lora.adapter_name)
self.target_parameter_manager.release(tenant_adapter_name)
_lora.tenant_config = None
_lora.tenant_adapter_name = None
```

- 原来先把槽位标成空闲再重置。重置过程中抛异常的话，槽位已经可以被新租户拿到，但里面还是旧租户的权重。现在异常时槽位仍属于旧租户，可以重试。`TargetParameterLoraManager.acquire` / `release` 内部也改成“先做事，后改映射”。
- 重置时清梯度（普通 LoRA、专家 LoRA、task head 都清）：租户 backward 之后、step 之前断开，旧梯度会残留在槽位上，下一个租户第一次 step 就会带上它。测试 `test_dsv4_multi_lora_saves_separate_tenant_weights` 专门覆盖了这个场景（B backward 后断开，新租户复用槽位，结果必须和干净运行一致）。
- `remove_adapter` 在 `memory_efficient_init` 时先 `_lazy_wrap_model`：初始值在 ⑤ 才记录，未包装就释放会触发 `reset_slot` 的报错。`optimizer_group.pop` 挪到 `release_lora` 之后，释放失败时租户状态保持完整。
- `_get_trainable_parameters`：租户没有 `target_parameters` 时，把专家 LoRA 槽位参数从可训练集合里去掉，否则它会被 optimizer 一起更新。

### 8.10 审查发现

1. **`ep_grad_divisor` 修的是一个影响很大的问题**。cookbook 的 32 卡配置正好是 `ep_fsdp=1`，修复前专家梯度放大 32 倍。建议在 PR 描述里把这条说得更明确，并确认 `ep_fsdp > 1` 和 `ep_fsdp == 1` 两种网格下专家梯度的数量级一致（现有单测只测了 `normalize_and_clip_grad_norm` 本身，没测 `get_ep_clip_kwargs` 的分支）。
2. **加载 optimizer 时所有 rank 都读文件**。原来只有 master 读再广播，现在有 EP 时每个 rank 都 `torch.load`。多节点部署时 checkpoint 目录必须在所有节点上可见（共享存储）。权重加载本来就是各 rank 读同一目录，所以大概率已经满足，但值得在文档或报错里说明。
3. **模型层调用 strategy 的私有方法**：`_tenant_state_dict` 直接调用 `self.strategy._gather_ep_state_tensor`。按 AGENTS.md，跨组件应使用公开接口，建议在 strategy 上暴露一个公开的“EP gather”方法。
4. **`parametrize.cached()` 的显存**（原有行为，非本 PR 引入）：缓存会在整个租户上下文里保留每层合并后的专家权重。开启 gradient checkpointing 时，本来可以在重算时再生成，现在会一直占着，相当于多一份本地专家权重。`ep_fsdp=1` 时本地专家权重本身就常驻，这份额外开销可能不小。可以作为问题问作者，实测 DSV4 32 卡下峰值显存是否有余量。
5. **测试覆盖**：
   - CPU 单进程：两个租户分别训练、保存，权重互不覆盖；断开后复用槽位；跨槽位加载 optimizer 后下一步更新一致。覆盖了 ⑦ 的隔离、⑧、⑨。
   - 4 卡 NPU（`ep=2, ep_fsdp=2`）：同一套流程，需要 `accel` 标记，PR 级 CI 不跑。
   - 没有覆盖：`ep_fsdp=1`（cookbook 实际用的网格）、多节点下的 `use_local_synchronization` 建组、`memory_efficient_init=False` + EP。CI 里 `test (cuda)` 失败，需要确认是否与本 PR 相关。

### 8.11 自测问题

1. 为什么专家 LoRA 槽位要在构造时、EP 之前建好？
2. `clone=False` 时，切出来的专家视图会不会和快照互相影响？
3. 为什么 `ep_fsdp == 1` 时专家梯度要额外除以 world_size？
4. 释放槽位时，为什么要先重置再把 `tenant_adapter_name` 置空？
5. 加载 optimizer 时，旧 checkpoint 只有 EP rank 0 的专家 state，现在会怎样？

<details>
<summary>参考答案</summary>

1. 这样 EP 前的完整快照里就有槽位的完整专家维度，源 rank 可以统一初始化并 scatter，各 rank 初始值一致；FSDP 包装时参数集合也固定下来，后续换租户不用改 FSDP 和 optimizer 的参数集合。
2. 不会。源 rank 在 FSDP 包装时把模型搬到 meta，视图被丢弃；广播只读快照；中间没有对视图做原地写。
3. 这时专家参数不受 FSDP 管理，梯度是所有 rank 的 token 贡献之和；非专家参数经 FSDP 平均过。不除的话专家梯度大 world_size 倍。
4. 重置失败时槽位仍属于旧租户，不会被新租户拿到带脏权重的槽位，也可以重试释放。
5. `_slice_ep_optimizer_state` 检查专家维长度不等于 `width * ep_size`，直接报 `Incomplete EP optimizer state`。

</details>
