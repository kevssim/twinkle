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

- 新的布局判断在 H = I 时（两个张量都是方阵）会直接报错。有没有其他模型会遇到这种情况？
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
