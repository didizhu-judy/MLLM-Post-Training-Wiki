# AReaL GRPO 框架 Wiki

> **AReaL**: A Large-Scale Asynchronous Reinforcement Learning System  
> 本文档基于 LLaVA-OneVision-1.5-RL 项目中的 AReaL 库，详细介绍 GRPO 算法的实现与工作流程。

---

## 目录

- [1. 什么是 AReaL GRPO？](#1-什么是-areal-grpo)
- [2. 高层训练流程](#2-高层训练流程)
- [3. 训练引擎 vs 推理引擎](#3-训练引擎-vs-推理引擎)
- [4. 运行 GRPO 脚本时发生了什么](#4-运行-grpo-脚本时发生了什么)
  - [4.1 初始化阶段](#41-初始化阶段)
  - [4.2 采样/生成阶段](#42-采样生成阶段)
  - [4.3 奖励计算](#43-奖励计算)
  - [4.4 策略更新](#44-策略更新)
- [5. 为什么这样设计](#5-为什么这样设计)
- [6. 常见疑惑与注意事项](#6-常见疑惑与注意事项)

---

## 1. 什么是 AReaL GRPO？

### 1.1 GRPO 算法概述

**Group Relative Policy Optimization (GRPO)** 是 DeepSeekMath (Shao et al., 2024) 提出的一种强化学习方法，**无需价值函数（Critic）**，而是通过对同一 prompt 的多个采样响应进行组内奖励归一化来估计优势（advantage）。

#### 核心目标函数

$$
J_{\text{GRPO}}(\theta) = \mathbb{E}_{\substack{q \sim P(Q),\\ \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(O|q)}} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\left( r_{i,t}(\theta) \hat{A}_{i,t},\ \text{clip}\left( r_{i,t}(\theta),\ 1-\epsilon,\ 1+\epsilon \right) \hat{A}_{i,t} \right) - \beta D_{\mathrm{KL}}\left[ \pi_\theta \middle| \pi_{\text{ref}} \right] \right]
$$

其中：
- $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ （重要性采样比率）
- $\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{R_i\}_{i=1}^G)}{\text{std}(\{R_i\}_{i=1}^G)}$ （组内归一化优势）

**关键特点**：
- **无需 Critic 模型**：通过组内归一化直接计算优势
- **强调差异性**：放大同组样本间的奖励差异，即使在稀疏奖励环境中也能保持梯度信号
- **适合推理任务**：特别适合数学、代码等具有明确正确/错误答案的任务

### 1.2 AReaL 系统特性

**AReaL** 是蚂蚁集团开发的开源**全异步**强化学习训练系统，具有以下特点：

1. **⚡ 灵活性**：单文件即可自定义多轮智能体 rollout 工作流
2. **📈 可扩展性**：通过算法-系统协同设计，实现稳定的全异步 RL 训练，从单节点扩展到 1000+ GPU
3. **✨ 前沿性能**：产出 SOTA 的数学、代码和搜索智能体
4. **🔧 异步架构**：推理和训练在不同 GPU 上分离，通过 HTTP 服务器（SGLang/vLLM）实现

---

## 2. 高层训练流程

AReaL 的 GRPO 训练遵循以下流程图：

```
┌──────────────────────────────────────────────────────────────────┐
│                    启动阶段 (Launcher)                             │
│  ┌────────────────────┐         ┌─────────────────────────┐      │
│  │  SGLang 推理服务器   │ ◄─────► │  FSDP 训练进程 (SPMD)    │      │
│  │  (GPU 0-3)         │         │  (GPU 4-7)              │      │
│  └────────────────────┘         └─────────────────────────┘      │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                   训练循环 (Training Loop)                         │
│                                                                    │
│  for global_step in range(max_steps):                            │
│                                                                    │
│    1️⃣  Rollout 阶段                                               │
│       └─► 提交 prompts 到 RemoteSGLangEngine                     │
│       └─► SGLang 生成 n_samples 个响应                           │
│       └─► 计算 reward（通过 RewardSystem）                        │
│       └─► 聚合成 batch                                            │
│                                                                    │
│    2️⃣  训练阶段                                                    │
│       └─► 重新计算 log probs（使用当前 policy）                   │
│       └─► 计算参考 log probs（KL penalty）                        │
│       └─► 计算 advantages（组内归一化）                           │
│       └─► PPO update（裁剪目标函数）                              │
│                                                                    │
│    3️⃣  权重同步阶段                                                │
│       └─► 暂停 rollout                                            │
│       └─► 更新权重到 SGLang 服务器                                │
│       └─► 更新版本号（用于 staleness 控制）                       │
│       └─► 恢复 rollout                                            │
│                                                                    │
│    4️⃣  辅助操作                                                    │
│       └─► 保存 checkpoint                                         │
│       └─► 运行 evaluation                                         │
│       └─► 记录 metrics 到 wandb                                   │
│                                                                    │
└──────────────────────────────────────────────────────────────────┘
```

### 关键特点

- **异步生成**：推理引擎持续处理请求，不阻塞训练
- **批量聚合**：积累足够的输出后才进行训练更新
- **版本控制**：通过 `set_version()` 跟踪 policy 版本，控制 off-policy 程度

---

## 3. 训练引擎 vs 推理引擎

AReaL 采用**引擎分离架构**，将推理和训练解耦到不同的组件：

### 3.1 推理引擎 (Inference Engine)

**类型**: `RemoteSGLangEngine` / `RemoteVLLMEngine`

**职责**：
- 维护 HTTP 推理服务器（SGLang/vLLM）
- 异步处理生成请求
- 接收训练引擎的权重更新
- 管理 rollout 队列和版本控制

**代码位置**：
```python
# 初始化推理引擎
rollout = RemoteSGLangEngine(config.rollout)
rollout.initialize(train_data_parallel_size=parallel_strategy.dp_size)

# 提交生成任务
req = ModelRequest(
    rid=uuid.uuid4().hex,
    input_ids=input_ids,
    image_data=byte_images,
    gconfig=self.gconfig,
)
resp = await engine.agenerate(req)
```

**配置示例** (`configs/qwen3vl8b_grounding_grpo.yaml`)：
```yaml
rollout:
  experiment_name: "qwen3vl"
  trial_name: "trial1"
  max_concurrent_rollouts: 256
  queue_size: null
  consumer_batch_size: 16
  max_head_offpolicyness: 4  # 最大允许的 staleness
  enable_rollout_tracing: false

sglang:
  model_path: Qwen/Qwen3-VL-8B-Instruct
  random_seed: 219
  skip_tokenizer_init: true
  dtype: bfloat16
  max_running_requests: 48
  context_length: 32768
  mem_fraction_static: 0.7
  enable_multimodal: true
```

### 3.2 训练引擎 (Training Engine)

**类型**: `FSDPPPOActor` (FSDP-based) / `MegatronPPOActor`

**职责**：
- 管理模型参数（FSDP/Megatron 并行）
- 执行前向传播（计算 log probs）
- 计算 advantages 和 loss
- 执行反向传播和优化器步骤
- 更新权重到推理引擎

**代码位置** (`engine/ppo_actor.py`)：
```python
class FSDPPPOActor(FSDPEngine):
    """FSDP-based PPO Actor that combines custom FSDPEngine with extended PPOActor."""
    
    def __init__(self, config: PPOActorConfig):
        super().__init__(config)
        self.actor = PPOActor(config, self)

    def compute_logp(self, data: dict, force_return_logits: bool = False):
        """计算 log probabilities，可选返回原始 logits"""
        return self.actor.compute_logp(data, force_return_logits)

    def compute_advantages(self, data: dict):
        """计算 GRPO 优势（组内归一化）"""
        return self.actor.compute_advantages(data)

    def ppo_update(self, batch: dict):
        """执行 PPO 策略更新"""
        self.actor.ppo_update(batch)
```

**配置示例**：
```yaml
actor:
  path: Qwen/Qwen3-VL-8B-Instruct
  use_decoupled_loss: true  # 使用解耦损失（GRPO 特性）
  attn_impl: sdpa
  dtype: bfloat16
  mb_spec:
    max_tokens_per_mb: 6144
  optimizer:
    type: adam
    lr: 2e-6
    weight_decay: 0.01
    lr_scheduler_type: constant
    gradient_clipping: 1.0
  group_size: 16  # GRPO 组大小
  eps_clip: 0.2   # PPO 裁剪参数
  reward_scaling: 10.0
  kl_ctl: 0.0     # KL 惩罚系数（0 表示不使用参考模型）
  recompute_logprob: true
```

### 3.3 权重同步机制

**关键代码** (`trains/image_focus_grpo.py`):
```python
# 暂停推理
rollout.pause()

# 更新权重
actor.update_weights(weight_update_meta)

# 更新版本号
actor.set_version(global_step + 1)
rollout.set_version(global_step + 1)
eval_rollout.set_version(global_step + 1)

# 恢复推理
rollout.resume()
```

**`WeightUpdateMeta`**：定义了如何在训练和推理引擎间传输权重
```python
weight_update_meta = WeightUpdateMeta.from_fsdp_xccl(allocation_mode)
```

---

## 4. 运行 GRPO 脚本时发生了什么

以 `scripts/qwen3vl8b_grounding_bbox_grpo.sh` 为例，逐步拆解训练过程。

### 4.1 初始化阶段

#### 4.1.1 启动命令

```bash
srun python3 -m areal.launcher.local \
  trains/image_focus_grpo.py \
  --config configs/qwen3vl8b_grounding_grpo.yaml \
  trial_name="run_$(date +%Y%m%d_%H%M%S)" \
  actor.image_focus_bbox_noise=false \
  actor.image_focus_method=kl
```

**关键组件**：
- `areal.launcher.local`: 本地启动器，负责启动推理服务器和训练进程
- `trains/image_focus_grpo.py`: 主训练脚本
- `--config`: YAML 配置文件
- CLI 覆盖：`trial_name`, `actor.image_focus_bbox_noise` 等

#### 4.1.2 配置加载

```python
def main(args):
    config, _ = load_expr_config(args, GRPOConfig)
    config: GRPOConfig
    
    rank = int(os.getenv("RANK"))
    seeding.set_random_seed(config.seed, f"trainer{rank}")
    allocation_mode = AllocationMode.from_str(config.allocation_mode)
```

**`allocation_mode`** 示例：`"sglang:d4p1t1+fsdp:d4p1t1"`
- `sglang:d4p1t1`: SGLang 使用 4 个数据并行，1 个 pipeline 并行，1 个 tensor 并行
- `fsdp:d4p1t1`: FSDP 训练使用相同的并行配置

#### 4.1.3 初始化训练引擎

```python
# 创建 FSDP 训练引擎
actor = FSDPPPOActor(config=config.actor)
actor.create_process_group(parallel_strategy=parallel_strategy)
actor.initialize(None, ft_spec)

# 连接到推理引擎
actor.connect_engine(rollout, weight_update_meta)

# 可选：参考模型（用于 KL 惩罚）
if config.actor.kl_ctl > 0 and config.ref is not None:
    ref = FSDPPPOActor(config=config.ref)
    ref.create_process_group(parallel_strategy=parallel_strategy)
    ref.initialize(None, ft_spec)
```

#### 4.1.4 初始化推理引擎

```python
# 训练用推理引擎
rollout = RemoteSGLangEngine(config.rollout)
rollout.initialize(train_data_parallel_size=parallel_strategy.dp_size)

# 评估用推理引擎（无 staleness 限制）
eval_rollout = RemoteSGLangEngine(deepcopy(config.rollout))
eval_rollout.config.max_head_offpolicyness = int(1e12)
eval_rollout.initialize()
```

#### 4.1.5 初始化数据集与工作流

```python
# 加载数据集
processor, tokenizer = load_hf_processor_and_tokenizer(config.tokenizer_path)
train_dataset = get_dataset(
    path=config.train_dataset.path,
    rank=rank,
    world_size=actor.data_parallel_world_size,
    split=config.train_dataset.split,
    processor=processor,
)

# 创建 DataLoader
train_dataloader = StatefulDataLoader(
    subset_train_dataset,
    batch_size=config.train_dataset.batch_size // actor.data_parallel_world_size,
    shuffle=config.train_dataset.shuffle,
    collate_fn=lambda x: x,
)

# 创建奖励系统
reward_system = RewardSystem()

# 创建 Workflow
workflow = VisionRLVRWorkflow(
    reward_fn=reward_system.reward,
    gconfig=config.gconfig,
    tokenizer=tokenizer,
    processor=processor,
    enable_thinking=False,
    stat_by_type=True,
)
```

#### 4.1.6 初始化辅助工具

```python
# 检查点保存
saver = Saver(config.saver, ft_spec)

# 统计日志（wandb/tensorboard）
stats_logger = StatsLogger(config, ft_spec)

# 评估器
evaluator = Evaluator(config.evaluator, ft_spec)

# 恢复训练
recover_handler = RecoverHandler(config.recover, ft_spec)
recover_info = recover_handler.load(
    actor, saver, evaluator, stats_logger, train_dataloader,
    inference_engine=rollout, weight_update_meta=weight_update_meta
)
start_step = recover_info.last_step_info.next().global_step if recover_info else 0
```

---

### 4.2 采样/生成阶段

#### 4.2.1 准备 Batch

```python
with stats_tracker.record_timing("rollout"):
    batch = None
    if actor.is_data_parallel_head():
        if config.actor.use_decoupled_loss:
            # GRPO 模式：准备多个样本
            batch = rollout.prepare_batch(
                train_dataloader,
                workflow=workflow,
                should_accept_fn=lambda sample: True,
            )
        else:
            # 标准 PPO 模式
            batch = rollout.rollout_batch(
                next(data_generator),
                workflow=workflow,
            )
        batch = tensor_container_to(batch, actor.device)
    
    # 广播到所有进程
    batch = broadcast_tensor_container(
        batch,
        src_rank=actor.current_data_parallel_head(),
        group=actor.context_and_model_parallel_group,
    )
```

**`prepare_batch` 内部流程** (`RemoteSGLangEngine`):
1. 从 dataloader 取出一个 prompt
2. 提交 `n_samples` 个生成请求到 SGLang 服务器
3. 异步等待所有响应完成
4. 调用 `workflow.arun_episode()` 处理每个响应

#### 4.2.2 Workflow 执行

**`VisionRLVRWorkflow.arun_episode()`** (`workflow/vision_rlvr.py`):

```python
async def arun_episode(self, engine, data):
    # 1. 处理输入（图像 + 文本）
    processed_input = self.processor(
        images=data["images"] if len(data["images"]) > 0 else None,
        text=data["messages"],
        padding=False,
        return_tensors="pt",
    )
    input_ids = processed_input["input_ids"].tolist()[0]
    
    # 2. 创建生成请求
    n_samples = self.gconfig.n_samples
    req = ModelRequest(
        rid=uuid.uuid4().hex,
        input_ids=input_ids,
        image_data=image2base64(data["images"]),
        gconfig=self.gconfig.new(n_samples=1),
    )
    
    # 3. 并发生成 n_samples 个响应
    resps = await asyncio.gather(*[engine.agenerate(req) for _ in range(n_samples)])
    
    # 4. 计算奖励
    results = []
    for i, resp in enumerate(resps):
        seq = resp.input_tokens + resp.output_tokens
        logprobs = [0.0] * resp.input_len + resp.output_logprobs
        loss_mask = [0] * resp.input_len + [1] * resp.output_len
        
        prompt_str = self.tokenizer.decode(input_ids)
        completions_str = self.tokenizer.decode(resp.output_tokens)
        
        # 调用奖励函数
        reward = await self.async_reward_fn(
            prompt=prompt_str,
            completions=completions_str,
            prompt_ids=resp.input_tokens,
            completion_ids=resp.output_tokens,
            **data,
        )
        
        # 构建结果
        res = dict(
            input_ids=torch.tensor(seq).unsqueeze(0),
            loss_mask=torch.tensor(loss_mask).unsqueeze(0),
            logprobs=torch.tensor(logprobs).unsqueeze(0),
            rewards=torch.tensor([reward["reward"]]).float(),
            multi_modal_input=[{
                "pixel_values": processed_input["pixel_values"],
                "image_grid_thw": processed_input["image_grid_thw"],
            }],
        )
        results.append(res)
    
    # 5. 拼接成 batch
    result_batch = concat_padded_tensors(results)
    return result_batch
```

**Batch 结构**：
```python
{
    "input_ids": Tensor[batch, seq_len],        # 完整序列
    "loss_mask": Tensor[batch, seq_len],        # 1 表示生成部分
    "logprobs": Tensor[batch, seq_len],         # 生成时的 log probs
    "rewards": Tensor[batch],                   # 标量奖励
    "attention_mask": Tensor[batch, seq_len],   # 全 1
    "multi_modal_input": List[Dict],            # 图像特征
    "answer": List[str],                        # 答案（metadata）
    "source": List[str],                        # 数据来源（metadata）
}
```

---

### 4.3 奖励计算

#### 4.3.1 奖励系统

**`RewardSystem`** (`reward/reward_system.py`):

```python
class RewardSystem:
    def reward(self, prompt: str, completions: str, answer: str | list[str], 
               answer_type: AnswerType = None, *args, **kwargs):
        # 根据 answer_type 选择对应的奖励函数
        reward_fn = REWARD_FUNCTION_MAPPING.get(answer_type, string_matching_reward_fn)
        scores = reward_fn(completions, answer)
        
        rewards = {"acc_reward": scores}
        
        # 空间推理任务需要检查是否包含 bbox
        if kwargs.get("problem_type") == ProblemType.SPATIAL_REASONING:
            bbox_reward = must_have_bbox_reward_fn(completions)
            scores = scores + bbox_reward * 0.5
            rewards["bbox_reward"] = bbox_reward
        
        rewards["reward"] = scores
        return rewards
```

**支持的奖励类型**：
```python
REWARD_FUNCTION_MAPPING = {
    AnswerType.NUMBER: number_reward_fn,          # 数值比较
    AnswerType.MATH_EXPRESSIONS: math_reward_fn,   # 数学表达式等价
    AnswerType.HTML_CODE: html_reward_fn,          # HTML 代码执行结果
    AnswerType.SVG_CODE: svg_reward_fn,            # SVG 代码渲染结果
    AnswerType.BOOLEAN: bool_reward_fn,            # 布尔值匹配
    AnswerType.MULTIPLE_CHOICE: multiplechoice_reward_fn,
    AnswerType.OCRTEXT: ocr_reward_fn,             # OCR 文本匹配
    AnswerType.BBOX: bbox_reward_fn,               # BBox IoU
    AnswerType.CRITIC: critic_reward_fn,           # Critic 模型评分
    AnswerType.ANY: string_matching_reward_fn,     # 字符串匹配
}
```

#### 4.3.2 Image Focus 奖励增强

**核心思想**：通过对比原始图像和加噪图像的输出差异，奖励那些对视觉信息依赖更强的响应。

**代码实现** (`trains/image_focus_grpo.py:402-641`):

```python
# 1. 计算原始 logits
logp, logits = actor.compute_logp(batch, force_return_logits=True)
batch["prox_logp"] = logp

# 2. 准备加噪 batch
noised_batch = copy.deepcopy(batch)
for mm_idx, mm_input in enumerate(noised_batch["multi_modal_input"]):
    pixel_values = mm_input["pixel_values"].clone().detach()
    
    if use_bbox_noise and is_refl4:
        # 仅对 bbox 区域加噪
        # ... 根据 answer 中的 bbox 坐标计算 patch 索引
        noise = torch.randn_like(pixel_values[bbox_patch_indices])
        pixel_values[bbox_patch_indices] = pixel_values[bbox_patch_indices] * 0.5 + noise * 0.5
    else:
        # 全图加噪
        pixel_values = pixel_values * 0.5 + torch.randn_like(pixel_values) * 0.5
    
    mm_input["pixel_values"] = pixel_values

# 3. 计算加噪后的 logits
_, noised_logits = actor.compute_logp(noised_batch, force_return_logits=True)

# 4. 计算 KL/JS 散度
if image_focus_method == 'kl':
    metric_per_sample = compute_kl_divergence(
        logits=logits,
        noised_logits=noised_logits,
        loss_mask=batch["loss_mask"],
        top_entropy_percent=config.actor.image_focus_top_entropy_pct
    )
elif image_focus_method == 'js':
    metric_per_sample = compute_js_divergence_extreme_range(
        logits=logits,
        noised_logits=noised_logits,
        loss_mask=batch["loss_mask"],
        extreme_pct=config.actor.image_focus_extreme_pct
    )

# 5. 在 group 内排序并分配奖励
group_size = config.actor.group_size
n_groups = batch_size // group_size
metric_reward_bonus = torch.zeros_like(batch["rewards"])

for group_idx in range(n_groups):
    start_idx = group_idx * group_size
    end_idx = start_idx + group_size
    
    group_metrics = metric_per_sample[start_idx:end_idx]
    sorted_indices = torch.argsort(group_metrics)
    ranks = torch.empty_like(sorted_indices)
    ranks[sorted_indices] = torch.arange(group_size, device=group_metrics.device)
    
    # rank 0 得到 min，rank N-1 得到 max
    normalized_rank = ranks.float() / (group_size - 1) if group_size > 1 else 0
    group_bonus = reward_min + normalized_rank * (reward_max - reward_min)
    metric_reward_bonus[start_idx:end_idx] = group_bonus

# 6. 添加到原始奖励
batch["rewards"] += metric_reward_bonus
```

**KL 散度计算** (`compute_kl_divergence`):
```python
def compute_kl_divergence(logits, noised_logits, loss_mask, top_entropy_percent=1.0):
    with torch.no_grad():
        # 对齐长度
        min_len = min(logits.shape[1], loss_mask.shape[1] - 1)
        logits = logits[:, :min_len, :]
        noised_logits = noised_logits[:, :min_len, :]
        loss_mask_shifted = loss_mask[:, 1:min_len+1]  # 跳过第一个位置
        
        # 计算概率分布
        log_probs = F.log_softmax(logits, dim=-1)
        noised_log_probs = F.log_softmax(noised_logits, dim=-1)
        probs = F.softmax(logits, dim=-1)
        
        # 可选：只在高熵位置计算 KL
        if top_entropy_percent < 1.0:
            entropy = -(probs * log_probs).sum(dim=-1)
            # ... 筛选高熵位置
        
        # 计算每个样本的 KL 散度
        kl_div_per_sample = []
        for i in range(batch_size):
            sample_mask = loss_mask_shifted[i].float()
            sample_probs = probs[i]
            sample_log_probs = log_probs[i]
            sample_noised_log_probs = noised_log_probs[i]
            
            # KL(P || Q) = sum(P * log(P/Q))
            kl_div = (sample_probs * (sample_log_probs - sample_noised_log_probs)).sum(dim=-1)
            kl_div_masked = kl_div * sample_mask
            kl_div_per_sample.append(kl_div_masked.sum() / (sample_mask.sum() + 1e-8))
        
        return torch.stack(kl_div_per_sample)
```

---

### 4.4 策略更新

#### 4.4.1 重新计算 Log Probs

```python
with stats_tracker.record_timing("recompute_logp"):
    logp, logits = actor.compute_logp(batch, force_return_logits=True)
    batch["prox_logp"] = logp
```

**为什么重新计算？**
- 生成时的 `logprobs` 来自旧的 policy $\pi_{\theta_{\text{old}}}$
- 训练时需要当前 policy $\pi_\theta$ 的 log probs 来计算重要性采样比率

**`compute_logp` 实现** (`engine/ppo_actor.py`):
```python
@torch.no_grad()
def compute_logp(self, data: dict, force_return_logits: bool = False):
    # 调用 FSDPEngine.forward
    return self.engine.forward(
        input_=data,
        aggregate_fn=lambda xs: torch.cat(xs, dim=-1),
        force_return_logits=force_return_logits,
    )
```

**`FSDPEngine.forward`** (`engine/fsdp_engine.py`):
```python
@torch.no_grad()
def forward(self, input_: Dict, force_return_logits: bool = False):
    if force_return_logits:
        # 自定义实现：同时返回 logprobs 和 logits
        logprobs_list = []
        logits_list = []
        
        for mb_input in mb_list:
            outputs = self.model(**mb_input)
            logits = outputs.logits.squeeze(0)
            
            # 移除 padding
            if pad_length > 0:
                logits = logits[:-pad_length]
            
            # 计算 logprobs
            logprobs = self._compute_logprobs(logits, mb_input)
            
            logprobs_list.append(logprobs)
            logits_list.append(logits)
        
        # 聚合并重排序
        logprobs_final = pad_and_stack_tensors_along_first_dim(reordered_logprobs)
        logits_final = pad_and_stack_tensors_along_first_dim(reordered_logits)
        
        return logprobs_final, logits_final
    else:
        # 标准实现：只返回 logprobs
        return super().forward(input_, ...)
```

#### 4.4.2 计算参考 Log Probs（可选）

```python
if ref is not None:
    with stats_tracker.record_timing("ref_logp"):
        batch["ref_logp"] = ref.compute_logp(batch)
```

**KL 惩罚**：防止新 policy 偏离参考 policy 太远
$$
\beta D_{\mathrm{KL}}\left[ \pi_\theta \middle| \pi_{\text{ref}} \right] = \beta \mathbb{E}_{t} \left[ \log \pi_\theta(a_t|s_t) - \log \pi_{\text{ref}}(a_t|s_t) \right]
$$

#### 4.4.3 计算 Advantages

```python
with stats_tracker.record_timing("compute_advantage"):
    batch = actor.compute_advantages(batch)
```

**GRPO Advantage 计算**：
```python
def compute_advantages(self, batch: dict) -> dict:
    rewards = batch["rewards"]  # [batch]
    group_size = self.config.group_size
    n_groups = len(rewards) // group_size
    
    advantages = torch.zeros_like(rewards)
    for g in range(n_groups):
        start, end = g * group_size, (g + 1) * group_size
        group_rewards = rewards[start:end]
        
        # 组内归一化
        mean = group_rewards.mean()
        std = group_rewards.std() + 1e-8
        group_advantages = (group_rewards - mean) / std
        
        advantages[start:end] = group_advantages
    
    batch["advantages"] = advantages
    return batch
```

**奖励归一化配置**：
```yaml
actor:
  reward_norm:
    mean_level: group  # 在 group 内计算均值
    std_level: group   # 在 group 内计算标准差
    group_size: 16
  adv_norm:
    mean_level: batch  # 在整个 batch 内计算均值
    std_level: batch   # 在整个 batch 内计算标准差
```

#### 4.4.4 PPO Update

```python
with stats_tracker.record_timing("train_step"), stats_tracker.scope("grpo_actor"):
    actor.ppo_update(batch)
    actor.step_lr_scheduler()
```

**PPO Loss 函数**：
```python
def ppo_loss_fn(logits, input_data, temperature, eps_clip, kl_ctl):
    # 1. 计算当前 policy 的 log probs
    log_probs = F.log_softmax(logits / temperature, dim=-1)
    selected_log_probs = log_probs.gather(-1, input_data["input_ids"].unsqueeze(-1)).squeeze(-1)
    
    # 2. 计算重要性采样比率
    old_log_probs = input_data["prox_logp"]  # 生成时的 log probs
    ratio = torch.exp(selected_log_probs - old_log_probs)
    
    # 3. 裁剪目标函数
    advantages = input_data["advantages"]
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * advantages
    policy_loss = -torch.min(surr1, surr2)
    
    # 4. KL 惩罚（可选）
    if kl_ctl > 0:
        ref_log_probs = input_data["ref_logp"]
        kl_penalty = kl_ctl * (selected_log_probs - ref_log_probs)
        policy_loss += kl_penalty
    
    # 5. 应用 loss mask
    loss_mask = input_data["loss_mask"]
    masked_loss = policy_loss * loss_mask
    
    # 6. 平均 loss
    total_loss = masked_loss.sum() / loss_mask.sum()
    return total_loss
```

**配置参数**：
```yaml
actor:
  eps_clip: 0.2              # PPO 裁剪下限：1 - 0.2 = 0.8
  eps_clip_higher: 0.28      # PPO 裁剪上限：1 + 0.28 = 1.28
  temperature: 1.0           # softmax 温度
  kl_ctl: 0.0                # KL 惩罚系数（0 表示不使用）
  reward_scaling: 10.0       # 奖励缩放
  reward_bias: -0.5          # 奖励偏置
  ppo_n_minibatches: 1       # PPO mini-batch 数量
  behav_imp_weight_cap: 5.0  # 重要性采样权重上限
```

#### 4.4.5 权重更新

```python
# 暂停推理
rollout.pause()

# 更新权重到推理引擎
with stats_tracker.record_timing("update_weights"):
    actor.update_weights(weight_update_meta)
    
    # 更新版本号
    actor.set_version(global_step + 1)
    rollout.set_version(global_step + 1)
    eval_rollout.set_version(global_step + 1)

# 恢复推理
rollout.resume()
```

**版本控制作用**：
- 每个生成的样本记录了生成时的 policy 版本
- 训练时检查样本的 staleness = 当前版本 - 样本版本
- 如果 staleness > `max_head_offpolicyness`，丢弃该样本
- 防止使用过于陈旧的 off-policy 数据

#### 4.4.6 辅助操作

```python
# 保存 checkpoint
with stats_tracker.record_timing("save"):
    saver.save(actor, epoch, step, global_step, tokenizer=tokenizer, processor=processor)

# 运行 evaluation
if valid_dataloader is not None:
    with stats_tracker.record_timing("eval"):
        def evaluate_fn():
            for data in valid_dataloader:
                for item in data:
                    eval_rollout.submit(item, eval_workflow)
            eval_rollout.wait(cnt, timeout=None)
        
        evaluator.evaluate(evaluate_fn, epoch, step, global_step)

# 保存恢复信息
with stats_tracker.record_timing("checkpoint_for_recover"):
    recover_handler.dump(actor, step_info, saver, evaluator, stats_logger, train_dataloader)

# 上传统计到 wandb
stats = actor.export_stats()
stats_logger.commit(epoch, step, global_step, stats)
```

---

## 5. 为什么这样设计

### 5.1 异步架构的优势

**传统同步 RL**：
```
Train GPU: [等待生成 ────────────────────] [训练更新]
Infer GPU: [忙碌生成] [空闲 ────────────────]
```

**AReaL 异步 RL**：
```
Train GPU: [训练更新] [训练更新] [训练更新] ...
Infer GPU: [生成] [生成] [生成] [生成] [生成] ...
```

**收益**：
- **2.77× 加速**（v0.3 实验结果）
- 推理和训练 GPU 利用率都更高
- 简化多轮智能体训练的设置

### 5.2 GRPO 的优势

**相比标准 PPO**：
- ✅ 无需训练 Critic 模型（节省 50% 训练参数）
- ✅ 更稳定（组内归一化减少方差）
- ✅ 更适合推理任务（强调相对好坏而非绝对值）

**相比 REINFORCE**：
- ✅ 更低方差（组内归一化 > 全局 baseline）
- ✅ 更快收敛（多样本对比学习）

### 5.3 引擎分离的优势

**模块化**：
- 推理引擎可以独立扩展（SGLang/vLLM）
- 训练引擎可以选择不同后端（FSDP/Megatron）
- 两者通过 HTTP/RPC 通信，解耦度高

**灵活性**：
- 可以在不同硬件上运行（推理用 A100，训练用 H200）
- 可以动态调整推理/训练 GPU 比例
- 支持多个推理服务器连接到同一训练进程

**容错性**：
- 推理服务器崩溃不影响训练进程
- 训练进程可以从 checkpoint 恢复

### 5.4 Image Focus 的设计动机

**问题**：视觉模型可能过度依赖文本，忽略图像信息

**解决方案**：
1. 加噪图像作为对照实验
2. 计算输出分布差异（KL/JS 散度）
3. 奖励那些对图像依赖更强的响应

**为什么有效**：
- 迫使模型真正"看"图像
- 防止模型仅靠文本推理
- 提升视觉 grounding 能力

**BBox 局部加噪**：
- 仅对目标区域加噪，保留上下文
- 更精确地测量对特定区域的依赖
- 适用于 spatial reasoning 任务

---

## 6. 常见疑惑与注意事项

### 6.1 为什么需要 `force_return_logits`？

**问题**：标准的 `compute_logp` 只返回 log probs，无法计算 KL 散度

**解决方案**：扩展 `FSDPEngine` 支持同时返回 logits
```python
# 标准调用
logp = actor.compute_logp(batch)

# Image Focus 需要
logp, logits = actor.compute_logp(batch, force_return_logits=True)
```

**实现关键**：
- 在 `forward` 中保存原始 logits
- 同时返回 logprobs 和 logits
- 确保两者经过相同的 padding 处理

### 6.2 为什么要深拷贝 `multi_modal_input`？

**问题**：直接修改会影响原始 batch
```python
noised_batch = copy.deepcopy(batch)  # 深拷贝整个 batch
for mm_input in noised_batch["multi_modal_input"]:
    pixel_values = mm_input["pixel_values"].clone()  # 再 clone tensor
```

**原因**：
- `deepcopy` 可能只复制引用，不复制 tensor 底层存储
- `clone()` 确保创建新的 tensor 存储
- 避免修改 `noised_batch` 影响 `batch`

### 6.3 为什么 `loss_mask` 要 shift？

**代码**：
```python
loss_mask_shifted = loss_mask[:, 1:min_len+1]  # skip first position
```

**原因**：
- `logits[t]` 预测的是 `input_ids[t+1]`（自回归）
- `loss_mask[t]` 标记的是 `input_ids[t]` 是否计算 loss
- 所以 `logits[t]` 应该对应 `loss_mask[t+1]`

**示例**：
```
input_ids:   [<bos>, "What", "is", "1+1", "?",  "2"]
loss_mask:   [  0,     0,     0,     0,    0,    1 ]
logits:      [pred0, pred1, pred2, pred3, pred4]
              ↓      ↓      ↓      ↓      ↓
predicted:   ["What", "is", "1+1", "?",  "2"]

# loss_mask_shifted:
#   [0, 0, 0, 0, 1]  (对应 pred0-pred4)
# 只有 pred4（预测"2"）参与 loss 计算
```

### 6.4 为什么要组内排序分配奖励？

**GRPO 核心思想**：不关心绝对奖励值，只关心相对好坏

**实现**：
```python
# 对 KL 散度排序
sorted_indices = torch.argsort(group_metrics)  # 升序
ranks = ...  # rank 0 = 最小 KL，rank N-1 = 最大 KL

# KL 越大 → 对图像依赖越强 → 奖励越高
bonus = reward_min + normalized_rank * (reward_max - reward_min)
```

**为什么不直接用 KL 值**：
- KL 值的量级可能变化很大
- 组内排序更稳定
- 与 GRPO 的 group normalization 哲学一致

### 6.5 `use_decoupled_loss` 是什么？

**标准 PPO**：
```python
# 生成时
batch = rollout.rollout_batch(prompt, workflow)  # 一次生成多个样本
```

**Decoupled Loss (GRPO)**：
```python
# 准备时
batch = rollout.prepare_batch(dataloader, workflow)  # 先收集多个样本

# 训练时
logp = actor.compute_logp(batch)  # 重新计算所有 log probs
```

**区别**：
- 标准 PPO：生成和训练紧密耦合
- Decoupled Loss：生成和训练分离，允许更灵活的 advantage 计算

**配置**：
```yaml
actor:
  use_decoupled_loss: true   # 启用 GRPO 模式
  recompute_logprob: true    # 必须重新计算 log probs
```

### 6.6 `max_head_offpolicyness` 的作用

**问题**：异步训练中，样本生成时的 policy 可能已经过时

**解决方案**：版本控制
```python
# 生成时
sample["versions"] = [policy_version] * len(output_tokens)

# 训练时
current_version = actor.get_version()
staleness = current_version - sample["versions"].max()

if staleness > max_head_offpolicyness:
    discard(sample)  # 丢弃过时样本
```

**配置建议**：
```yaml
rollout:
  max_head_offpolicyness: 4  # 训练模式：允许 4 步延迟
  
eval_rollout:
  max_head_offpolicyness: 1e12  # 评估模式：不限制
```

### 6.7 如何调试奖励计算？

**启用 dump**：
```yaml
workflow:
  dump_dir: ./experiments/logs/generated-train
```

**查看生成的文件**：
```
./experiments/logs/generated-train/
├── 0/  # version 0
│   ├── query_001.txt
│   ├── query_002.txt
│   └── ...
├── 1/  # version 1
└── ...
```

**文件内容**：
```
idx: 1 / 16, seqlen: 256, reward is 0.8
prompt is:
<image>
What is shown in the image?

sequence is:
The image shows a cat sitting on a mat.

idx: 2 / 16, seqlen: 245, reward is 0.2
...
```

**打印奖励分布**：
```python
stats_tracker.get("rollout").scalar(
    reward_mean=rewards.mean(),
    reward_max=rewards.max(),
    reward_min=rewards.min(),
)
```

### 6.8 如何处理 OOM？

**减少 batch size**：
```yaml
train_dataset:
  batch_size: 8  # 减小
  
actor:
  mb_spec:
    max_tokens_per_mb: 4096  # 减小
```

**启用 gradient checkpointing**：
```yaml
actor:
  gradient_checkpointing: true
```

**减少 n_samples**：
```yaml
gconfig:
  n_samples: 8  # 从 16 减少到 8
```

**使用更高效的 attention**：
```yaml
actor:
  attn_impl: flash_attn_2  # 或 sdpa
```

### 6.9 如何加速训练？

**增加并行度**：
```yaml
allocation_mode: "sglang:d8p1t1+fsdp:d8p1t1"  # 从 d4 增加到 d8
```

**增加 concurrent rollouts**：
```yaml
rollout:
  max_concurrent_rollouts: 512  # 从 256 增加到 512
```

**减少 recompute**：
```yaml
actor:
  recompute_logprob: false  # 仅在 GRPO 必须为 true
```

**使用 LoRA**：
```yaml
actor:
  lora:
    enabled: true
    r: 64
    alpha: 128
```

### 6.10 如何监控训练状态？

**Wandb Dashboard**：
```yaml
stats_logger:
  wandb:
    mode: online
    project: qwen3vl-grounding
    entity: your_username
```

**关键指标**：
- `rollout/reward`: 平均奖励
- `grpo_actor/loss`: 训练 loss
- `grpo_actor/approx_kl`: KL 散度（policy 变化幅度）
- `grpo_actor/clip_frac`: 裁剪比例（> 0.3 表示学习率过高）
- `image_focus/kl_div_mean`: Image Focus KL 散度
- `rollout/reward_<problem_type>`: 按问题类型分组的奖励

**终端输出**：
```
Step 100/5000 | Reward: 0.65 | Loss: 0.23 | KL: 0.015 | Time: 12.3s
Step 101/5000 | Reward: 0.68 | Loss: 0.21 | KL: 0.014 | Time: 12.1s
```

---

## 附录

### A. 配置文件完整示例

**`configs/qwen3vl8b_grounding_grpo.yaml`**:
```yaml
experiment_name: "qwen3vl"
trial_name: "trial1"
seed: 219
total_train_epochs: 30
tokenizer_path: ${actor.path}

# 集群配置
cluster:
  n_nodes: 1
  n_gpus_per_node: 8
  cluster_name: lrc-alpha-sg
  fileroot: ./experiments

# 并行策略：4 DP + 1 PP + 1 TP
allocation_mode: "sglang:d4p1t1+fsdp:d4p1t1"

# 推理引擎配置
rollout:
  max_concurrent_rollouts: 256
  consumer_batch_size: 16
  max_head_offpolicyness: 4

# 生成配置
gconfig:
  n_samples: 16
  min_new_tokens: 0
  max_new_tokens: 4096
  greedy: false
  temperature: 1.0

# 训练引擎配置
actor:
  path: Qwen/Qwen3-VL-8B-Instruct
  use_decoupled_loss: true
  attn_impl: sdpa
  dtype: bfloat16
  mb_spec:
    max_tokens_per_mb: 6144
  optimizer:
    type: adam
    lr: 2e-6
    weight_decay: 0.01
    lr_scheduler_type: constant
    gradient_clipping: 1.0
  group_size: 16
  eps_clip: 0.2
  reward_scaling: 10.0
  kl_ctl: 0.0
  recompute_logprob: true
  # Image Focus 配置
  image_focus_method: kl
  image_focus_kl_reward_min: -0.2
  image_focus_kl_reward_max: 0.2
  image_focus_top_entropy_pct: 1.0
  image_focus_bbox_noise: false

# SGLang 配置
sglang:
  model_path: ${actor.path}
  dtype: bfloat16
  max_running_requests: 48
  context_length: 32768
  mem_fraction_static: 0.7
  enable_multimodal: true

# 数据集配置
train_dataset:
  batch_size: 16
  shuffle: true
  num_workers: 4
  path: /path/to/data/*.parquet
  type: rl

# 工具配置
saver:
  freq_steps: 250
evaluator:
  freq_steps: 50
stats_logger:
  wandb:
    mode: online
    project: qwen3vl-grounding
```

### B. 启动脚本示例

**`scripts/qwen3vl8b_grounding_bbox_grpo.sh`**:
```bash
#!/bin/bash
#SBATCH --job-name=qwen3vl8b_grounding_grpo
#SBATCH --output=./slurmlogs/%x_%j.out
#SBATCH --time=5-00:00:00
#SBATCH --partition=lrc-xlong
#SBATCH --gres=gpu:h200:8
#SBATCH --nodes=1
#SBATCH --ntasks=1

source .venv/bin/activate

export HF_HOME=/path/to/.cache/huggingface
export WANDB_ENTITY="your_username"

BBOX_NOISE=false

srun python3 -m areal.launcher.local \
  trains/image_focus_grpo.py \
  --config configs/qwen3vl8b_grounding_grpo.yaml \
  trial_name="run_$(date +%Y%m%d_%H%M%S)" \
  actor.image_focus_bbox_noise=$BBOX_NOISE \
  actor.image_focus_method=kl
```

### C. 数据集格式

**Parquet 文件结构**:
```python
{
    "messages": [  # 对话历史
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "<image>\nWhat's in this image?"}
    ],
    "images": ["path/to/image.jpg"],  # 图像路径
    "answer": "[150, 200, 300, 400]",  # 答案（格式取决于任务）
    "answer_type": "BBOX",  # 答案类型
    "problem_type": "SPATIAL_REASONING",  # 问题类型
    "source": "refl4",  # 数据来源
    "query_id": "sample_001"  # 样本 ID
}
```

### D. 关键数据结构

**ModelRequest** (`areal/api/io_struct.py`):
```python
@dataclass
class ModelRequest:
    rid: str  # 请求 ID
    input_ids: List[int]  # 输入 token IDs
    image_data: Optional[bytes]  # 图像数据（base64）
    gconfig: GenerationHyperparameters  # 生成配置
    tokenizer: PreTrainedTokenizerFast
    processor: AutoProcessor
```

**ModelResponse**:
```python
@dataclass
class ModelResponse:
    rid: str  # 请求 ID
    input_tokens: List[int]  # 输入 tokens
    output_tokens: List[int]  # 输出 tokens
    input_len: int  # 输入长度
    output_len: int  # 输出长度
    output_logprobs: List[float]  # 输出 log probs
    output_versions: List[int]  # 每个 token 的 policy 版本
```

### E. 参考资源

**论文**：
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/pdf/2402.03300)
- [AReaL: Large-Scale Asynchronous Reinforcement Learning](https://arxiv.org/abs/2505.24298)

**代码仓库**：
- [AReaL GitHub](https://github.com/inclusionAI/AReaL)
- [LLaVA-OneVision-1.5-RL](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-1.5-RL)

**文档**：
- [AReaL Documentation](https://inclusionai.github.io/AReaL/)
- [GRPO Algorithm Guide](https://inclusionai.github.io/AReaL/algorithms/grpo.html)

---

## 总结

本文档详细介绍了 AReaL GRPO 框架的核心概念、工作流程和实现细节。主要要点：

1. **GRPO 算法**：无需 Critic，通过组内奖励归一化估计 advantage
2. **异步架构**：推理和训练解耦，实现 2.77× 加速
3. **训练流程**：Rollout → 奖励计算 → 重新计算 log probs → 计算 advantages → PPO update → 权重同步
4. **Image Focus**：通过加噪图像对比，增强视觉依赖性
5. **版本控制**：防止使用过于陈旧的 off-policy 数据

希望本文档能帮助你理解和使用 AReaL GRPO 框架！

