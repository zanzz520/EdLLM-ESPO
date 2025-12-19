# EdLLM + ESPO 整合使用指南

## 📋 已完成的工作

✅ **阶段1-2: 核心代码实现完成**

已经创建/修改的文件：

### 新增文件
1. `rl/__init__.py` - RL模块初始化
2. `rl/edllm_espo_trainer.py` - 核心训练器（整合EdLLM和ESPO）
3. `rl/edllm_rl_train.py` - RL训练入口脚本
4. `rl/data_utils.py` - RL数据集加载工具
5. `rl/rewards.py` - 奖励函数（支持GSM8K、MATH等）
6. `configs/config_rl.yaml` - RL训练配置文件

### 修改文件
1. `diffusion.py` - 添加了RL支持方法：
   - `forward_at_t0()`: 获取t=0时的logits
   - `compute_sequence_elbo()`: 计算序列ELBO
2. `main.py` - 添加了`rl_train`模式入口

---

## 🚀 下一步操作

### 步骤1: 安装依赖

首先需要安装ESPO和其他RL训练依赖：

```bash
cd d:\25年秋\实习\EdLLM-ESPO\EdLLM-main\EdLLM-main

# 安装TRL和相关依赖
pip install trl transformers accelerate datasets peft
pip install wandb  # 用于日志记录（可选）

# 安装ESPO特定依赖
pip install latex2sympy2_extended math-verify  # 用于MATH任务
```

### 步骤2: 准备预训练模型

在进行RL微调之前，需要先有一个预训练的EdLLM模型：

**选项A: 使用现有预训练模型**
```bash
# 如果已经有训练好的checkpoint，跳过此步骤
# 确保checkpoint在 checkpoints/ 目录下
```

**选项B: 快速训练一个小模型（用于测试）**
```bash
# 训练一个小规模EdLLM模型用于测试
python main.py mode=train \
    model=small \
    data.train=wikitext2 \
    trainer.max_epochs=5 \
    checkpointing.save_dir=checkpoints/edllm_test
```

### 步骤3: 小规模RL测试

使用少量样本测试整个流程：

```bash
# 测试GSM8K RL训练（只用100个样本）
python rl/edllm_rl_train.py \
    rl.pretrained_checkpoint=checkpoints/edllm_test/last.ckpt \
    rl.task=gsm8k \
    rl.num_train_epochs=1 \
    rl.per_device_train_batch_size=2 \
    rl.diffusion_steps=32 \
    rl.output_dir=checkpoints/rl_test \
    +rl.num_train_samples=100
```

**预期结果**：
- 程序能成功启动
- 能够加载数据集和模型
- 能够生成样本
- 能够计算奖励
- Loss/Reward曲线正常更新

### 步骤4: 调试常见问题

#### 问题1: ESPO导入失败
```
ImportError: No module named 'espo'
```

**解决**: 确保ESPO-main在正确的位置：
```bash
# 检查目录结构
ls d:\25年秋\实习\EdLLM-ESPO\ESPO-main\ESPO-main\espo\

# 如果路径不对，修改 rl/rewards.py 和 rl/edllm_espo_trainer.py 中的 ESPO_PATH
```

#### 问题2: 内存不足 (OOM)
```
RuntimeError: CUDA out of memory
```

**解决**: 减小批次大小和diffusion步数：
```bash
python rl/edllm_rl_train.py \
    rl.per_device_train_batch_size=1 \
    rl.generation_batch_size=4 \
    rl.diffusion_steps=16 \
    ...
```

#### 问题3: 数据集加载失败
```
FileNotFoundError: Dataset not found
```

**解决**: GSM8K会自动下载，如果网络问题：
```python
# 手动下载数据集
from datasets import load_dataset
ds = load_dataset("gsm8k", "main", split='train')
ds.save_to_disk("./gsm8k_cache")

# 然后修改 rl/data_utils.py 中的路径
```

### 步骤5: 完整训练

测试成功后，进行完整训练：

```bash
# GSM8K完整训练
python rl/edllm_rl_train.py \
    rl.pretrained_checkpoint=checkpoints/edllm_pretrained.ckpt \
    rl.task=gsm8k \
    rl.num_train_epochs=3 \
    rl.per_device_train_batch_size=4 \
    rl.gradient_accumulation_steps=4 \
    rl.diffusion_steps=64 \
    rl.output_dir=checkpoints/edllm_gsm8k_rl \
    rl.report_to=['wandb']
```

**训练参数说明**：
- `num_train_epochs`: 训练轮数（建议2-3轮）
- `per_device_train_batch_size`: 每GPU批次大小（根据显存调整）
- `diffusion_steps`: 扩散采样步数（越大越慢但质量更好）
- `num_iterations`: GRPO迭代次数（默认4）
- `beta`: KL惩罚系数（建议0.01-0.05）

### 步骤6: 评估微调模型

训练完成后评估效果：

```bash
# 使用EdLLM的评估脚本
python main.py mode=sample_eval \
    eval.checkpoint_path=checkpoints/edllm_gsm8k_rl/final_checkpoint \
    sampling.steps=128 \
    sampling.num_sample_batches=10
```

---

## 📊 监控训练

### WandB监控（推荐）

1. 注册WandB: https://wandb.ai/
2. 登录：
   ```bash
   wandb login
   ```
3. 查看训练曲线：
   - Reward: 应该逐渐上升
   - KL: 应该保持在合理范围（<0.1）
   - Clip ratio: 10-30%为正常

### 手动检查

查看输出日志中的生成样本：
```
Question: Janet's ducks lay 16 eggs per day...
Generated: To solve this problem, we need to...
Extracted Answer: 6
Ground Truth: 6
Reward: 1.0 ✓
```

---

## 🔧 高级选项

### 使用其他任务

```bash
# MATH任务
python rl/edllm_rl_train.py rl.task=math ...

# 代码生成（需要先处理数据集）
python rl/edllm_rl_train.py rl.task=code ...

# Countdown/Sudoku（需要先复制数据集）
cp -r ../ESPO-main/ESPO-main/dataset/ ./
python rl/edllm_rl_train.py rl.task=countdown ...
```

### 调整超参数

参考 `configs/config_rl.yaml` 中的所有可配置项：
- `epsilon_low/high`: PPO裁剪范围
- `beta`: KL正则化强度
- `num_mc`: ELBO蒙特卡洛样本数
- `generation_temperature`: 生成温度

### 使用LoRA微调

为了节省显存，可以只微调LoRA：

```python
# 在 rl/edllm_rl_train.py 中添加PEFT配置
from peft import LoraConfig, get_peft_config

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # 根据模型调整
    lora_dropout=0.05,
    bias="none",
)

# 在创建trainer时传入
trainer = create_edllm_espo_trainer(
    ...,
    peft_config=peft_config
)
```

---

## ❓ 常见问题FAQ

**Q: 训练很慢怎么办？**
A: 
1. 减少`diffusion_steps`（从64降到32）
2. 减少`num_iterations`（从4降到2）
3. 增大`generation_batch_size`（如果显存允许）
4. 使用更少的训练样本先测试

**Q: KL散度一直增大？**
A: 
1. 增大`beta`参数（从0.01到0.05）
2. 减小学习率（从1e-6到5e-7）
3. 检查是否reward设计有问题

**Q: Reward不上升？**
A: 
1. 检查奖励函数是否正确
2. 尝试更大的学习率
3. 检查生成的样本格式是否符合要求

**Q: 如何转换为其他扩散模型？**
A: 目前代码针对EdLLM设计，转换需要：
1. 修改`edllm_espo_trainer.py`中的模型包装
2. 适配该模型的采样和前向传播方法
3. 确保ELBO计算正确

---

## 📝 总结

**你现在应该做的事情（按顺序）**：

1. ✅ **安装依赖** - pip install相关包
2. ✅ **准备预训练模型** - 训练或下载EdLLM checkpoint
3. ✅ **小规模测试** - 100样本快速验证流程
4. ⏳ **调试修复** - 解决测试中的问题
5. ⏳ **完整训练** - GSM8K全量训练
6. ⏳ **评估效果** - 对比RL前后的性能

**估计时间**：
- 依赖安装：10分钟
- 小规模测试：30分钟-1小时
- 完整训练：数小时到一天（取决于硬件）

**需要帮助？** 
遇到任何问题随时问我！
