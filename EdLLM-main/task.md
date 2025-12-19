# EdLLM + ESPO 整合实施任务

## 阶段1: 创建基础文件结构 ✅
- [x] 创建 `rl/` 目录
- [x] 创建 `rl/__init__.py`
- [x] 创建 `configs/config_rl.yaml`
- [x] 创建 `rl/rewards.py` (复用ESPO)
- [x] 创建 `rl/data_utils.py`

## 阶段2: 实现核心组件 ✅
- [x] 实现 `rl/edllm_espo_trainer.py`
- [x] 修改 `diffusion.py` 添加ELBO方法
- [x] 实现 `rl/edllm_rl_train.py`
- [x] 修改 `main.py` 添加rl_train模式

## 阶段3: 测试验证 (待进行)
- [ ] 安装依赖
- [ ] 小规模试运行
- [ ] 调试和修复

## 阶段4: 完整训练 (待进行)
- [ ] GSM8K完整训练
- [ ] 评估和优化
