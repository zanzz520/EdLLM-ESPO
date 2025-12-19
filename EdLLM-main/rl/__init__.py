"""
RL training module for EdLLM + ESPO integration.

This module provides reinforcement learning capabilities for EdLLM,
enabling task-specific fine-tuning using ESPO's sequence-level policy optimization.
"""

from .edllm_espo_trainer import EdLLMESPOTrainer
from .data_utils import get_rl_dataset
from .rewards import get_reward_funcs

__all__ = [
    'EdLLMESPOTrainer',
    'get_rl_dataset',
    'get_reward_funcs',
]
