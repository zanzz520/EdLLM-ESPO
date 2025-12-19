"""
Reward functions for RL training.
Adapted from ESPO: https://github.com/GSAI-ML/ESPO
"""

import re
from typing import Callable, List
import sys
import os

# Add ESPO path to import rewards
ESPO_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__), 
    '../../ESPO-main/ESPO-main'
))

if os.path.exists(ESPO_PATH):
    sys.path.insert(0, ESPO_PATH)
    try:
        from espo.rewards import (
            correctness_reward_func_gsm8k,
            correctness_reward_func_math,
            code_reward,
            reward_func_countdown,
            reward_func_sudoku,
            get_code_format_reward
        )
        ESPO_AVAILABLE = True
    except ImportError as e:
        print(f"Warning: Could not import ESPO rewards: {e}")
        ESPO_AVAILABLE = False
else:
    ESPO_AVAILABLE = False
    print(f"Warning: ESPO path not found at {ESPO_PATH}")


# Fallback implementations if ESPO is not available
def extract_answer(text: str) -> str:
    """Extract answer from text (supports multiple formats)"""
    # CoT format: "The answer is 42"
    match_cot = re.search(r"The answer is (\-?[0-9\.,]+).", text)
    if match_cot:
        return match_cot.group(1).strip()
    
    # GSM8K format: "#### 42"
    match_hash = re.search(r"#### (\-?[0-9\.,]+)", text)
    if match_hash:
        return match_hash.group(1).strip()
    
    # Fallback: last number
    fallback_match = re.findall(r"(\-?[0-9]+)", text)
    if fallback_match:
        return fallback_match[-1].strip()
    
    return ""


def fallback_correctness_reward_func_gsm8k(
    prompts, completions, answer, **kwargs
) -> List[float]:
    """Fallback implementation of GSM8K reward"""
    responses = [c[0]["content"] if isinstance(c, list) else c 
                 for c in completions]
    extracted = [extract_answer(r) for r in responses]
    return [1.0 if e == a else 0.0 for e, a in zip(extracted, answer)]


def get_reward_funcs(task_name: str) -> List[Callable]:
    """
    Get reward functions for a specific task.
    
    Args:
        task_name: Task name (gsm8k, math, code, countdown, sudoku)
    
    Returns:
        List of reward functions
    """
    if ESPO_AVAILABLE:
        # Use ESPO's reward functions
        REWARD_FUNCS_REGISTRY = {
            "gsm8k": [correctness_reward_func_gsm8k],
            "math": [correctness_reward_func_math],
            "code": [
                get_code_format_reward(language='python'),
                lambda completions, **kwargs: code_reward(
                    completions, 
                    num_parallel=2, 
                    provider_type='local',
                    **kwargs
                )
            ],
            "countdown": [reward_func_countdown],
            "sudoku": [reward_func_sudoku],
        }
    else:
        # Use fallback implementations
        print("Using fallback reward functions")
        REWARD_FUNCS_REGISTRY = {
            "gsm8k": [fallback_correctness_reward_func_gsm8k],
            "math": [fallback_correctness_reward_func_gsm8k],  # Simplified
            "code": [],  # Not supported in fallback
            "countdown": [],
            "sudoku": [],
        }
    
    reward_funcs = REWARD_FUNCS_REGISTRY.get(task_name, [])
    
    if not reward_funcs:
        raise ValueError(
            f"No reward functions found for task '{task_name}'. "
            f"Available tasks: {list(REWARD_FUNCS_REGISTRY.keys())}"
        )
    
    return reward_funcs
