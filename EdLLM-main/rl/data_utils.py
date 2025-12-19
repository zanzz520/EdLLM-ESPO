"""
Data loading utilities for RL training.
"""

from datasets import load_dataset, Dataset
from typing import Optional
import re


def extract_gsm8k_answer(answer_text: str) -> str:
    """Extract numerical answer from GSM8K answer text"""
    # GSM8K answers are in format "...step by step... #### 42"
    if "####" in answer_text:
        return answer_text.split("####")[1].strip()
    # Fallback: extract last number
    numbers = re.findall(r"\-?[0-9,]+", answer_text)
    if numbers:
        return numbers[-1].replace(",", "")
    return ""


def get_rl_dataset(
    dataset_name: str, 
    split: str = 'train',
    num_samples: Optional[int] = None
) -> Dataset:
    """
    Load and format RL training datasets.
    
    Args:
        dataset_name: Name of the task (gsm8k, math, code, etc.)
        split: Dataset split ('train', 'test', 'validation')
        num_samples: If specified, only load this many samples (for testing)
    
    Returns:
        HuggingFace Dataset with columns appropriate for RL training
    """
    
    if dataset_name == 'gsm8k':
        # Load GSM8K dataset
        ds = load_dataset("gsm8k", "main", split=split)
        
        # Format for RL
        def format_gsm8k(example):
            return {
                'prompt': [{"role": "user", "content": example['question']}],
                'answer': extract_gsm8k_answer(example['answer']),
            }
        
        ds = ds.map(format_gsm8k)
        
    elif dataset_name == 'math':
        # Load MATH dataset (Hendrycks)
        ds = load_dataset("hendrycks/math", split=split)
        
        def format_math(example):
            return {
                'prompt': [{"role": "user", "content": example['problem']}],
                'answer': example['solution'],
            }
        
        ds = ds.map(format_math)
        
    elif dataset_name == 'code':
        # Load AceCode or similar
        # Note: You may need to process the dataset first
        raise NotImplementedError(
            "Code dataset loading not implemented yet. "
            "Please process AceCode manually as described in ESPO README."
        )
        
    elif dataset_name == 'countdown':
        # Load from local file (ESPO provides these)
        try:
            ds = load_dataset(
                'json',
                data_files=f'dataset/countdown/{split}.jsonl',
                split='train'
            )
        except Exception as e:
            raise FileNotFoundError(
                f"Countdown dataset not found. "
                f"Please copy from ESPO-main/dataset/countdown/. Error: {e}"
            )
            
    elif dataset_name == 'sudoku':
        # Load from local file
        try:
            ds = load_dataset(
                'json',
                data_files=f'dataset/sudoku/{split}.jsonl',
                split='train'
            )
        except Exception as e:
            raise FileNotFoundError(
                f"Sudoku dataset not found. "
                f"Please copy from ESPO-main/dataset/sudoku/. Error: {e}"
            )
    else:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Supported: gsm8k, math, code, countdown, sudoku"
        )
    
    # Limit number of samples if specified (useful for testing)
    if num_samples is not None:
        ds = ds.select(range(min(num_samples, len(ds))))
    
    return ds


def get_rl_dataloaders(config, tokenizer):
    """
    Create dataloaders for RL training (if needed).
    
    For ESPO-style training, datasets are usually passed directly to the trainer
    rather than converting to PyTorch DataLoaders.
    """
    task = config.rl.task
    
    # Load train dataset
    train_ds = get_rl_dataset(
        dataset_name=task,
        split='train',
        num_samples=getattr(config.rl, 'num_train_samples', None)
    )
    
    # Load eval dataset (optional)
    eval_ds = None
    if hasattr(config.rl, 'do_eval') and config.rl.do_eval:
        try:
            eval_ds = get_rl_dataset(
                dataset_name=task,
                split='test',
                num_samples=getattr(config.rl, 'num_eval_samples', None)
            )
        except:
            print("Warning: Could not load eval dataset")
    
    return train_ds, eval_ds
