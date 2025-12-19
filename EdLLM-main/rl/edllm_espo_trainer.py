"""
EdLLM + ESPO Trainer
Integrates EdLLM's diffusion model with ESPO's sequence-level RL training.
"""

import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union, Optional, Any, Callable
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from datasets import Dataset
import numpy as np

# Add ESPO to path
ESPO_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../ESPO-main/ESPO-main'))
if os.path.exists(ESPO_PATH):
    sys.path.insert(0, ESPO_PATH)

try:
    from espo.espo_trainer import ESPOTrainer, forward_process
    from trl.trainer.grpo_config import GRPOConfig
    ESPO_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import ESPO trainer: {e}")
    print("Please ensure ESPO is available in the parent directory.")
    ESPO_AVAILABLE = False
    # Define dummy classes for type hints
    class ESPOTrainer:
        pass
    class GRPOConfig:
        pass


class EdLLMWrapper(nn.Module):
    """
    Wrapper to make EdLLM's Diffusion model compatible with HuggingFace interface.
    """
    def __init__(self, edllm_diffusion_model, mask_token_id):
        super().__init__()
        self.edllm = edllm_diffusion_model
        self.mask_token_id = mask_token_id
        
        # Create a minimal config for compatibility
        class MinimalConfig:
            def __init__(self):
                self.name_or_path = "EdLLM"
                self.vocab_size = edllm_diffusion_model.vocab_size
        
        self.config = MinimalConfig()
    
    def forward(self, input_ids, attention_mask=None, **kwargs):
        """
        Forward pass compatible with HuggingFace models.
        
        For ELBO computation, we use t=0 (fully denoised) logits.
        """
        # Get logits at t=0 (no noise)
        sigma = torch.zeros(input_ids.shape[0], device=input_ids.device)
        logits = self.edllm.forward(input_ids, sigma)
        
        # Create HuggingFace-style output
        from transformers.modeling_outputs import CausalLMOutput
        return CausalLMOutput(logits=logits)
    
    def diffusion_generate(
        self, 
        prompt, 
        attention_mask=None,
        max_new_tokens=128,
        steps=64,
        temperature=0.9,
        **kwargs
    ):
        """
        Generate using EdLLM's diffusion sampling.
        
        Args:
            prompt: Input prompt tokens [batch_size, prompt_len]
            attention_mask: Attention mask (not used in current EdLLM)
            max_new_tokens: Number of tokens to generate
            steps: Number of diffusion steps
            temperature: Sampling temperature
        
        Returns:
            Generated sequences [batch_size, prompt_len + max_new_tokens]
        """
        batch_size = prompt.shape[0]
        prompt_len = prompt.shape[1]
        total_len = prompt_len + max_new_tokens
        
        # Initialize: prompt + masked tokens
        x = torch.full(
            (batch_size, total_len), 
            self.mask_token_id, 
            dtype=torch.long,
            device=prompt.device
        )
        x[:, :prompt_len] = prompt.clone()
        
        # DDPM sampling
        dt = 1.0 / steps
        eps = 1e-5
        timesteps = torch.linspace(1, eps, steps + 1, device=prompt.device)
        
        for i in range(steps):
            t = timesteps[i] * torch.ones(batch_size, 1, device=prompt.device)
            
            # Use EdLLM's DDPM update
            x = self.edllm._ddpm_update(x, t, dt)
        
        # Final denoising
        if hasattr(self.edllm.config.sampling, 'noise_removal') and \
           self.edllm.config.sampling.noise_removal:
            t = timesteps[-1] * torch.ones(batch_size, 1, device=prompt.device)
            sigma = self.edllm.noise(t)[0]
            x = self.edllm.forward(x, sigma).argmax(dim=-1)
        
        return x


class EdLLMESPOTrainer(ESPOTrainer if ESPO_AVAILABLE else object):
    """
    RL Trainer for EdLLM using ESPO's sequence-level optimization.
    
    This trainer:
    1. Wraps EdLLM's diffusion model for HF compatibility
    2. Uses EdLLM's DDPM sampling for generation
    3. Computes ELBO using EdLLM's forward diffusion
    4. Applies PPO updates from ESPO
    """
    
    def __init__(
        self,
        edllm_model,  # EdLLM Diffusion model
        reward_funcs: Union[Callable, list[Callable]],
        args: Optional[GRPOConfig] = None,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Dataset] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        **kwargs
    ):
        if not ESPO_AVAILABLE:
            raise ImportError(
                "ESPO is not available. Please ensure ESPO-main is in the parent directory."
            )
        
        # Store EdLLM model
        self.edllm_model = edllm_model
        
        # Get mask token ID
        mask_token_id = processing_class.mask_token_id if hasattr(processing_class, 'mask_token_id') else edllm_model.mask_index
        
        # Wrap EdLLM model for HF compatibility
        wrapped_model = EdLLMWrapper(edllm_model, mask_token_id)
        
        # Initialize parent ESPO trainer
        super().__init__(
            model=wrapped_model,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            **kwargs
        )
        
        # Override mask token ID
        self.processing_class.mask_token_id = mask_token_id
        self.num_mc = self.args.num_mc
    
    def generate(
        self,
        model,
        attention_mask,
        prompt,
        steps=128,
        gen_length=128,
        temperature=0.9,
        **kwargs
    ):
        """
        Generate using EdLLM's diffusion sampling.
        
        This overrides ESPO's generation method to use EdLLM's DDPM sampler.
        """
        # Use the wrapped model's diffusion generation
        return model.diffusion_generate(
            prompt=prompt,
            attention_mask=attention_mask,
            max_new_tokens=gen_length,
            steps=steps,
            temperature=temperature,
            **kwargs
        )
    
    def get_logits(self, model, batch):
        """
        Get logits from the model.
        
        For EdLLM, we use t=0 logits (fully denoised).
        """
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            output = model(batch)
            logits = output.logits
        
        # EdLLM produces logits for all positions
        # For ESPO compatibility, return as-is
        return logits
    
    def _get_elbo(self, model, input_ids, logits_to_keep, mask_seeds, reduce_var=True):
        """
        Compute ELBO for EdLLM using forward diffusion process.
        
        This is adapted from ESPO's _get_elbo but uses EdLLM's diffusion mechanism.
        
        Args:
            model: EdLLMWrapper model
            input_ids: [num_iterations, batch_size, seq_len]
            logits_to_keep: Length of completion (to compute loss on)
            mask_seeds: Random seeds for mask sampling
            reduce_var: Whether to use coupled samples for variance reduction
        
        Returns:
            ELBO estimates [batch_size, num_iterations]
        """
        num_iterations, batch_size, seq_len = input_ids.size()
        device = input_ids.device
        
        assert len(mask_seeds) == num_iterations, \
            f"Expected {num_iterations} mask seeds, got {len(mask_seeds)}"
        
        prompt_length = seq_len - logits_to_keep
        prompt_index = torch.zeros(seq_len, dtype=torch.bool, device=device)
        prompt_index[:prompt_length] = True
        
        # Apply forward diffusion with different masks
        all_perturbed_seqs = []
        all_expanded_inputs = []
        all_p_masks = []
        
        for iter_idx, mask_seed in enumerate(mask_seeds):
            expanded_input = input_ids[iter_idx]  # [batch_size, seq_len]
            
            # Use ESPO's forward_process to randomly mask tokens
            perturbed_seq, p_mask = forward_process(
                expanded_input,
                prompt_index,
                self.processing_class.mask_token_id,
                seed=mask_seed
            )
            
            all_perturbed_seqs.append(perturbed_seq)
            all_expanded_inputs.append(expanded_input)
            all_p_masks.append(p_mask)
        
        # Concatenate all iterations
        perturbed_seq = torch.cat(all_perturbed_seqs, dim=0)
        expanded_input = torch.cat(all_expanded_inputs, dim=0)
        p_mask = torch.cat(all_p_masks, dim=0)
        
        # Keep only completion tokens for loss
        targets_kept = expanded_input[:, -logits_to_keep:]
        p_mask_kept = p_mask[:, -logits_to_keep:]
        
        # Compute loss
        loss = torch.zeros(
            num_iterations * batch_size, 
            logits_to_keep, 
            device=device, 
            dtype=p_mask.dtype
        )
        mask_index_kept = (perturbed_seq == self.processing_class.mask_token_id)[:, -logits_to_keep:]
        
        # Get model predictions
        logits = self.get_logits(model, perturbed_seq)
        logits_kept = logits[:, -logits_to_keep:]
        
        # Loss for masked tokens
        loss[mask_index_kept] = F.cross_entropy(
            logits_kept[mask_index_kept],
            targets_kept[mask_index_kept],
            reduction='none'
        ) / p_mask_kept[mask_index_kept]
        
        # Variance reduction with coupled samples
        if reduce_var:
            coupled_perturbed_seq = expanded_input.clone()
            coupled_perturbed_seq[:, -logits_to_keep:] = torch.where(
                mask_index_kept,
                coupled_perturbed_seq[:, -logits_to_keep:],
                self.processing_class.mask_token_id
            )
            coupled_logits = self.get_logits(model, coupled_perturbed_seq)
            coupled_logits_kept = coupled_logits[:, -logits_to_keep:]
            
            loss[~mask_index_kept] = F.cross_entropy(
                coupled_logits_kept[~mask_index_kept],
                targets_kept[~mask_index_kept],
                reduction='none'
            ) / (logits_to_keep / (logits_to_keep + 1) - p_mask_kept[~mask_index_kept])
            
            loss /= 2
        
        # Reshape and return negative loss (log prob)
        loss = -loss.view(num_iterations, batch_size, logits_to_keep).permute(1, 0, 2)
        return loss.sum(dim=-1)  # [batch_size, num_iterations]


def create_edllm_espo_trainer(
    edllm_model,
    config,
    tokenizer,
    train_dataset,
    reward_funcs
):
    """
    Factory function to create EdLLMESPOTrainer.
    
    Args:
        edllm_model: Pretrained EdLLM Diffusion model
        config: Hydra config with rl settings
        tokenizer: Tokenizer
        train_dataset: Training dataset
        reward_funcs: List of reward functions
    
    Returns:
        EdLLMESPOTrainer instance
    """
    # Create GRPO config
    rl_config = config.rl
    
    grpo_args = GRPOConfig(
        output_dir=rl_config.output_dir,
        num_train_epochs=rl_config.num_train_epochs,
        per_device_train_batch_size=rl_config.per_device_train_batch_size,
        gradient_accumulation_steps=rl_config.gradient_accumulation_steps,
        learning_rate=rl_config.learning_rate,
        max_grad_norm=rl_config.max_grad_norm,
        
        # GRPO/ESPO specific
        num_iterations=rl_config.num_iterations,
        num_mc=rl_config.num_mc,
        num_generations=rl_config.num_generations,
        
        # Generation
        diffusion_steps=rl_config.diffusion_steps,
        generation_temperature=rl_config.generation_temperature,
        generation_batch_size=rl_config.generation_batch_size,
        max_prompt_length=rl_config.max_prompt_length,
        max_completion_length=rl_config.max_completion_length,
        
        # PPO
        epsilon_low=rl_config.epsilon_low,
        epsilon_high=rl_config.epsilon_high,
        beta=rl_config.beta,
        
        # Logging
        logging_steps=rl_config.logging_steps,
        save_steps=rl_config.save_steps,
        report_to=rl_config.report_to,
        run_name=rl_config.run_name,
        log_completions=rl_config.log_completions,
        
        # Other
        fp16=False,  # EdLLM uses mixed precision internally
        bf16=True,
    )
    
    # Create trainer
    trainer = EdLLMESPOTrainer(
        edllm_model=edllm_model,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )
    
    return trainer
