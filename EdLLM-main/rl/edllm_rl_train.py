"""
RL Training Script for EdLLM + ESPO
Main entry point for RL training.
"""

import os
import sys
import hydra
import logging
from omegaconf import DictConfig, OmegaConf
import torch

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dataloader
import diffusion
import utils
from rl.data_utils import get_rl_dataloaders
from rl.rewards import get_reward_funcs
from rl.edllm_espo_trainer import create_edllm_espo_trainer


logger = logging.getLogger(__name__)


def rl_train(config: DictConfig):
    """
    RL training main function.
    
    Args:
        config: Hydra config with rl settings
    """
    logger.info("=" * 80)
    logger.info("Starting RL Training for EdLLM + ESPO")
    logger.info("=" * 80)
    
    # 1. Load tokenizer
    logger.info("Loading tokenizer...")
    tokenizer = dataloader.get_tokenizer(config)
    
    # 2. Load pretrained EdLLM model
    logger.info(f"Loading pretrained EdLLM from: {config.rl.pretrained_checkpoint}")
    
    if not utils.fsspec_exists(config.rl.pretrained_checkpoint):
        raise FileNotFoundError(
            f"Pretrained checkpoint not found: {config.rl.pretrained_checkpoint}\n"
            f"Please train EdLLM first using: python main.py mode=train"
        )
    
    edllm_model = diffusion.Diffusion.load_from_checkpoint(
        config.rl.pretrained_checkpoint,
        config=config,
        tokenizer=tokenizer,
        map_location='cpu'  # Load to CPU first
    )
    
    # Move to GPU
    if torch.cuda.is_available():
        edllm_model = edllm_model.cuda()
        logger.info(f"Moved model to GPU")
    
    # Set to training mode
    edllm_model.train()
    
    # 3. Load RL datasets
    logger.info(f"Loading RL dataset for task: {config.rl.task}")
    train_dataset, eval_dataset = get_rl_dataloaders(config, tokenizer)
    logger.info(f"Train dataset size: {len(train_dataset)}")
    if eval_dataset:
        logger.info(f"Eval dataset size: {len(eval_dataset)}")
    
    # 4. Get reward functions
    logger.info("Loading reward functions...")
    reward_funcs = get_reward_funcs(config.rl.task)
    logger.info(f"Loaded {len(reward_funcs)} reward function(s)")
    
    # 5. Create RL trainer
    logger.info("Creating EdLLM-ESPO trainer...")
    trainer = create_edllm_espo_trainer(
        edllm_model=edllm_model,
        config=config,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        reward_funcs=reward_funcs
    )
    
    # 6. Start training
    logger.info("=" * 80)
    logger.info("Starting RL training...")
    logger.info(f"Task: {config.rl.task}")
    logger.info(f"Output directory: {config.rl.output_dir}")
    logger.info(f"Num epochs: {config.rl.num_train_epochs}")
    logger.info(f"Batch size: {config.rl.per_device_train_batch_size}")
    logger.info(f"Diffusion steps: {config.rl.diffusion_steps}")
    logger.info("=" * 80)
    
    try:
        train_result = trainer.train()
        
        # 7. Save final model
        logger.info("Saving final model...")
        trainer.save_model(config.rl.output_dir)
        
        # Save metrics
        metrics = train_result.metrics
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        
        logger.info("=" * 80)
        logger.info("RL Training completed successfully!")
        logger.info(f"Model saved to: {config.rl.output_dir}")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise


@hydra.main(version_base=None, config_path='../configs', config_name='config_rl')
def main(config: DictConfig):
    """
    Main entry point.
    """
    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    
    # Print config
    logger.info("Configuration:")
    logger.info(OmegaConf.to_yaml(config))
    
    # Set seed
    if hasattr(config, 'seed'):
        import lightning as L
        L.seed_everything(config.seed)
        logger.info(f"Set random seed to: {config.seed}")
    
    # Run RL training
    rl_train(config)


if __name__ == '__main__':
    main()
