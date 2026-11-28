import os
import yaml
import torch
import argparse
from torch.utils.data import DataLoader

from core.model import OZ_Model
from data.loader import ExtremeContextDataset
from data.tokenizer import OZ_BPETokenizer
from utils.trainer import OZ_Trainer
from utils.checkpoint import OZ_CheckpointManager

def parse_operational_parameters():
    parser = argparse.ArgumentParser(description="Omni-Z Training Orchestrator")
    parser.add_argument("--config", type=str, default="configs/default.yml", help="Path to system blueprint.")
    parser.add_argument("--data", type=str, default="input.bin", help="Source corpus for training.")
    parser.add_argument("--tokenizer_path", type=str, default="configs/bpe_state.json", help="BPE state persistence path.")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest manifold checkpoint.")
    return parser.parse_args()

def synchronize_tokenizer(args, config):
    tokenizer = OZ_BPETokenizer(vocab_size=config['model_specification']['vocab_size'])
    if os.path.exists(args.tokenizer_path):
        tokenizer.load(args.tokenizer_path)
    else:
        print("BPE State not detected. Initiating Vocabulary Synthesis...")
        tokenizer.train(args.data, target_vocab_size=config['model_specification']['vocab_size'])
        tokenizer.save(args.tokenizer_path)
    config['model_specification']['vocab_size'] = tokenizer.vocab_size
    return tokenizer

def run_operational_cycle():
    args = parse_operational_parameters()
    
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Configuration file {args.config} missing.")
        
    with open(args.config, "r") as f:
        full_config = yaml.safe_load(f)
    
    m_cfg = full_config['model_specification']
    t_cfg = full_config['training_specification']
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"System: OZ Engine | Device: {device} | Mode: ECS (Extreme Context Sequence)")

    tokenizer = synchronize_tokenizer(args, full_config)
    model = OZ_Model(m_cfg).to(device)
    
    trainer = OZ_Trainer(model, m_cfg, t_cfg, device)
    ckpt_manager = OZ_CheckpointManager(checkpoint_dir="checkpoints")

    start_step = 0
    if args.resume:
        start_step = ckpt_manager.load_latest(model, trainer.optimizer)
        print(f"Resuming from step {start_step}. Manifold alignment synchronized.")

    dataset = ExtremeContextDataset(args.data, m_cfg['block_size'])
    loader = DataLoader(
        dataset, 
        batch_size=t_cfg['batch_size'], 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True
    )

    print("Initiating ECS Training Sequence...")
    model.train()
    
    current_step = start_step
    try:
        for epoch in range(100): 
            for i, (x, y) in enumerate(loader):
                loss = trainer.train_step(x, y, i + 1)
                
                if (i + 1) % t_cfg.get('accumulation_steps', 1) == 0:
                    current_step += 1
                    if current_step % 10 == 0:
                        print(f"Step: {current_step} | Loss: {loss:.4f} | Tokens: {current_step * m_cfg['block_size'] * t_cfg['batch_size']}")

                    if current_step % 500 == 0:
                        ckpt_manager.save(model, trainer.optimizer, current_step, loss, full_config)
    
    except KeyboardInterrupt:
        print("\nManual intervention detected. Archiving current manifold state...")
        ckpt_manager.save(model, trainer.optimizer, current_step, 0.0, full_config)
        print("System hibernated.")

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run_operational_cycle()