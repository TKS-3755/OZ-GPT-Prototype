import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from core.layers import OZ_HierarchicalSSM, OZ_LatentCompressionAttention, OZ_ManifoldLinear

class SwiGLU_ManifoldMLP(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        hidden_dim = int(8 * d_model / 3)
        self.w1 = OZ_ManifoldLinear(d_model, hidden_dim)
        self.w3 = OZ_ManifoldLinear(d_model, hidden_dim)
        self.w2 = OZ_ManifoldLinear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x))

class OZ_Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.chunk_size = cfg.get('chunk_size', 4096)
        
        self.ln1 = nn.RMSNorm(cfg['d_model'], eps=1e-6)
        self.ssm = OZ_HierarchicalSSM(cfg['d_model'], cfg['d_state'], cfg['segment_size'])
        self.ln2 = nn.RMSNorm(cfg['d_model'], eps=1e-6)
        self.lca = OZ_LatentCompressionAttention(cfg['d_model'], cfg['n_head'], cfg['compression_ratio'])
        self.ln3 = nn.RMSNorm(cfg['d_model'], eps=1e-6)
        self.mlp = SwiGLU_ManifoldMLP(cfg['d_model'])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def _compute(h: torch.Tensor) -> torch.Tensor:
            h = h + self.ssm(self.ln1(h))
            h = h + self.lca(self.ln2(h))
            
            ln3_h = self.ln3(h)
            B, T, C = ln3_h.shape
            
            pad_len = (self.chunk_size - T % self.chunk_size) % self.chunk_size
            if pad_len > 0:
                ln3_h = torch.nn.functional.pad(ln3_h, (0, 0, 0, pad_len))
            
            ln3_h = ln3_h.view(-1, self.chunk_size, C)
            mlp_out = self.mlp(ln3_h).view(B, -1, C)
            
            if pad_len > 0:
                mlp_out = mlp_out[:, :T, :]
                
            return h + mlp_out

        if self.training:
            return checkpoint(_compute, x, use_reentrant=False)
        return _compute(x)

class OZ_Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg['vocab_size'], cfg['d_model'])
        self.blocks = nn.ModuleList([OZ_Block(cfg) for _ in range(cfg['n_layer'])])
        self.ln_f = nn.RMSNorm(cfg['d_model'], eps=1e-6)
        self.head = nn.Linear(cfg['d_model'], cfg['vocab_size'], bias=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        x = self.embedding(idx)
        
        # Prevent silent autograd failure during checkpointing
        if self.training and not x.requires_grad:
            x.requires_grad_(True)
            
        for block in self.blocks:
            x = block(x)

        if targets is None:
            # Inference mode: calculate only last logit
            logits = self.head(self.ln_f(x[:, -1:, :]))
            return logits, None
            
        # Memory-Efficient Chunked Cross-Entropy with Z-Loss (MECCE with Z-Loss)
        loss = 0.0
        chunk_size = 4096 
        T = x.size(1)
        
        for i in range(0, T, chunk_size):
            x_chunk = x[:, i:i+chunk_size, :]
            targets_chunk = targets[:, i:i+chunk_size]
            logits_chunk = self.head(self.ln_f(x_chunk))
            
            ce_loss = torch.nn.functional.cross_entropy(
                logits_chunk.view(-1, self.cfg['vocab_size']), 
                targets_chunk.view(-1)
            )
            
            lse = torch.logsumexp(logits_chunk, dim=-1)
            z_loss = 1e-4 * (lse ** 2).mean()
            
            chunk_weight = x_chunk.size(1) / T
            loss += (ce_loss + z_loss) * chunk_weight
            
        return None, loss