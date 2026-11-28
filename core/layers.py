import torch
import torch.nn as nn
import torch.nn.utils.parametrizations as P
from core.math import parallel_associative_scan_exact, log_space_discretization
from typing import Tuple

class OZ_ManifoldLinear(nn.Module):
    """
    Uses PyTorch Native Orthogonal Parametrization (Cayley map).
    Replaces the slow, manual Bjorck orthogonalization.
    """
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.layer = nn.Linear(in_features, out_features, bias=False)
        P.orthogonal(self.layer, "weight")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)

class OZ_LatentCompressionAttention(nn.Module):
    """
    Learnable Strided Compression (LSC) Attention for extreme context retrieval.
    """
    def __init__(self, d_model: int, n_head: int, compression_ratio: int = 64):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.ratio = compression_ratio
        
        # Separated projections to prevent computing useless Queries for memory tokens
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.o_proj = OZ_ManifoldLinear(d_model, d_model)
        
        self.compressor = nn.Conv1d(
            in_channels=d_model, 
            out_channels=d_model, 
            kernel_size=compression_ratio, 
            stride=compression_ratio,
            groups=8
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        x_transposed = x.transpose(1, 2)
        mem_tokens = self.compressor(x_transposed).transpose(1, 2)
        T_mem = mem_tokens.size(1)
        
        m_k, m_v = self.kv_proj(mem_tokens).chunk(2, dim=-1)
        m_k = m_k.view(B, T_mem, self.n_head, self.head_dim).transpose(1, 2)
        m_v = m_v.view(B, T_mem, self.n_head, self.head_dim).transpose(1, 2)

        # Custom Strided Causal Mask
        q_idx = torch.arange(T, device=x.device).unsqueeze(1)
        k_idx = torch.arange(T_mem, device=x.device).unsqueeze(0) * self.ratio
        attn_mask = (q_idx >= k_idx).unsqueeze(0).unsqueeze(0)

        out = torch.nn.functional.scaled_dot_product_attention(
            q, m_k, m_v, attn_mask=attn_mask, dropout_p=0.0
        )
        out = out.transpose(1, 2).contiguous().reshape(B, T, C)
        return self.o_proj(out)

class OZ_HierarchicalSSM(nn.Module):
    """
    Exact Inter-Segment Propagation (EISP) State Space Model.
    """
    def __init__(self, d_model: int, d_state: int, segment_size: int = 2048):
        super().__init__()
        self.d_state = d_state
        self.segment_size = segment_size
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()))
        self.dt_proj = nn.Linear(d_model, d_state)
        self.in_proj = nn.Linear(d_model, d_state)
        self.out_proj = OZ_ManifoldLinear(d_state, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        dt = torch.nn.functional.softplus(self.dt_proj(x))
        B_vals = self.in_proj(x)
        
        A_bar, B_bar = log_space_discretization(self.A_log, dt, B_vals)
        
        num_segs = T // self.segment_size
        if num_segs == 0: num_segs = 1 # Fallback for short sequences
        
        A_seg = A_bar.view(B, num_segs, -1, self.d_state)
        B_seg = B_bar.view(B, num_segs, -1, self.d_state)
        
        A_local_cum, h_local = parallel_associative_scan_exact(
            A_seg.view(-1, A_seg.size(2), self.d_state), 
            B_seg.view(-1, B_seg.size(2), self.d_state)
        )
        A_local_cum = A_local_cum.view(B, num_segs, -1, self.d_state)
        h_local = h_local.view(B, num_segs, -1, self.d_state)
        
        if num_segs > 1:
            seg_finals_A = A_local_cum[:, :, -1, :]
            seg_finals_B = h_local[:, :, -1, :]
            
            _, global_carry = parallel_associative_scan_exact(seg_finals_A, seg_finals_B)
            
            global_carry_shifted = torch.cat([torch.zeros_like(global_carry[:, :1, :]), global_carry[:, :-1, :]], dim=1)
            carry_broadcast = global_carry_shifted.unsqueeze(2)
            h_final = h_local + (A_local_cum * carry_broadcast)
        else:
            h_final = h_local
            
        return self.out_proj(h_final.view(B, T, self.d_state))

    def step(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """O(1) Recurrent step for lightning-fast generation."""
        dt = torch.nn.functional.softplus(self.dt_proj(x_t))
        B_val = self.in_proj(x_t)
        
        A = -torch.exp(self.A_log)
        A_bar = torch.exp(A * dt)
        B_bar = ((A_bar - 1.0) / A) * B_val
        
        h_t = A_bar * h_prev + B_bar
        return self.out_proj(h_t), h_t