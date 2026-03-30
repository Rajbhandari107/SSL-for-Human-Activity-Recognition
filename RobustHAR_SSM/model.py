"""
RobustHAR-SSM: Redesigned Architecture
========================================
Key features:
  1. Physics-Guided Cross-Modal Interaction (Cross Product)
  2. Dynamics-Guided Spectral Fusion (gated FFT instead of additive)
  3. Attention Pooling (learned query attends over patch tokens)
  4. Stochastic Depth in BiSSM blocks
  5. Embedding dim 192 (increased capacity, still < 1.5M params)
  6. Dual-mode: 'pretrain' (masked reconstruction) / 'classify' (supervised)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from masking import MultiScaleMasking, DynamicsGuidedMasking


# ======================== Utility Modules ========================

class EmaGravityRemoval(nn.Module):
    """Separates gravity and dynamic acceleration using Exponential Moving Average."""
    def __init__(self, alpha=0.0377):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        """x: [B, T, C] where 0:3 is Accel, 3:6 is Gyro"""
        a_t = x[:, :, 0:3]
        g_t = []
        curr_g = a_t[:, 0, :]
        g_t.append(curr_g)
        for t in range(1, a_t.shape[1]):
            curr_g = self.alpha * a_t[:, t, :] + (1 - self.alpha) * curr_g
            g_t.append(curr_g)
        g_t = torch.stack(g_t, dim=1)
        a_dyn = a_t - g_t
        return torch.cat([a_dyn, x[:, :, 3:]], dim=2)


# ======================== Utility Modules ========================

class DropPath(nn.Module):
    """Stochastic depth — drops entire residual branch with probability p."""
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.rand(shape, dtype=x.dtype, device=x.device) < keep_prob
        return x * mask / keep_prob


class RevIN(nn.Module):
    """Reversible Instance Normalization to stabilize sensor distributions."""
    def __init__(self, num_features: int, eps=1e-5, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(self.num_features))
            self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def forward(self, x, mode='norm'):
        """x: [B, T, C]"""
        if mode == 'norm':
            self.mean = torch.mean(x, dim=1, keepdim=True).detach()
            self.stdev = torch.sqrt(
                torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
            ).detach()
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        elif mode == 'denorm':
            if self.affine:
                x = (x - self.affine_bias) / self.affine_weight
            x = x * self.stdev + self.mean
            return x
        else:
            raise NotImplementedError


# ======================== Gated Spectral Fusion ========================

class DynamicsGuidedSpectralFusion(nn.Module):
    """
    Gated spectral fusion: fused = token * sigmoid(spectral_gate)
    Allows selective emphasis of periodic motion patterns.
    """
    def __init__(self, num_channels=6, seq_length=128, d_model=192):
        super().__init__()
        self.freq_bins = seq_length // 2 + 1
        self.d_model = d_model
        self.freq_proj = nn.Linear(self.freq_bins, d_model)
        self.gate_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x_input, patch_tokens, num_patches_per_channel):
        """
        x_input: [B, T, C] — input signal
        patch_tokens: [B, total_patches, D] — embedded patch tokens
        num_patches_per_channel: int
        """
        B, T, C = x_input.shape

        x_fft = torch.fft.rfft(x_input, dim=1)
        x_mag = torch.abs(x_fft).transpose(1, 2)  # [B, C, freq_bins]
        spectral_feats = self.freq_proj(x_mag)  # [B, C, D]

        spectral_feats = spectral_feats.unsqueeze(2).expand(
            -1, -1, num_patches_per_channel, -1
        ).contiguous().view(B, -1, self.d_model)

        gate = self.gate_proj(spectral_feats)
        return self.norm(patch_tokens * gate)


# ======================== Attention Pooling ========================

class AttentionPooling(nn.Module):
    """Learned attention pooling: query vector attends over all tokens."""
    def __init__(self, d_model):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model))
        self.attn_proj = nn.Linear(d_model, d_model)
        self.scale = math.sqrt(d_model)

    def forward(self, tokens):
        """tokens: [B, N, D] -> [B, D]"""
        B = tokens.shape[0]
        q = self.query.expand(B, -1, -1)
        k = self.attn_proj(tokens)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / self.scale, dim=-1)
        return torch.matmul(attn, tokens).squeeze(1)


# ======================== BiSSM Blocks ========================

class BiSSMBranch(nn.Module):
    """Approximates Mamba sequence modeling with Conv1D + GLU gating."""
    def __init__(self, d_model=192, d_conv=4, expand=1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.conv1d = nn.Conv1d(
            in_channels=d_model, out_channels=d_model,
            kernel_size=d_conv, padding=d_conv - 1, groups=d_model
        )
        self.act = nn.SiLU()
        self.proj = nn.Linear(d_model, d_model * expand * 2)
        self.out_proj = nn.Linear(d_model * expand, d_model)

    def forward(self, x):
        x_norm = self.norm(x)
        x_conv = self.conv1d(x_norm.transpose(1, 2))
        x_conv = x_conv[:, :, :x.shape[1]].transpose(1, 2)
        x_act = self.act(x_conv)
        x_proj = self.proj(x_act)
        x_inner, gate = x_proj.chunk(2, dim=-1)
        return self.out_proj(x_inner * self.act(gate))


class BiSSMBlock(nn.Module):
    """Bidirectional State Space Block with stochastic depth."""
    def __init__(self, d_model=192, d_conv=4, expand=1, drop_path=0.0):
        super().__init__()
        self.fwd_branch = BiSSMBranch(d_model, d_conv, expand)
        self.bwd_branch = BiSSMBranch(d_model, d_conv, expand)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        residual = x
        out_fwd = self.fwd_branch(x)
        out_bwd = torch.flip(self.bwd_branch(torch.flip(x, dims=[1])), dims=[1])
        return self.drop_path(out_fwd + out_bwd) + residual


# ======================== Main Model ========================

class RobustHARSSM(nn.Module):
    """
    RobustHAR-SSM: Enhanced architecture for wearable HAR.

    Modes:
      - 'pretrain': Returns (recon_patches, target_patches, mask_patches)
      - 'classify': Returns logits [B, num_classes]
    """
    def __init__(self,
                 seq_length=128,
                 input_channels=6,
                 num_classes=5,
                 patch_size=16,
                 patch_stride=8,
                 embedding_dim=192,
                 num_ssm_layers=4,
                 d_conv=4,
                 expand=1,
                 drop_path_rate=0.1,
                 segment_mask_prob=0.3,
                 channel_mask_prob=0.2,
                 sensor_mask_prob=0.1,
                 use_spectral_fusion=True,
                 use_cross_product=True):
        super().__init__()

        self.seq_length = seq_length
        self.input_channels = input_channels
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.embedding_dim = embedding_dim
        self.use_spectral_fusion = use_spectral_fusion
        self.use_cross_product = use_cross_product

        # Derived shapes
        self.derived_channels = input_channels + 3 if use_cross_product else input_channels
        self.num_patches_per_channel = ((seq_length - patch_size) // patch_stride) + 1
        self.total_patches = self.num_patches_per_channel * self.derived_channels

        # 1. Gravity Removal
        self.gravity_removal = EmaGravityRemoval(alpha=0.0377)

        # 2. Masking
        self.masking = DynamicsGuidedMasking(base_mask_ratio=segment_mask_prob)

        # 2. Normalization
        self.revin = RevIN(num_features=self.derived_channels)

        # 3. Patch Embedding
        self.patch_proj = nn.Linear(patch_size, embedding_dim)

        # 4. Spectral Fusion
        if self.use_spectral_fusion:
            self.spectral_fusion = DynamicsGuidedSpectralFusion(
                num_channels=self.derived_channels, seq_length=seq_length, d_model=embedding_dim
            )

        # 5. CLS Token + Positional Embedding
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim) * 0.02)
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.total_patches + 1, embedding_dim) * 0.02
        )

        # 6. BiSSM Blocks with stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_ssm_layers)]
        self.ssm_layers = nn.ModuleList([
            BiSSMBlock(d_model=embedding_dim, d_conv=d_conv, expand=expand, drop_path=dpr[i])
            for i in range(num_ssm_layers)
        ])
        self.norm_f = nn.LayerNorm(embedding_dim)

        # 7. Attention Pooling
        self.attn_pool = AttentionPooling(embedding_dim)

        # 8. Classification Head
        self.cls_head = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(embedding_dim, num_classes)
        )

        # 9. Reconstruction Decoder (for pretraining)
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, patch_size)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _unfold_to_patches(self, x):
        """x: [B, 128, C] -> [B, total_patches, patch_size]"""
        B = x.shape[0]
        x_t = x.transpose(1, 2)
        if x_t.dtype == torch.bool:
            x_t = x_t.float()
            patches = x_t.unfold(dimension=-1, size=self.patch_size, step=self.patch_stride)
            patches = patches > 0.5
        else:
            patches = x_t.unfold(dimension=-1, size=self.patch_size, step=self.patch_stride)
        return patches.contiguous().view(B, -1, self.patch_size)

    def _compute_cross_product(self, raw_input):
        """Compute cross product of Accel (0:3) and Gyro (3:6)."""
        a = raw_input[:, :, 0:3]
        g = raw_input[:, :, 3:6]
        cx = a[:, :, 1] * g[:, :, 2] - a[:, :, 2] * g[:, :, 1]
        cy = a[:, :, 2] * g[:, :, 0] - a[:, :, 0] * g[:, :, 2]
        cz = a[:, :, 0] * g[:, :, 1] - a[:, :, 1] * g[:, :, 0]
        c = torch.stack([cx, cy, cz], dim=2)
        return torch.cat([raw_input, c], dim=2)

    def _encode(self, x_input, apply_mask=False):
        """Shared encoder path."""
        B = x_input.shape[0]

        # 1. Gravity Removal
        x_processed = self.gravity_removal(x_input)
        
        # 2. Base input features calculation
        if self.use_cross_product:
            x_unmasked = self._compute_cross_product(x_processed)
        else:
            x_unmasked = x_processed

        # 3. Masking
        if apply_mask:
            masked_raw, mask_raw = self.masking(x_processed)
            if self.use_cross_product:
                masked_x = self._compute_cross_product(masked_raw)
                
                # Derive mask for cross product channels (union of A and G masks)
                mask_a = mask_raw[:, :, 0:3]
                mask_g = mask_raw[:, :, 3:6]
                mask_c = mask_a | mask_g
                mask = torch.cat([mask_raw, mask_c], dim=2)
            else:
                masked_x = masked_raw
                mask = mask_raw
        else:
            masked_x = x_unmasked
            mask = torch.zeros_like(x_unmasked, dtype=torch.bool)

        # 4. RevIN Normalization
        with torch.no_grad():
            x_norm_target = self.revin(x_unmasked, mode='norm')
            
        x_norm_encoded = self.revin(masked_x, mode='norm')

        # 4. Patch Embedding
        patches = self._unfold_to_patches(x_norm_encoded)
        x_embed = self.patch_proj(patches)

        # 5. Spectral Fusion
        if self.use_spectral_fusion:
            x_embed = self.spectral_fusion(x_norm_encoded, x_embed, self.num_patches_per_channel)

        # 6. Global tokens & Sequence Processing
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_tokens = torch.cat([cls_tokens, x_embed], dim=1)
        x_tokens = x_tokens + self.pos_embed

        for layer in self.ssm_layers:
            x_tokens = layer(x_tokens)

        x_tokens = self.norm_f(x_tokens)
        return x_tokens, x_norm_encoded, x_norm_target, mask

    def forward(self, x, mode='classify', is_train=True):
        if mode == 'pretrain':
            return self._forward_pretrain(x)
        elif mode == 'classify':
            return self._forward_classify(x)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def _forward_pretrain(self, x):
        x_tokens, x_norm_encoded, x_norm_target, mask = self._encode(x, apply_mask=True)
        patch_tokens = x_tokens[:, 1:, :]
        recon_patches = self.decoder(patch_tokens)
        with torch.no_grad():
            target_patches = self._unfold_to_patches(x_norm_target)
            mask_patches = self._unfold_to_patches(mask)
        return recon_patches, target_patches, mask_patches

    def _forward_classify(self, x):
        x_tokens, _, _, _ = self._encode(x, apply_mask=False)
        cls_feat = x_tokens[:, 0, :]
        attn_feat = self.attn_pool(x_tokens[:, 1:, :])
        combined = torch.cat([cls_feat, attn_feat], dim=-1)
        return self.cls_head(combined)


# ======================== Model Summary ========================

def print_model_summary():
    model = RobustHARSSM()
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total:,} ({total/1e6:.2f}M)")

    x = torch.randn(2, 128, 6)
    logits = model(x, mode='classify')
    print(f"Classify output: {logits.shape}")
    recon, target, mask = model(x, mode='pretrain')
    print(f"Pretrain output: recon={recon.shape}, target={target.shape}, mask={mask.shape}")


if __name__ == '__main__':
    print_model_summary()
