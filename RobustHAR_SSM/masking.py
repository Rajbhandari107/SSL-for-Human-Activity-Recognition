import torch
import torch.nn as nn
import random

class MultiScaleMasking(nn.Module):
    """
    Implements multi-scale cross-modality masking for HAR.
    Applies segment masking, channel masking, and sensor masking based on probabilities.
    """
    def __init__(self, segment_mask_prob=0.3, channel_mask_prob=0.2, sensor_mask_prob=0.1):
        super().__init__()
        self.segment_mask_prob = segment_mask_prob
        self.channel_mask_prob = channel_mask_prob
        self.sensor_mask_prob = sensor_mask_prob

    def forward(self, x):
        """
        x: Input tensor of shape [batch_size, seq_len, num_channels] -> [B, 128, 6]
        Returns:
            masked_x: Input tensor with masked values set to zero.
            mask: Boolean tensor of same shape as x where True indicates a masked value.
        """
        B, T, C = x.shape
        device = x.device
        
        # Initialize an empty mask (False means not masked)
        mask = torch.zeros((B, T, C), dtype=torch.bool, device=device)
        
        for b in range(B):
            # 1. Sensor-wise Masking (mask entire modality: Accel [0..2] or Gyro [3..5])
            if random.random() < self.sensor_mask_prob:
                if random.random() < 0.5:
                    # Mask Accelerometer
                    mask[b, :, 0:3] = True
                else:
                    # Mask Gyroscope
                    mask[b, :, 3:6] = True

            # 2. Channel-wise Masking (mask one specific axis)
            if random.random() < self.channel_mask_prob:
                channel_idx = random.randint(0, C - 1)
                mask[b, :, channel_idx] = True

            # 3. Segment-wise Masking (mask contiguous time windows)
            # We select a random start point and length proportional to segment_mask_prob
            if random.random() < self.segment_mask_prob:
                # Mask around 20-40% of the sequence length for the segment
                mask_length = int(T * random.uniform(0.2, 0.4))
                start_idx = random.randint(0, max(0, T - mask_length))
                end_idx = start_idx + mask_length
                
                # Apply across all channels for this segment
                mask[b, start_idx:end_idx, :] = True

        # Apply mask to input (set masked values to 0, which is standard for missing data)
        masked_x = x.clone()
        masked_x[mask] = 0.0
        
        return masked_x, mask

class DynamicsGuidedMasking(nn.Module):
    """
    Implements dynamics-guided masking for HAR.
    Higher motion intensity -> higher masking probability.
    """
    def __init__(self, base_mask_ratio=0.3):
        super().__init__()
        self.base_mask_ratio = base_mask_ratio

    def forward(self, x):
        """
        x: [B, T, 6], where 0:3 is a_dyn and 3:6 is gyro.
        """
        B, T, C = x.shape
        device = x.device
        
        # 1. Provide only raw physical signals to motion calculation
        z_t = x # [B, T, 6] already contains a_dyn (0:3) and gyro (3:6)
        
        # 2. Correct motion computation
        delta = z_t[:, 1:, :] - z_t[:, :-1, :] # [B, T-1, 6]
        m_t_unpadded = torch.norm(delta, p=2, dim=2) # [B, T-1]
        
        # Pad to match sequence length T
        m_t = torch.cat([torch.zeros((B, 1), device=device), m_t_unpadded], dim=1) # [B, T]
        
        # Normalize motion scores per sample
        m_max = m_t.max(dim=1, keepdim=True).values
        m_norm = m_t / (m_max + 1e-6) # [B, T]
        
        # Masking probability
        p_mask = self.base_mask_ratio * (0.5 + 0.5 * m_norm) # [B, T]
        
        # Sample mask
        rand_val = torch.rand((B, T), device=device)
        mask_t = rand_val < p_mask # [B, T]
        
        # We need to expand mask to all channels [B, T, C]
        mask = mask_t.unsqueeze(-1).expand(-1, -1, C)
        
        masked_x = x.clone()
        masked_x[mask] = 0.0
        
        # Verification check
        if self.training and random.random() < 0.01:
            high_motion = m_norm > 0.5
            low_motion = m_norm <= 0.5
            if high_motion.sum() > 0 and low_motion.sum() > 0:
                hm_mask_ratio = mask_t[high_motion].float().mean().item()
                lm_mask_ratio = mask_t[low_motion].float().mean().item()
                print(f"[Verification] Masking distribution bias - High-motion mask ratio: {hm_mask_ratio:.3f} | Low-motion mask ratio: {lm_mask_ratio:.3f}")
        
        return masked_x, mask
