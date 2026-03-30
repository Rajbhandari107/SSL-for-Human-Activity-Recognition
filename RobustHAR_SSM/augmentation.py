"""
Sensor Data Augmentation for Human Activity Recognition.
Applied during training only to improve generalization.
"""
import torch
import numpy as np


class SensorAugmentation:
    """
    Applies realistic augmentation techniques for inertial sensor data.
    All transforms operate on tensors of shape [B, T, C] = [batch, 128, 6].
    """
    def __init__(self, 
                 jitter_sigma=0.05,
                 scaling_range=(0.8, 1.2),
                 max_shift=10,
                 warp_sigma=0.2,
                 warp_knots=4,
                 p=0.5):
        """
        Args:
            jitter_sigma: Std dev of Gaussian noise for jitter augmentation.
            scaling_range: (min, max) scaling factor per channel.
            max_shift: Maximum temporal circular shift in samples.
            warp_sigma: Controls magnitude of time warping deformation.
            warp_knots: Number of knot points for time warping spline.
            p: Probability of applying each augmentation independently.
        """
        self.jitter_sigma = jitter_sigma
        self.scaling_range = scaling_range
        self.max_shift = max_shift
        self.warp_sigma = warp_sigma
        self.warp_knots = warp_knots
        self.p = p
    
    def __call__(self, x):
        """
        Apply random augmentations to input tensor.
        x: [B, T, C] float tensor
        Returns: augmented tensor of same shape
        """
        x = x.clone()
        
        if torch.rand(1).item() < self.p:
            x = self._jitter(x)
        
        if torch.rand(1).item() < self.p:
            x = self._scaling(x)
        
        if torch.rand(1).item() < self.p:
            x = self._temporal_shift(x)
        
        if torch.rand(1).item() < self.p:
            x = self._time_warp(x)
        
        return x
    
    def _jitter(self, x):
        """Add Gaussian noise to the signal."""
        noise = torch.randn_like(x) * self.jitter_sigma
        return x + noise
    
    def _scaling(self, x):
        """Scale each channel by a random factor."""
        B, T, C = x.shape
        # Per-sample, per-channel scaling factors
        scales = torch.empty(B, 1, C, device=x.device).uniform_(
            self.scaling_range[0], self.scaling_range[1]
        )
        return x * scales
    
    def _temporal_shift(self, x):
        """Circular shift along the temporal axis by a random amount per sample."""
        B, T, C = x.shape
        shifts = torch.randint(-self.max_shift, self.max_shift + 1, (B,))
        x_shifted = torch.zeros_like(x)
        for b in range(B):
            shift = shifts[b].item()
            x_shifted[b] = torch.roll(x[b], shifts=shift, dims=0)
        return x_shifted
    
    def _time_warp(self, x):
        """
        Apply smooth time warping by generating a random warping path
        and resampling the signal via linear interpolation.
        """
        B, T, C = x.shape
        device = x.device
        
        # Generate random warping path using cumulative sum of positive random values
        # This creates a monotonically increasing path
        orig_steps = torch.arange(T, dtype=torch.float32, device=device)
        
        warped_batch = []
        for b in range(B):
            # Generate knot points with random perturbations
            knot_positions = np.linspace(0, T - 1, self.warp_knots + 2)
            knot_values = knot_positions.copy()
            # Perturb intermediate knots
            knot_values[1:-1] += np.random.normal(0, self.warp_sigma * T / self.warp_knots, 
                                                   size=self.warp_knots)
            # Ensure monotonicity
            knot_values = np.sort(knot_values)
            knot_values[0] = 0
            knot_values[-1] = T - 1
            
            # Interpolate to get full warping path
            warp_path = np.interp(np.arange(T), knot_positions, knot_values)
            warp_path = np.clip(warp_path, 0, T - 1)
            warp_path = torch.tensor(warp_path, dtype=torch.float32, device=device)
            
            # Use the warp path to resample each channel via linear interpolation
            warped_sample = torch.zeros(T, C, device=device)
            for c in range(C):
                signal = x[b, :, c]
                # Linear interpolation at warped positions
                floor_idx = warp_path.long().clamp(0, T - 2)
                ceil_idx = (floor_idx + 1).clamp(0, T - 1)
                frac = warp_path - floor_idx.float()
                warped_sample[:, c] = signal[floor_idx] * (1 - frac) + signal[ceil_idx] * frac
            
            warped_batch.append(warped_sample)
        
        return torch.stack(warped_batch, dim=0)
