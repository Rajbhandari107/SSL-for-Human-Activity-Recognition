# RobustHAR-SSM v2 Architecture

## Overall Pipeline

```mermaid
flowchart TD
    Input["Raw Sensor Signal\n[B, 128, 6]"] --> Mask["Multi-Scale Masking\n(Segment, Channel, Sensor)\n*Pretraining Only*"]
    
    subgraph "Encoder Path"
        Mask --> CrossProd["Physics-Guided Cross-Product\nc = a × g"]
        CrossProd --> Concat["Concatenate [a, g, c]\n=> [B, 128, 9]"]
        Concat --> Normalize["RevIN Normalization"]
        
        Normalize --> Patching["Patch Unfolding\n(Size 16, Stride 8)\n=> 135 Patches"]
        Patching --> PatchProj["Linear Projection\n=> [B, 135, 192]"]
        
        Normalize -.-> FFT["Real FFT (rfft)"]
        FFT --> Mag["Magnitude Spectrum"]
        Mag --> SpecProj["Spectral Projection + Sigmoid"]
        SpecProj -.->|"Gate [B, 135, 192]"| GatedFusion
        
        PatchProj --> GatedFusion["Dynamics-Guided\nSpectral Fusion\n(token * gate)"]
        
        GatedFusion --> Combine["Concat + CLS Token\n=> [B, 136, 192]"]
        Combine --> PosEmb["+ Positional Embedding"]
        
        PosEmb --> BiSSM1["BiSSM Block 1"]
        BiSSM1 --> BiSSM2["BiSSM Block 2"]
        BiSSM2 --> BiSSM3["BiSSM Block 3"]
        BiSSM3 --> BiSSM4["BiSSM Block 4\n(w/ Stochastic Depth)"]
        BiSSM4 --> LayerNorm["Final LayerNorm"]
    end
    
    subgraph "Stage 1: Pretraining"
        LayerNorm --> PreT["Patch Tokens Only"]
        PreT --> Decoder["Lightweight Decoder\n(MLP)"]
        Decoder --> Recon["Reconstructed Patches"]
        Recon --> Loss1["MAE Loss\n(on masked patches)"]
    end
    
    subgraph "Stage 2: Fine-Tuning"
        LayerNorm --> CLS["CLS Token"]
        LayerNorm --> AttnPool["Attention Pooling\nOver Patch Tokens"]
        CLS --> ConcatFeat["Concat Features\n[B, 384]"]
        AttnPool --> ConcatFeat
        ConcatFeat --> ClsHead["Classification Head\n(MLP + Dropout)"]
        ClsHead --> Logits["6 Class Logits"]
        Logits --> Loss2["Cross-Entropy Loss\n(+ Label Smoothing)"]
    end
```

## Parameter Budget Breakdown (~1.40M parameters)

The model is strictly constrained to <1.5M parameters to be suitable for wearable and edge devices.

- **Patch Projection**: ~3.3K parameters
- **Spectral Fusion**: ~50K parameters (Projection + Gate generation)
- **BiSSM Blocks**: ~1.17M parameters (4 blocks * ~294K per block)
- **Classification Head**: ~74K parameters
- **Misc (Embeddings, Norms)**: ~40K parameters

**Total Parameters:** ~1.34M

## Novelty & Contributions

1. **Two-Stage Masked Autoencoder Pretraining for SSMs**
   Unlike standard joint learning, we successfully adapt MAE-style pretraining to a state-space model architecture. The encoder first learns robust representations by reconstructing multi-scale masked signals, then is fine-tuned for classification.

2. **Physics-Guided Cross-Modal Interaction Module**
   Rather than using complex attention modules or simply interleaving accelerometer and gyroscope tokens, we explicitly calculate the vector cross product (`c = a × g`) at each timestep, producing 3 interaction channels representing latent rotational dynamics before patching.

3. **Masking Order for Information Integrity**
   To prevent the cross-product module from leaking information about masked sensors, time-domain masking is applied *before* computing interaction features. The masked raw signals are then robustly normalized via RevIN.

4. **Dynamics-Guided Spectral Fusion**
   We replace naive additive FFT features with a gated fusion mechanism (`fused = token * sigmoid(spectral_gate)`). This allows the model to selectively emphasize frequency components that represent periodic motion patterns.

5. **BiSSM Refinements for Efficiency and Regularization**
   We optimize the BiSSM blocks by setting the internal GLU expand factor to 1 (halving the inner dimensionality from 384 to 192). We also introduce drop-path (stochastic depth) to better regularize the deep state-space layers.
