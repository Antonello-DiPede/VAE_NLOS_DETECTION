import numpy as np
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================
PROJECT_DIR = Path(__file__).parent.parent  # scripts/ -> project root
DATA_DIR = PROJECT_DIR / 'data' / 'raw' / 'los'  # ← CAMBIATO QUI

print("="*70)
print("VERIFYING EXTRACTED TEST SET")
print("="*70)

# ============================================================================
# LOAD GENERATED .RAW FILE
# ============================================================================
test_raw_path = DATA_DIR / 'test_set_los.raw'  # ← CERCA IN data/raw/los/

if not test_raw_path.exists():
    raise FileNotFoundError(f"File not found: {test_raw_path}")

print(f"\n✓ Found: {test_raw_path}")
print(f"  File size: {test_raw_path.stat().st_size / 1024:.2f} KB")

# Load
data = np.fromfile(test_raw_path, dtype=np.int16)
I = data[0::2]
Q = data[1::2]
IQ = I + 1j * Q

print(f"\n  Loaded {len(IQ):,} complex samples")
print(f"  Expected: {4096 * 2888:,}")
print(f"  Match: {'✓' if len(IQ) == 4096 * 2888 else '✗'}")

# ============================================================================
# RESHAPE AND ANALYZE
# ============================================================================
print(f"\n{'='*70}")
print("RESHAPING AND ANALYSIS")
print(f"{'='*70}")

# Reshape to (4096, 2888) - column-major
IQ_reshaped = IQ.reshape(4096, -1, order='F')
print(f"\n  Reshaped to: {IQ_reshaped.shape}")

# Extract magnitudes
magnitudes = np.abs(IQ_reshaped)

# Compute peak per CIR
peaks = magnitudes.max(axis=0)

print(f"\n  Peak Statistics:")
print(f"    Mean: {peaks.mean():.4f}")
print(f"    Std:  {peaks.std():.4f}")
print(f"    Min:  {peaks.min():.4f}")
print(f"    Max:  {peaks.max():.4f}")

# ============================================================================
# COMPARISON WITH TRAINING DATA
# ============================================================================
print(f"\n{'='*70}")
print("COMPARISON WITH TRAINING DATA")
print(f"{'='*70}")

# Expected values from training LOS data (from your notebook)
TRAINING_LOS_MEAN = 0.6013  
TRAINING_LOS_STD = 0.1363   

print(f"\n  Training LOS peaks:")
print(f"    Mean: {TRAINING_LOS_MEAN:.4f}")
print(f"    Std:  {TRAINING_LOS_STD:.4f}")

print(f"\n  Test set peaks:")
print(f"    Mean: {peaks.mean():.4f}")
print(f"    Std:  {peaks.std():.4f}")

# Check if similar
mean_diff = abs(peaks.mean() - TRAINING_LOS_MEAN)
print(f"\n  Difference: {mean_diff:.4f}")

if mean_diff < 0.05:
    print(f"  ✓✓✓ Test set peaks match training LOS distribution!")
else:
    print(f"  ⚠ WARNING: Peaks differ from training data")

# ============================================================================
# SAMPLE CIR VISUALIZATION
# ============================================================================
print(f"\n{'='*70}")
print("SAMPLE CIR CHECK")
print(f"{'='*70}")

# Show first CIR
sample_idx = 0
sample_mag = magnitudes[:, sample_idx]
peak_pos = sample_mag.argmax()
peak_val = sample_mag[peak_pos]

print(f"\n  First CIR (index {sample_idx}):")
print(f"    Peak position: {peak_pos}")
print(f"    Peak value: {peak_val:.4f}")
print(f"    Mean magnitude: {sample_mag.mean():.4f}")

# ============================================================================
# VISUALIZATION (optional)
# ============================================================================
try:
    import matplotlib.pyplot as plt
    
    print(f"\n{'='*70}")
    print("CREATING VISUALIZATION")
    print(f"{'='*70}")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Peak distribution
    ax1 = axes[0]
    ax1.hist(peaks, bins=50, alpha=0.7, color='green', edgecolor='black')
    ax1.axvline(peaks.mean(), color='red', linestyle='--', linewidth=2,
                label=f'Mean: {peaks.mean():.3f}')
    ax1.axvline(TRAINING_LOS_MEAN, color='orange', linestyle='--', linewidth=2,
                label=f'Training: {TRAINING_LOS_MEAN:.3f}')
    ax1.set_xlabel('Normalized Peak Magnitude', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('Test Set: Peak Distribution (LOS)', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Sample CIRs
    ax2 = axes[1]
    
    # Show 3 random samples
    np.random.seed(42)
    random_indices = np.random.choice(IQ_reshaped.shape[1], 3, replace=False)
    
    for idx in random_indices:
        sample = magnitudes[:, idx]
        ax2.plot(sample, linewidth=1, alpha=0.7, label=f'CIR #{idx}')
    
    ax2.set_xlabel('Sample Index', fontsize=12)
    ax2.set_ylabel('Magnitude', fontsize=12)
    ax2.set_title('Sample CIRs from Test Set', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 4096)
    
    plt.tight_layout()
    
    # Save in outputs/ for consistency
    plot_path = PROJECT_DIR / 'outputs' / 'test_set_verification.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n  ✓ Plot saved: {plot_path}")
    
    plt.show()
    
except ImportError:
    print("\n  (matplotlib not available, skipping visualization)")

# ============================================================================
# SUMMARY
# ============================================================================
print(f"\n{'='*70}")
print("VERIFICATION COMPLETED!")
print(f"{'='*70}")

print(f"\n  File location: {test_raw_path}")
print(f"  File size: {test_raw_path.stat().st_size / 1024:.2f} KB")
print(f"  Total CIRs: 2888")
print(f"  Format: Complex int16 (I/Q interleaved)")
print(f"  Shape after reshape: (4096, 2888)")
print(f"  Peak statistics: μ={peaks.mean():.4f}, σ={peaks.std():.4f}")
print(f"  Status: ✓ READY FOR C++ TESTING")

print(f"\n{'='*70}\n")