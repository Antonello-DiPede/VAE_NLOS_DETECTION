import numpy as np
import json
from pathlib import Path
from collections import defaultdict

# ============================================================================
# CONFIGURATION
# ============================================================================
PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / 'data' / 'raw' / 'los'
OUTPUT_DIR = DATA_DIR

# Constants
DIM_RESHAPE = 4096
NUMBER_OF_ANTENNAS = 4

print("="*70)
print("EXTRACTING TEST SET AS .RAW FILE (OPTIMIZED)")
print("="*70)

# ============================================================================
# LOAD TEST INDICES MAPPING
# ============================================================================
test_indices_path = PROJECT_DIR / 'outputs' / 'test_set_indices.json'

if not test_indices_path.exists():
    raise FileNotFoundError(
        f"Missing test_set_indices.json!\n"
        f"Please run the notebook first to generate: {test_indices_path}"
    )

with open(test_indices_path, 'r') as f:
    test_mapping = json.load(f)

print(f"\n✓ Loaded test indices mapping")
print(f"  Total test samples: {test_mapping['total_test_samples']}")
print(f"  Seed used: {test_mapping['seed_used']}")

# ============================================================================
# GROUP INDICES BY FILE (to load each file only once)
# ============================================================================
print(f"\n{'='*70}")
print("GROUPING INDICES BY FILE")
print(f"{'='*70}")

# Group: {filename: [(global_idx, local_idx), ...]}
indices_by_file = defaultdict(list)

for sample_info in test_mapping['test_indices']:
    filename = sample_info['file']
    local_idx = sample_info['local_index']
    global_idx = sample_info['global_index']
    
    indices_by_file[filename].append((global_idx, local_idx))

print(f"\n  Files to process: {len(indices_by_file)}")
for filename, idx_list in indices_by_file.items():
    print(f"    {filename}: {len(idx_list)} CIRs to extract")

# ============================================================================
# FUNCTION: Load entire file once
# ============================================================================
def load_file_all_cirs(filepath):
    """
    Load ALL CIRs from a .raw file at once.
    
    Returns:
        cir_flat: np.array (4096, 4*N_meas) - all CIRs in flattened form
    """
    print(f"\n  Loading {filepath.name}...", end='', flush=True)
    
    # Read raw data
    data = np.fromfile(filepath, dtype=np.int16)
    I = data[0::2]
    Q = data[1::2]
    IQ = I + 1j * Q
    
    # Calculate measurements
    n_measurements = len(IQ) // (DIM_RESHAPE * NUMBER_OF_ANTENNAS)
    IQ = IQ[:n_measurements * DIM_RESHAPE * NUMBER_OF_ANTENNAS]
    
    # Reshape: (N_meas, 4, 4096) -> (4096, 4, N_meas)
    cir_3d = IQ.reshape(n_measurements, NUMBER_OF_ANTENNAS, DIM_RESHAPE)
    cir_3d = np.transpose(cir_3d, (2, 1, 0))  # (4096, 4, N_meas)
    
    # Flatten: (4096, 4*N_meas)
    cir_flat = cir_3d.reshape(DIM_RESHAPE, NUMBER_OF_ANTENNAS * n_measurements)
    
    print(f" done! Shape: {cir_flat.shape}")
    
    return cir_flat

# ============================================================================
# EXTRACT ALL TEST CIRs (file by file)
# ============================================================================
print(f"\n{'='*70}")
print("EXTRACTING TEST CIRs")
print(f"{'='*70}")

# Store as dict: {global_idx: cir_array}
test_cirs_dict = {}

for filename, idx_list in sorted(indices_by_file.items()):
    filepath = DATA_DIR / filename
    
    if not filepath.exists():
        raise FileNotFoundError(f"Missing file: {filepath}")
    
    # Load entire file ONCE
    cir_flat = load_file_all_cirs(filepath)
    
    # Extract all needed indices from this file
    print(f"  Extracting {len(idx_list)} CIRs...", end='', flush=True)
    
    for global_idx, local_idx in idx_list:
        if local_idx >= cir_flat.shape[1]:
            raise IndexError(
                f"Index {local_idx} out of range! "
                f"File has {cir_flat.shape[1]} CIRs total."
            )
        
        # Extract this specific CIR
        cir = cir_flat[:, local_idx]  # Shape: (4096,)
        test_cirs_dict[global_idx] = cir
    
    print(f" done!")

print(f"\n✓ Extracted {len(test_cirs_dict)} CIRs successfully!")

# ============================================================================
# SORT BY GLOBAL INDEX (preserve original order)
# ============================================================================
print(f"\n{'='*70}")
print("SORTING BY GLOBAL INDEX")
print(f"{'='*70}")

# Sort by global index to maintain order
sorted_indices = sorted(test_cirs_dict.keys())
test_cirs = [test_cirs_dict[idx] for idx in sorted_indices]

print(f"\n  Sorted {len(test_cirs)} CIRs in original order")
print(f"  First 5 global indices: {sorted_indices[:5]}")
print(f"  Last 5 global indices: {sorted_indices[-5:]}")

# ============================================================================
# STACK AND VERIFY SHAPE
# ============================================================================
print(f"\n{'='*70}")
print("COMBINING TEST CIRs")
print(f"{'='*70}")

# Stack: list of (4096,) -> (4096, N_test)
test_array = np.stack(test_cirs, axis=1)
print(f"\n  Combined shape: {test_array.shape}")
print(f"  Expected: (4096, {len(test_mapping['test_indices'])})")

assert test_array.shape == (DIM_RESHAPE, len(test_mapping['test_indices'])), \
    "Shape mismatch!"

# ============================================================================
# CONVERT TO I/Q FORMAT AND SAVE
# ============================================================================
print(f"\n{'='*70}")
print("SAVING AS .RAW FILE")
print(f"{'='*70}")

# Extract real and imaginary parts
test_I = np.real(test_array).astype(np.int16)
test_Q = np.imag(test_array).astype(np.int16)

# Interleave I and Q (column-major order)
test_I_flat = test_I.flatten('F')  # Fortran-style
test_Q_flat = test_Q.flatten('F')

# Interleave: [I[0], Q[0], I[1], Q[1], ...]
test_iq_interleaved = np.empty(test_I_flat.size + test_Q_flat.size, dtype=np.int16)
test_iq_interleaved[0::2] = test_I_flat
test_iq_interleaved[1::2] = test_Q_flat

# Save
output_raw = OUTPUT_DIR / 'test_set_los.raw'
test_iq_interleaved.tofile(output_raw)

print(f"\n✓ Saved: {output_raw}")
print(f"  File size: {output_raw.stat().st_size / 1024:.2f} KB")
print(f"  Total CIRs: {len(test_mapping['test_indices'])}")
print(f"  Total complex samples: {DIM_RESHAPE * len(test_mapping['test_indices']):,}")

# ============================================================================
# VERIFICATION: Reload and check
# ============================================================================
print(f"\n{'='*70}")
print("VERIFICATION")
print(f"{'='*70}")

# Reload
data_verify = np.fromfile(output_raw, dtype=np.int16)
I_verify = data_verify[0::2]
Q_verify = data_verify[1::2]
IQ_verify = I_verify + 1j * Q_verify

print(f"\n  Loaded {len(IQ_verify)} complex samples from output file")
print(f"  Expected: {DIM_RESHAPE * len(test_mapping['test_indices'])}")

# Reshape
IQ_verify_reshaped = IQ_verify.reshape(DIM_RESHAPE, -1, order='F')
print(f"  Reshaped to: {IQ_verify_reshaped.shape}")

# Check first CIR
first_sample_original = test_cirs[0]
first_sample_reloaded = IQ_verify_reshaped[:, 0]

mse = np.mean(np.abs(first_sample_original - first_sample_reloaded)**2)
print(f"\n  First CIR comparison:")
print(f"    MSE: {mse:.2e}")

if np.allclose(first_sample_original, first_sample_reloaded, rtol=1e-10):
    print(f"    ✓✓✓ PERFECT MATCH!")
else:
    print(f"    ⚠ WARNING: Mismatch (MSE={mse:.2e})")

# Check last CIR
last_sample_original = test_cirs[-1]
last_sample_reloaded = IQ_verify_reshaped[:, -1]

mse_last = np.mean(np.abs(last_sample_original - last_sample_reloaded)**2)
print(f"\n  Last CIR comparison:")
print(f"    MSE: {mse_last:.2e}")

if np.allclose(last_sample_original, last_sample_reloaded, rtol=1e-10):
    print(f"    ✓✓✓ PERFECT MATCH!")
else:
    print(f"    ⚠ WARNING: Mismatch (MSE={mse_last:.2e})")

# ============================================================================
# SUMMARY
# ============================================================================
print(f"\n{'='*70}")
print("EXTRACTION COMPLETED SUCCESSFULLY!")
print(f"{'='*70}")

print(f"\n  Output file: {output_raw}")
print(f"  Contains: {len(test_mapping['test_indices'])} LOS test CIRs")
print(f"\n  Source distribution:")

from collections import Counter
file_counts = Counter([m['file'] for m in test_mapping['test_indices']])
for fname, count in sorted(file_counts.items()):
    print(f"    - {fname}: {count} CIRs")

print(f"\n  Ready for C++ testing with LibTorch!")
print(f"{'='*70}\n")