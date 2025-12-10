#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Read 300 consecutive CIR values from NLOS file #2
Start index must be multiple of 4
"""

import numpy as np
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================
SCRIPT_DIR = Path(__file__).parent  # scripts/
PROJECT_DIR = SCRIPT_DIR.parent      # root project
DATA_DIR = PROJECT_DIR / 'data' / 'raw'
NLOS_DIR = DATA_DIR / 'nlos'
OUTPUT_DIR = NLOS_DIR

NLOS_FILES = [
    'srsT_nlos_ru3_181224.raw',
    'srsT_nlos0_ru3_181224.raw',
    'srsT_nlos2_ru3_181224.raw',      # FILE #2 (index 2)
    'srsT_nlos3_ru3_181224.raw',
    'srsT_nlos4_ru3_181224.raw'
]

DIM_RESHAPE = 4096
NUMBER_OF_ANTENNAS = 4
N_VALUES_TO_READ = 560

# ============================================================================
# LOAD RAW FILE
# ============================================================================
def load_raw_file_simple(filepath):
    """Load .raw file and return complex CIRs without truncation."""
    # Read data
    data = np.fromfile(filepath, dtype=np.int16)
    I = data[0::2]
    Q = data[1::2]
    IQ = I + 1j * Q
    
    # Constants
    num_trp = NUMBER_OF_ANTENNAS  # 4
    Nfft = DIM_RESHAPE  # 4096
    
    # Calculate measurements
    total_samples = len(IQ)
    n_measurements = total_samples // (Nfft * num_trp)
    
    # Truncate to exact size
    IQ = IQ[:n_measurements * Nfft * num_trp]
    
    # Reshape: (n_measurements, 4, 4096) → (4096, 4, n_measurements)
    cir_3d = IQ.reshape(n_measurements, num_trp, Nfft)
    cir_3d = np.transpose(cir_3d, (2, 1, 0))
    
    # Stack antennas: (4096, 4, N) → (4096, 4*N)
    cir = cir_3d.reshape(Nfft, num_trp * n_measurements)
    
    return cir

# ============================================================================
# MAIN
# ============================================================================
print("="*70)
print("READING 300 CONSECUTIVE VALUES FROM NLOS FILE #2")
print("="*70)

# Select NLOS file #2 (index 2 in list)
nlos_file = NLOS_DIR / NLOS_FILES[2]
print(f"\nFile: {nlos_file.name}")

# Load file
print("\nLoading file...")
cir_complex = load_raw_file_simple(nlos_file)
print(f"  Shape: {cir_complex.shape}")
print(f"  Total CIRs: {cir_complex.shape[1]}")

# Calculate valid range for start index
# Each CIR has 4 antennas, so total_cirs = n_measurements * 4
total_cirs = cir_complex.shape[1]
max_start = total_cirs - N_VALUES_TO_READ  # Last valid start

print(f"\nDataset info:")
print(f"  Total CIRs available: {total_cirs}")
print(f"  Max valid start index: {max_start}")

# Pick random start (multiple of 4)
np.random.seed(42)  # For reproducibility, remove for true random

# Generate random start that is multiple of 4
n_valid_starts = (max_start // 4) + 1
random_multiple = np.random.randint(0, n_valid_starts)
start_idx = random_multiple * 4

end_idx = start_idx + N_VALUES_TO_READ

print(f"\nRandom range selected:")
print(f"  Start index: {start_idx} (multiple of 4: {start_idx % 4 == 0})")
print(f"  End index:   {end_idx}")
print(f"  Range:       [{start_idx}:{end_idx}]")
print(f"  Length:      {end_idx - start_idx}")

# Extract the 300 consecutive CIRs
selected_cirs = cir_complex[:, start_idx:end_idx]  # Shape: (4096, 300)

print(f"\nExtracted data:")
print(f"  Shape: {selected_cirs.shape}")
print(f"  (4096 samples × 300 CIRs)")

# ============================================================================
# ANALYSIS OF EXTRACTED DATA
# ============================================================================
print("\n" + "="*70)
print("ANALYSIS OF EXTRACTED 300 CIRs")
print("="*70)

# Compute magnitudes
magnitudes = np.abs(selected_cirs)  # (4096, 300)

# Statistics per CIR
print(f"\nPer-CIR statistics:")
for i in range(min(10, N_VALUES_TO_READ)):  # Show first 10
    cir_mag = magnitudes[:, i]
    peak_val = cir_mag.max()
    peak_pos = cir_mag.argmax()
    
    print(f"  CIR #{start_idx + i:4d}: Peak = {peak_val:8.2f} at sample {peak_pos:4d}")

if N_VALUES_TO_READ > 10:
    print(f"  ... ({N_VALUES_TO_READ - 10} more CIRs)")

# Overall statistics
all_peaks = magnitudes.max(axis=0)  # Peak per CIR
all_peak_positions = magnitudes.argmax(axis=0)

print(f"\nOverall statistics (300 CIRs):")
print(f"  Peak values:")
print(f"    Mean:   {all_peaks.mean():.2f}")
print(f"    Std:    {all_peaks.std():.2f}")
print(f"    Min:    {all_peaks.min():.2f}")
print(f"    Max:    {all_peaks.max():.2f}")
print(f"  Peak positions:")
print(f"    Mean:   {all_peak_positions.mean():.1f}")
print(f"    Std:    {all_peak_positions.std():.1f}")
print(f"    Range:  [{all_peak_positions.min()}, {all_peak_positions.max()}]")

# ============================================================================
# BREAKDOWN BY ANTENNA
# ============================================================================
print("\n" + "="*70)
print("BREAKDOWN BY ANTENNA (if 300 is multiple of 4)")
print("="*70)

if N_VALUES_TO_READ % 4 == 0:
    n_measurements = N_VALUES_TO_READ // 4
    print(f"\n300 CIRs = {n_measurements} measurements × 4 antennas")
    
    for ant in range(4):
        # Extract CIRs for this antenna
        ant_indices = np.arange(ant, N_VALUES_TO_READ, 4)
        ant_magnitudes = magnitudes[:, ant_indices]
        ant_peaks = ant_magnitudes.max(axis=0)
        
        print(f"\n  Antenna {ant}:")
        print(f"    Number of CIRs: {len(ant_indices)}")
        print(f"    Mean peak: {ant_peaks.mean():.2f}")
        print(f"    Peak range: [{ant_peaks.min():.2f}, {ant_peaks.max():.2f}]")
else:
    print(f"\n300 is not a multiple of 4, so cannot group by measurement")

# ============================================================================
# SAVE TO FILE
# ============================================================================
print("\n" + "="*70)
print("SAVE EXTRACTED DATA")
print("="*70)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save as .raw (binary int16 format: I, Q, I, Q, ...)
output_file = OUTPUT_DIR / f'nlos2_extracted_{start_idx}_{end_idx}.raw'

# Convert complex array back to interleaved I/Q int16
# selected_cirs shape: (4096, 300) complex
I_part = np.real(selected_cirs).astype(np.int16)
Q_part = np.imag(selected_cirs).astype(np.int16)

# Interleave: [I, Q, I, Q, ...]
# Flatten in correct order
data_to_save = np.empty((I_part.size + Q_part.size,), dtype=np.int16)
data_to_save[0::2] = I_part.flatten(order='F')  # Fortran order to preserve (4096, 300) structure
data_to_save[1::2] = Q_part.flatten(order='F')

# Save as binary
data_to_save.tofile(output_file)

print(f"\nSaved to: {output_file}")
print(f"  Format: .raw (int16 binary)")
print(f"  Complex samples: {selected_cirs.size}")
print(f"  Total int16 values: {data_to_save.size} (I/Q interleaved)")
print(f"  File size: {output_file.stat().st_size / 1024:.2f} KB")

# Verify by reading back
print("\nVerification (reading back):")
data_read = np.fromfile(output_file, dtype=np.int16)
I_read = data_read[0::2]
Q_read = data_read[1::2]
IQ_read = I_read + 1j * Q_read

print(f"  Read {len(IQ_read)} complex samples")
print(f"  Match original: {np.allclose(IQ_read, selected_cirs.flatten(order='F'))}")

print("\n" + "="*70)
print("COMPLETED!")
print("="*70)
print(f"\nTo load this .raw file later:")
print(f"  data = np.fromfile('{output_file}', dtype=np.int16)")
print(f"  I = data[0::2]")
print(f"  Q = data[1::2]")
print(f"  IQ = I + 1j * Q")
print(f"  # Reshape to (4096, 300)")
print(f"  IQ = IQ.reshape(4096, 300, order='F')")