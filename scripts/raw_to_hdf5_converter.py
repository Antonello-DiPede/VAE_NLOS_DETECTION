#!/usr/bin/env python3
"""
RAW to HDF5 Converter - EURECOM Format
=======================================

Converts .raw file to EURECOM-compatible HDF5 format for C++ FlexRIC.

Output structure (matches real EURECOM files):
{
    time: [T×1 double]                    # timestamp (zeros if not available)
    lat: [T×1 double]                     # latitude (zeros if not available)
    lon: [T×1 double]                     # longitude (zeros if not available)
    alt: [T×1 double]                     # altitude (zeros if not available)
    local_x: [T×1 double]                 # local x (zeros if not available)
    local_y: [T×1 double]                 # local y (zeros if not available)
    cir_real: [T × M × N_FFT] double      # real part (1571 × 4 × 4096)
    cir_imag: [T × M × N_FFT] double      # imaginary part (1571 × 4 × 4096)
}

Note: Documentation says [N_FFT × M × T] but real EURECOM files use [T × M × N_FFT]
      (measurements × antennas × samples)

Usage:
    python raw_to_h5_eurecom.py input.raw [output.h5]
"""

import numpy as np
import h5py
from pathlib import Path
import sys


def convert_raw_to_eurecom_h5(input_path, output_path=None):
    """
    Convert .raw to EURECOM-compatible .h5 format.
    
    Args:
        input_path: Path to input .raw file
        output_path: Path to output .h5 file (optional)
    """
    
    input_path = Path(input_path)
    
    # Default output: same name with .h5 extension
    if output_path is None:
        output_path = input_path.with_suffix('.h5')
    else:
        output_path = Path(output_path)
    
    # Check input exists
    if not input_path.exists():
        print(f"ERROR: File not found: {input_path}")
        sys.exit(1)
    
    print("="*70)
    print("RAW TO EURECOM HDF5 CONVERTER")
    print("="*70)
    print(f"\nInput:  {input_path.name}")
    print(f"Output: {output_path.name}")
    
    # ========================================================================
    # Read RAW file
    # ========================================================================
    print("\n" + "="*70)
    print("READING RAW FILE")
    print("="*70)
    
    data = np.fromfile(input_path, dtype=np.int16)
    print(f"  Total int16 values: {len(data):,}")
    
    # Extract I and Q
    I = data[0::2].astype(np.float64)  # Convert to double immediately
    Q = data[1::2].astype(np.float64)
    print(f"  I (real): {len(I):,} samples")
    print(f"  Q (imag): {len(Q):,} samples")
    
    # Calculate structure
    n_complex = len(I)
    n_antennas = 4
    n_samples = 4096
    n_measurements = n_complex // (n_antennas * n_samples)
    
    print(f"\nData structure:")
    print(f"  N_FFT (samples per CIR): {n_samples}")
    print(f"  M (antennas): {n_antennas}")
    print(f"  T (measurements): {n_measurements:,}")
    print(f"  Total CIRs: {n_measurements * n_antennas:,}")
    
    # Truncate to exact size
    n_total = n_measurements * n_antennas * n_samples
    I = I[:n_total]
    Q = Q[:n_total]
    
    # ========================================================================
    # Reshape to EURECOM format: [T × M × N_FFT]
    # ========================================================================
    print("\n" + "="*70)
    print("RESHAPING TO EURECOM FORMAT")
    print("="*70)
    print("  Note: Real EURECOM files use [T × M × N_FFT] not [N_FFT × M × T]")
    print("        (measurements × antennas × samples)")
    
    # Step 1: Reshape to (n_measurements, n_antennas, n_samples)
    #         This directly gives us [T × M × N_FFT]
    cir_real = I.reshape(n_measurements, n_antennas, n_samples)
    cir_imag = Q.reshape(n_measurements, n_antennas, n_samples)
    
    print(f"\n  Reshaped to: {cir_real.shape}")
    print(f"  Format: [T × M × N_FFT] = [{cir_real.shape[0]} × {cir_real.shape[1]} × {cir_real.shape[2]}]")
    print(f"    T (measurements): {cir_real.shape[0]}")
    print(f"    M (antennas): {cir_real.shape[1]}")
    print(f"    N_FFT (samples): {cir_real.shape[2]}")
    
    # ========================================================================
    # Create metadata arrays (zeros if not available)
    # ========================================================================
    print("\n" + "="*70)
    print("CREATING METADATA FIELDS")
    print("="*70)
    
    # All metadata set to zeros (not available from raw file)
    time = np.zeros((n_measurements, 1), dtype=np.float64).transpose()
    lat = np.zeros((n_measurements, 1), dtype=np.float64).transpose()
    lon = np.zeros((n_measurements, 1), dtype=np.float64).transpose()
    alt = np.zeros((n_measurements, 1), dtype=np.float64).transpose()
    local_x = np.zeros((n_measurements, 1), dtype=np.float64).transpose()
    local_y = np.zeros((n_measurements, 1), dtype=np.float64).transpose()
    
    print(f"  time:    {time.shape} (zeros - not available)")
    print(f"  lat:     {lat.shape} (zeros - not available)")
    print(f"  lon:     {lon.shape} (zeros - not available)")
    print(f"  alt:     {alt.shape} (zeros - not available)")
    print(f"  local_x: {local_x.shape} (zeros - not available)")
    print(f"  local_y: {local_y.shape} (zeros - not available)")
    
    # ========================================================================
    # Write HDF5 file in EURECOM format
    # ========================================================================
    print("\n" + "="*70)
    print("WRITING EURECOM HDF5 FILE")
    print("="*70)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with h5py.File(output_path, 'w') as h5f:
        
        # CIR data - MUST be double (float64)
        h5f.create_dataset(
            'cir_real',
            data=cir_real,
            dtype=np.float64,
            compression='gzip',
            compression_opts=4
        )
        print(f"  cir_real: {cir_real.shape}, dtype=float64")
        
        h5f.create_dataset(
            'cir_imag',
            data=cir_imag,
            dtype=np.float64,
            compression='gzip',
            compression_opts=4
        )
        print(f"  cir_imag: {cir_imag.shape}, dtype=float64")
        
        # Metadata fields (zeros)
        h5f.create_dataset('time', data=time, dtype=np.float64)
        print(f"  time: {time.shape}, dtype=float64")
        
        h5f.create_dataset('lat', data=lat, dtype=np.float64)
        print(f"  lat: {lat.shape}, dtype=float64")
        
        h5f.create_dataset('lon', data=lon, dtype=np.float64)
        print(f"  lon: {lon.shape}, dtype=float64")
        
        h5f.create_dataset('alt', data=alt, dtype=np.float64)
        print(f"  alt: {alt.shape}, dtype=float64")
        
        h5f.create_dataset('local_x', data=local_x, dtype=np.float64)
        print(f"  local_x: {local_x.shape}, dtype=float64")
        
        h5f.create_dataset('local_y', data=local_y, dtype=np.float64)
        print(f"  local_y: {local_y.shape}, dtype=float64")
        
        # Attributes
        h5f.attrs['description'] = '5G SRS Channel Impulse Response (EURECOM format)'
        h5f.attrs['source_file'] = input_path.name
        h5f.attrs['num_samples'] = n_samples
        h5f.attrs['num_antennas'] = n_antennas
        h5f.attrs['num_measurements'] = n_measurements
        h5f.attrs['format'] = 'EURECOM'
        h5f.attrs['structure'] = 'cir_real/imag: [N_FFT × M × T] double'
    
    # ========================================================================
    # Summary
    # ========================================================================
    input_size_mb = input_path.stat().st_size / (1024**2)
    output_size_mb = output_path.stat().st_size / (1024**2)
    compression_ratio = 100 * (1 - output_size_mb / input_size_mb)
    
    print("\n" + "="*70)
    print("CONVERSION COMPLETED")
    print("="*70)
    print(f"\nInput:  {input_path} ({input_size_mb:.2f} MB)")
    print(f"Output: {output_path} ({output_size_mb:.2f} MB)")
    print(f"Compression: {compression_ratio:.1f}%")
    
    print("\nDataset structure (EURECOM compatible - real file format):")
    print(f"  cir_real: [{n_measurements} × {n_antennas} × {n_samples}] double")
    print(f"  cir_imag: [{n_measurements} × {n_antennas} × {n_samples}] double")
    print(f"  Format: [T × M × N_FFT] (measurements × antennas × samples)")
    print(f"  time, lat, lon, alt, local_x, local_y: [{n_measurements} × 1] double (zeros)")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    
    if len(sys.argv) < 2:
        print("Usage: python raw_to_hdf5_converter.py <input.raw> [output.h5]")
        print("\nExamples:")
        print("  python raw_to_hdf5_converter.py data.raw")
        print("  python raw_to_hdf5_converter.py data.raw output.h5")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    try:
        convert_raw_to_eurecom_h5(input_file, output_file)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)