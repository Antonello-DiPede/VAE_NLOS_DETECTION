#!/usr/bin/env python3
"""
EURECOM HDF5 Format Verifier
=============================

Verifies that HDF5 file matches EURECOM format specification.

Usage:
    python verify_eurecom_h5.py file.h5
"""

import h5py
import numpy as np
import sys
from pathlib import Path


def verify_eurecom_format(filepath):
    """Verify HDF5 file matches EURECOM format."""
    
    filepath = Path(filepath)
    
    if not filepath.exists():
        print(f"ERROR: File not found: {filepath}")
        sys.exit(1)
    
    print("="*70)
    print("EURECOM FORMAT VERIFICATION")
    print("="*70)
    print(f"\nFile: {filepath.name}")
    
    errors = []
    warnings = []
    
    with h5py.File(filepath, 'r') as h5f:
        
        # ====================================================================
        # Check required datasets
        # ====================================================================
        print("\n" + "-"*70)
        print("REQUIRED DATASETS")
        print("-"*70)
        
        required_datasets = [
            'cir_real', 'cir_imag', 
            'time', 'lat', 'lon', 'alt', 
            'local_x', 'local_y'
        ]
        
        for ds_name in required_datasets:
            if ds_name in h5f:
                print(f"  [OK] {ds_name}")
            else:
                error_msg = f"Missing required dataset: {ds_name}"
                errors.append(error_msg)
                print(f"  [ERROR] {error_msg}")
        
        if 'cir_real' not in h5f or 'cir_imag' not in h5f:
            print("\nCRITICAL: Cannot continue without cir_real and cir_imag")
            sys.exit(1)
        
        # ====================================================================
        # Check CIR dimensions
        # ====================================================================
        print("\n" + "-"*70)
        print("CIR DIMENSIONS")
        print("-"*70)
        
        cir_real = h5f['cir_real']
        cir_imag = h5f['cir_imag']
        
        print(f"  cir_real shape: {cir_real.shape}")
        print(f"  cir_imag shape: {cir_imag.shape}")
        
        # Check shapes match
        if cir_real.shape != cir_imag.shape:
            error_msg = "cir_real and cir_imag shapes do not match!"
            errors.append(error_msg)
            print(f"  [ERROR] {error_msg}")
        else:
            print("  [OK] Shapes match")
        
        # Check expected format: [T × M × N_FFT] (real EURECOM format)
        if len(cir_real.shape) != 3:
            error_msg = f"Expected 3D array, got {len(cir_real.shape)}D"
            errors.append(error_msg)
            print(f"  [ERROR] {error_msg}")
        else:
            t, m, n_fft = cir_real.shape
            print(f"\n  Format: [T × M × N_FFT] = [{t} × {m} × {n_fft}]")
            print(f"    T (measurements): {t}")
            print(f"    M (antennas): {m}")
            print(f"    N_FFT (samples per CIR): {n_fft}")
            
            # Expected values
            if n_fft != 4096:
                warning_msg = f"N_FFT = {n_fft}, expected 4096"
                warnings.append(warning_msg)
                print(f"  [WARNING] {warning_msg}")
            
            if m != 4:
                warning_msg = f"M = {m}, expected 4 antennas"
                warnings.append(warning_msg)
                print(f"  [WARNING] {warning_msg}")
        
        # ====================================================================
        # Check data types
        # ====================================================================
        print("\n" + "-"*70)
        print("DATA TYPES")
        print("-"*70)
        
        for ds_name in h5f.keys():
            dtype = h5f[ds_name].dtype
            
            if dtype == np.float64:
                print(f"  [OK] {ds_name}: {dtype} (double)")
            elif dtype == np.int16:
                error_msg = f"{ds_name} is int16, must be float64 (double)!"
                errors.append(error_msg)
                print(f"  [ERROR] {error_msg}")
            else:
                warning_msg = f"{ds_name}: {dtype} (unexpected type)"
                warnings.append(warning_msg)
                print(f"  [WARNING] {warning_msg}")
        
        # ====================================================================
        # Check metadata dimensions
        # ====================================================================
        print("\n" + "-"*70)
        print("METADATA DIMENSIONS")
        print("-"*70)
        
        t = cir_real.shape[0]  # Number of measurements (first dimension)
        
        metadata_fields = ['time', 'lat', 'lon', 'alt', 'local_x', 'local_y']
        
        for field in metadata_fields:
            if field not in h5f:
                continue
            
            shape = h5f[field].shape
            expected = (1, t)
            
            if shape == expected:
                print(f"  [OK] {field}: {shape}")
            else:
                error_msg = f"{field} shape {shape}, expected {expected}"
                errors.append(error_msg)
                print(f"  [ERROR] {error_msg}")
        
        # ====================================================================
        # Check data values (sanity check)
        # ====================================================================
        print("\n" + "-"*70)
        print("DATA SANITY CHECK")
        print("-"*70)
        
        # Load first measurement, first antenna
        # Format is [T × M × N_FFT], so [measurement, antenna, sample]
        I_sample = cir_real[0, 0, :]  # First measurement, first antenna, all samples
        Q_sample = cir_imag[0, 0, :]
        
        magnitude = np.sqrt(I_sample**2 + Q_sample**2)
        peak_idx = np.argmax(magnitude)
        peak_val = magnitude[peak_idx]
        
        print(f"\nFirst measurement, antenna 0:")
        print(f"  I range: [{I_sample.min():.2f}, {I_sample.max():.2f}]")
        print(f"  Q range: [{Q_sample.min():.2f}, {Q_sample.max():.2f}]")
        print(f"  Magnitude peak: {peak_val:.2f} at sample {peak_idx}")
        
        if peak_val == 0:
            error_msg = "Peak magnitude is ZERO! Data may be corrupted."
            errors.append(error_msg)
            print(f"  [ERROR] {error_msg}")
        elif peak_val < 100:
            warning_msg = f"Peak magnitude is very low: {peak_val:.2f}"
            warnings.append(warning_msg)
            print(f"  [WARNING] {warning_msg}")
        else:
            print(f"  [OK] Peak magnitude looks reasonable")
        
        # Check if peak is near center (expected around 2048)
        n_fft = cir_real.shape[2]  # Samples dimension
        expected_center = n_fft // 2
        offset = abs(peak_idx - expected_center)
        
        if offset < 500:
            print(f"  [OK] Peak at {peak_idx} (close to center {expected_center})")
        else:
            warning_msg = f"Peak at {peak_idx}, far from center {expected_center}"
            warnings.append(warning_msg)
            print(f"  [WARNING] {warning_msg}")
    
    # ========================================================================
    # Final report
    # ========================================================================
    print("\n" + "="*70)
    print("VERIFICATION REPORT")
    print("="*70)
    
    if len(errors) == 0 and len(warnings) == 0:
        print("\nSTATUS: PASS")
        print("File is fully compatible with EURECOM format!")
    elif len(errors) == 0:
        print("\nSTATUS: PASS WITH WARNINGS")
        print(f"Found {len(warnings)} warnings:")
        for i, w in enumerate(warnings, 1):
            print(f"  {i}. {w}")
    else:
        print("\nSTATUS: FAIL")
        print(f"Found {len(errors)} errors:")
        for i, e in enumerate(errors, 1):
            print(f"  {i}. {e}")
        if warnings:
            print(f"\nAlso found {len(warnings)} warnings:")
            for i, w in enumerate(warnings, 1):
                print(f"  {i}. {w}")
    
    print("\n" + "="*70 + "\n")
    
    return len(errors) == 0


if __name__ == "__main__":
    
    if len(sys.argv) < 2:
        print("Usage: python verify_eurecom_h5.py <file.h5>")
        sys.exit(1)
    
    try:
        success = verify_eurecom_format(sys.argv[1])
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)