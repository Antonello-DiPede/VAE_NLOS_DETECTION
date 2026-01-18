# Scripts

This directory contains utility scripts for data extraction and format conversion.

## extract_test_raw.py

Extracts the LOS test set indices (generated during model training/evaluation) and creates a standalone `.raw` file containing only those test CIRs. This allows the same test data used for Python model evaluation to be used for C++ inference testing with the FlexRIC xApp.

**Key features:**
- Loads test set indices from `outputs/test_set_indices.json`
- Efficiently extracts CIRs by loading each source file only once
- Maintains original test set order (sorted by global index)
- Outputs EURECOM-compatible `.raw` format
- Includes verification step to ensure data integrity

**Output:**
- `data/raw/los/test_set_los.raw` - Test CIRs in I/Q interleaved format

## raw_to_hdf5_converter.py

Converts `.raw` files (I/Q interleaved int16 format) to EURECOM-compatible HDF5 format for use with C++ applications and FlexRIC.

**Usage:**
```bash
python raw_to_hdf5_converter.py input.raw [output.h5]
```

**Output structure:**
- `cir_real`, `cir_imag`: [T × M × N_FFT] double arrays
- Metadata fields: `time`, `lat`, `lon`, `alt`, `local_x`, `local_y` (zeros if unavailable)
- GZIP compression for efficient storage

**Example:**
```bash
python raw_to_hdf5_converter.py data/raw/los/test_set_los.raw
# Creates: data/raw/los/test_set_los.h5
```