"""Rechunk MIMIC paired H5 files so each sample is its own chunk.

The original files are chunked along the batch dimension, which makes per-sample
reads (as done by PyTorch DataLoader workers) extremely slow. This script writes
new files where ecg/images/labels are chunked per sample, enabling fast random
access.
"""
import argparse
import os

import h5py
import numpy as np


def _sample_chunks(shape, key):
    """Return per-sample chunk shape for known keys, else None."""
    if len(shape) == 0:
        return None
    if key == "ecg":
        return (1,) + shape[1:]
    if key == "images":
        return (1,) + shape[1:]
    if key == "labels":
        return (1,) + shape[1:]
    # Fallback: first axis sample-by-sample, remaining axes fully.
    return (1,) + shape[1:]


def rechunk_file(src: str, dst: str, copy_batch_size: int = 64):
    if os.path.exists(dst):
        print(f"Destination exists, removing: {dst}")
        os.remove(dst)
    print(f"Rechunking {src} -> {dst}")

    with h5py.File(src, "r") as fsrc, h5py.File(dst, "w") as fdst:
        for key in fsrc.keys():
            src_dset = fsrc[key]
            shape = src_dset.shape
            dtype = src_dset.dtype
            chunks = _sample_chunks(shape, key)
            maxshape = (None,) + shape[1:]

            # Create empty chunked dataset.
            dset = fdst.create_dataset(
                key,
                shape=shape,
                dtype=dtype,
                chunks=chunks,
                maxshape=maxshape,
            )
            # Copy attributes.
            for attr_key, attr_val in src_dset.attrs.items():
                dset.attrs[attr_key] = attr_val

            n = shape[0]
            for start in range(0, n, copy_batch_size):
                end = min(start + copy_batch_size, n)
                dset[start:end] = src_dset[start:end]
            print(f"  {key}: shape={shape}, chunks={dset.chunks}")
    print(f"Done: {dst}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Source H5 file")
    parser.add_argument("--dst", required=True, help="Destination H5 file")
    parser.add_argument("--batch-size", type=int, default=64, help="Samples per copy batch")
    args = parser.parse_args()
    rechunk_file(args.src, args.dst, args.batch_size)


if __name__ == "__main__":
    main()
