"""Samplers for cross-modal alignment batches."""

import random
from collections import defaultdict

import numpy as np
from torch.utils.data import BatchSampler


class PairedBatchSampler(BatchSampler):
    """
    BatchSampler that builds batches with positive pairs and negatives.

    Each batch contains `num_pos_pairs` positive pairs (2 samples each) plus one
    negative sample per pair. The batch is truncated to `batch_size`.
    """

    def __init__(self, dataset, batch_size: int, num_pos_pairs: int = 4):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_pos_pairs = num_pos_pairs

        self.label_to_indices = defaultdict(list)
        for idx in range(len(dataset)):
            label = tuple(self._get_label(idx).tolist())
            self.label_to_indices[label].append(idx)

        self.valid_labels = [k for k, v in self.label_to_indices.items() if len(v) >= 2]
        if len(self.valid_labels) == 0:
            raise ValueError("No label class has enough samples to form positive pairs.")

    def _get_label(self, idx: int):
        import h5py

        with h5py.File(self.dataset.h5_path, "r") as f:
            label = f[self.dataset.label_key][idx]
        return np.asarray(label)

    def __iter__(self):
        num_batches = len(self)
        for _ in range(num_batches):
            batch = []
            selected_labels = random.choices(self.valid_labels, k=self.num_pos_pairs)
            for label in selected_labels:
                pair = random.sample(self.label_to_indices[label], 2)
                batch.extend(pair)
                other_labels = [l for l in self.valid_labels if l != label]
                if other_labels:
                    neg_label = random.choice(other_labels)
                    neg_idx = random.choice(self.label_to_indices[neg_label])
                    batch.append(neg_idx)
            yield batch[: self.batch_size]

    def __len__(self) -> int:
        return len(self.dataset) // self.batch_size
