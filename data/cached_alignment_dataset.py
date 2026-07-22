"""In-memory cached alignment dataset for fast cross-modal training."""

from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, BatchSampler


class CachedAlignmentDataset(Dataset):
    """Alignment dataset backed by pre-computed tensors in memory.

    Avoids repeated H5 reads and CXR teacher forward passes.
    Items are returned as (ecg, z_cxr, labels).
    """

    def __init__(
        self,
        ecg: torch.Tensor,
        z_cxr: torch.Tensor,
        labels: torch.Tensor,
        ecg_transform=None,
    ):
        assert len(ecg) == len(z_cxr) == len(labels)
        self.ecg = ecg
        self.z_cxr = z_cxr
        self.labels = labels
        self.ecg_transform = ecg_transform

    def __len__(self) -> int:
        return len(self.ecg)

    def __getitem__(self, idx: int):
        ecg = self.ecg[idx]
        if self.ecg_transform is not None:
            ecg = self.ecg_transform(ecg)
        return ecg, self.z_cxr[idx], self.labels[idx]


class InMemoryPairedBatchSampler(BatchSampler):
    """PairedBatchSampler operating on an in-memory labels tensor."""

    def __init__(self, labels: torch.Tensor, batch_size: int, num_pos_pairs: int = 4):
        self.labels = labels
        self.batch_size = batch_size
        self.num_pos_pairs = num_pos_pairs

        # label -> indices (one-hot -> class index)
        if labels.dim() == 2:
            cls = labels.argmax(dim=1).tolist()
        else:
            cls = labels.tolist()

        self.label_to_indices = {}
        for idx, c in enumerate(cls):
            self.label_to_indices.setdefault(c, []).append(idx)

        self.valid_labels = [k for k, v in self.label_to_indices.items() if len(v) >= 2]
        if len(self.valid_labels) == 0:
            raise ValueError("No label class has enough samples to form positive pairs.")

    def __iter__(self):
        n = len(self)
        for _ in range(n):
            batch = []
            selected_labels = np.random.choice(
                self.valid_labels, size=self.num_pos_pairs, replace=True
            )
            for label in selected_labels:
                pair = np.random.choice(self.label_to_indices[label], size=2, replace=False).tolist()
                batch.extend(pair)
                other_labels = [l for l in self.valid_labels if l != label]
                if other_labels:
                    neg_label = int(np.random.choice(other_labels))
                    neg_idx = int(np.random.choice(self.label_to_indices[neg_label]))
                    batch.append(neg_idx)
            yield batch[: self.batch_size]

    def __len__(self) -> int:
        return len(self.labels) // self.batch_size
