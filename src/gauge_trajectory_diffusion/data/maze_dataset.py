"""``torch.utils.data`` wrapper over :mod:`maze_samples`."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .maze_samples import MazeSample, load_sample, sample_arrays, scan_samples


class MazeTrajectoryDataset:
    """Minimal map-style dataset; each item is one sample's tensor dictionary.

    It deliberately avoids ``torch.utils.data.Dataset`` inheritance so it can be used
    (and pickled) without importing torch in processes that only inspect metadata.
    """

    def __init__(
        self,
        directories: Sequence[Path] | Path,
        transform: Optional[Callable] = None,
    ) -> None:
        if isinstance(directories, (str, Path)):
            directories = scan_samples(Path(directories))
        self.directories: List[Path] = [Path(d) for d in directories]
        if not self.directories:
            raise FileNotFoundError("no valid pilot samples found")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.directories)

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        sample: MazeSample = load_sample(self.directories[index])
        arrays = sample_arrays(sample)
        if self.transform is not None:
            arrays = self.transform(arrays)
        return arrays


class ResolutionBucketBatchSampler:
    """Yield batches whose maps share ``(height, width, resolution)``.

    ``collate_maze_samples`` stacks occupancy/SDF into one tensor, so a batch cannot mix
    map sizes.  Grouping by shape (and shuffling inside each bucket, then across
    buckets) keeps the stochasticity without ever constructing a mixed batch.
    """

    def __init__(
        self,
        directories: Sequence[Path] | Path,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 20261206,
    ) -> None:
        import json

        if isinstance(directories, (str, Path)):
            directories = scan_samples(Path(directories))
        self.directories = [Path(d) for d in directories]
        if not self.directories:
            raise FileNotFoundError("no samples to bucket")
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0
        self.buckets: Dict[tuple, List[int]] = {}
        for index, directory in enumerate(self.directories):
            meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
            map_meta = meta["map"]
            key = (
                int(map_meta["height"]),
                int(map_meta["width"]),
                round(float(map_meta["resolution_m"]), 9),
            )
            self.buckets.setdefault(key, []).append(index)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return sum(
            len(indices) // self.batch_size if self.drop_last
            else int(np.ceil(len(indices) / self.batch_size))
            for indices in self.buckets.values()
        )

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        batches: List[List[int]] = []
        for key in sorted(self.buckets):
            indices = list(self.buckets[key])
            if self.shuffle:
                indices = [indices[i] for i in rng.permutation(len(indices))]
            for start in range(0, len(indices), self.batch_size):
                chunk = indices[start:start + self.batch_size]
                if len(chunk) == self.batch_size or not self.drop_last:
                    batches.append(chunk)
        if self.shuffle:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        yield from batches
