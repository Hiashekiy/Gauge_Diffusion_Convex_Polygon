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
