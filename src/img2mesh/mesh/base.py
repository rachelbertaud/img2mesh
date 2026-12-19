from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from img2mesh.geometry import Boundary


@dataclass
class MeshResult:
    points: np.ndarray
    cells: dict[str, np.ndarray]
    cell_labels: np.ndarray | None = None
    markers: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def n_points(self) -> int:
        return len(self.points)

    @property
    def n_cells(self) -> int:
        return sum(len(c) for c in self.cells.values())


class MeshStrategy(ABC):
    name: str = ""
    description: str = ""

    @abstractmethod
    def generate(
        self,
        boundary: Boundary,
        element_size: float,
        scale: float = 1.0,
        **kwargs,
    ) -> MeshResult:
        ...
