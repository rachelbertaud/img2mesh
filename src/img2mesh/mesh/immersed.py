import numpy as np

from img2mesh.geometry import Boundary, sample_polygon
from img2mesh.mesh.base import MeshResult, MeshStrategy
from img2mesh.mesh.cartesian import CartesianStrategy


class ImmersedBoundaryStrategy(MeshStrategy):
    name = "immersed"
    description = (
        "Lagrangian / immersed-boundary setup: fixed background Cartesian grid (Eulerian) "
        "plus Lagrangian marker points sampled along the object contour; the mesh does NOT "
        "conform to the boundary (Peskin-style IBM)"
    )

    def generate(
        self,
        boundary: Boundary,
        element_size: float,
        scale: float = 1.0,
        marker_spacing: float | None = None,
        **kwargs,
    ) -> MeshResult:
        ds = marker_spacing if marker_spacing is not None else element_size / 2.0
        background = CartesianStrategy().generate(
            boundary, element_size, scale=1.0, **kwargs
        )
        markers = (
            np.vstack([sample_polygon(p, ds) for p in boundary.outer])
            if boundary.outer
            else np.empty((0, 2))
        )
        return MeshResult(
            points=background.points * scale,
            cells=background.cells,
            cell_labels=background.cell_labels,
            markers=markers * scale,
            meta={
                "strategy": self.name,
                "element_size_px": element_size,
                "marker_spacing_px": ds,
                "scale": scale,
            },
        )
