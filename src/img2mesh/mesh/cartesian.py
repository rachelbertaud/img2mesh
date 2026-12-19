import numpy as np

from img2mesh.geometry import Boundary, point_in_boundary
from img2mesh.mesh.base import MeshResult, MeshStrategy


class CartesianStrategy(MeshStrategy):
    name = "cartesian"
    description = (
        "Structured grid aligned with the image pixels; every cell is labelled "
        "inside/outside the object (pixel-mesh style, no boundary fitting)"
    )

    def generate(
        self,
        boundary: Boundary,
        element_size: float,
        scale: float = 1.0,
        only_inside: bool = False,
        **kwargs,
    ) -> MeshResult:
        w, h = boundary.width, boundary.height
        xs = np.arange(0.0, w + 1e-9, element_size)
        ys = np.arange(0.0, h + 1e-9, element_size)
        nx, ny = len(xs), len(ys)
        ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
        points = np.column_stack([xs[ix].ravel(), ys[iy].ravel()])

        quads = []
        labels = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                n0 = j * nx + i
                quad = [n0, n0 + 1, n0 + nx + 1, n0 + nx]
                cx = (xs[i] + xs[i + 1]) / 2
                cy = (ys[j] + ys[j + 1]) / 2
                inside = point_in_boundary(boundary, cx, cy)
                if only_inside and not inside:
                    continue
                quads.append(quad)
                labels.append(1 if inside else 0)

        return MeshResult(
            points=points * scale,
            cells={"quad": np.array(quads, dtype=np.int64).reshape(-1, 4)},
            cell_labels=np.array(labels, dtype=np.int64),
            meta={"strategy": self.name, "element_size_px": element_size, "scale": scale},
        )
