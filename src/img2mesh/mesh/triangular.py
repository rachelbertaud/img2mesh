import numpy as np

from img2mesh.geometry import Boundary
from img2mesh.mesh.base import MeshResult, MeshStrategy


class TriangularStrategy(MeshStrategy):
    name = "triangular"
    description = "Unstructured quality triangular (CDT) mesh of the object region via Triangle/meshpy"

    def generate(
        self,
        boundary: Boundary,
        element_size: float,
        scale: float = 1.0,
        min_angle: float = 30.0,
        **kwargs,
    ) -> MeshResult:
        import meshpy.triangle as triangle

        if not boundary.outer:
            raise ValueError("no object boundary found in the image")
        max_area = 0.5 * element_size**2

        mesh = triangle.MeshInfo()
        verts: list[tuple[float, float]] = []
        segs: list[tuple[int, int]] = []
        hole_seeds: list[list[float]] = []
        for poly in boundary.outer + boundary.holes:
            base = len(verts)
            verts.extend((float(x), float(y)) for x, y in poly)
            n = len(poly)
            segs.extend((base + i, base + (i + 1) % n) for i in range(n))
        for h in boundary.holes:
            hole_seeds.append([float(h[:, 0].mean()), float(h[:, 1].mean())])

        mesh.set_points(verts)
        mesh.set_facets(segs)
        if hole_seeds:
            mesh.set_holes(hole_seeds)
        try:
            built = triangle.build(
                mesh,
                min_angle=min_angle,
                max_volume=max_area,
                allow_boundary_steiner=False,
            )
        except TypeError:
            build = getattr(triangle, "build", None) or triangle.Build
            built = build(mesh, f"pq{min_angle}a{max_area}YQ")

        points = np.array([[p[0], p[1]] for p in built.points], dtype=float) * scale
        tris = np.array([[int(v) for v in t] for t in built.elements], dtype=np.int64).reshape(-1, 3)
        return MeshResult(
            points=points,
            cells={"triangle": tris},
            meta={"strategy": self.name, "element_size_px": element_size, "scale": scale},
        )
