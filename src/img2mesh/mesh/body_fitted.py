import numpy as np

from img2mesh.geometry import Boundary
from img2mesh.mesh.base import MeshResult, MeshStrategy


class BodyFittedStrategy(MeshStrategy):
    name = "body-fitted"
    description = (
        "Boundary-conforming mesh: object contour is exactly represented by mesh edges "
        "(gmsh plane surface over the contour polygon); optionally quad-dominant"
    )

    def generate(
        self,
        boundary: Boundary,
        element_size: float,
        scale: float = 1.0,
        quads: bool = False,
        **kwargs,
    ) -> MeshResult:
        try:
            import gmsh
        except ImportError as e:
            raise ImportError(
                "body-fitted mesh type requires the 'gmsh' package: pip install img2mesh[gmsh]"
            ) from e

        if not boundary.outer:
            raise ValueError("no object boundary found in the image")

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("img2mesh")
            loops = []
            for poly in boundary.outer + boundary.holes:
                pts = [gmsh.model.geo.addPoint(float(x), float(y), 0.0, element_size) for x, y in poly]
                lines = [
                    gmsh.model.geo.addLine(pts[i], pts[(i + 1) % len(pts)])
                    for i in range(len(pts))
                ]
                loops.append(gmsh.model.geo.addCurveLoop(lines))
            gmsh.model.geo.addPlaneSurface(loops)
            gmsh.model.geo.synchronize()
            gmsh.model.mesh.setSize(gmsh.model.getEntities(0), element_size)
            if quads:
                gmsh.option.setNumber("Mesh.Algorithm", 8)
                gmsh.option.setNumber("Mesh.RecombineAll", 1)
            else:
                gmsh.option.setNumber("Mesh.Algorithm", 6)
            gmsh.model.mesh.generate(2)

            tags, coords, _ = gmsh.model.mesh.getNodes()
            points = np.array(coords, dtype=float).reshape(-1, 3)[:, :2] * scale
            cells: dict[str, np.ndarray] = {}
            node_map = {int(t): i for i, t in enumerate(tags)}
            for gmsh_type, name in ((2, "triangle"), (3, "quad")):
                etags, enodes = gmsh.model.mesh.getElementsByType(gmsh_type)
                if len(etags) == 0:
                    continue
                enodes = np.array(enodes).reshape(-1, len(enodes) // len(etags))
                cells[name] = np.vectorize(node_map.get)(enodes)
            return MeshResult(
                points=points,
                cells=cells,
                meta={"strategy": self.name, "element_size_px": element_size, "scale": scale, "quads": quads},
            )
        finally:
            gmsh.finalize()
