from img2mesh.mesh.base import MeshResult, MeshStrategy
from img2mesh.mesh.body_fitted import BodyFittedStrategy
from img2mesh.mesh.cartesian import CartesianStrategy
from img2mesh.mesh.immersed import ImmersedBoundaryStrategy
from img2mesh.mesh.triangular import TriangularStrategy

MESH_TYPES: dict[str, type[MeshStrategy]] = {
    BodyFittedStrategy.name: BodyFittedStrategy,
    TriangularStrategy.name: TriangularStrategy,
    CartesianStrategy.name: CartesianStrategy,
    ImmersedBoundaryStrategy.name: ImmersedBoundaryStrategy,
}


def get_strategy(name: str) -> MeshStrategy:
    if name not in MESH_TYPES:
        raise ValueError(
            f"unknown mesh type '{name}'. Choose from: {', '.join(sorted(MESH_TYPES))}"
        )
    return MESH_TYPES[name]()
