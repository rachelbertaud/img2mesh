# img2mesh

Turn **any image** into a **2D computational mesh at the same scale as the image** (1 pixel = 1 unit by default).

Pipeline: `image → segmentation (threshold) → contour extraction → mesh generation → .msh / .vtk / .json`

## Install

```bash
pip install -e .            # core: numpy, opencv, meshio, meshpy (Triangle)
pip install -e '.[gmsh]'    # optional: gmsh backend for the body-fitted mesh type
```

## Usage

```bash
img2mesh photo.png -o mesh.msh --mesh-type body-fitted --element-size 5
```

Useful flags:

| Flag | Meaning |
|---|---|
| `--mesh-type` | one of `body-fitted`, `triangular`, `cartesian`, `immersed` (see below) |
| `--element-size` | target element size in pixels |
| `--threshold` | `otsu` (default), `adaptive`, or `manual` (+ `--threshold-value`) |
| `--invert` | object is darker than the background |
| `--largest-only` | keep only the largest connected object |
| `--physical-width W` | map the image width to physical width `W` (any unit); default 1 px = 1 unit |
| `--quads` | body-fitted: recombine triangles into quads where possible |
| `--only-inside` | cartesian/immersed: drop cells outside the object |
| `--marker-spacing` | immersed: spacing of Lagrangian markers (default `element-size/2`) |

## Mesh types (`--mesh-type`)

The mesh type is a pluggable strategy (`img2mesh.mesh.MESH_TYPES`); add your own by subclassing
`MeshStrategy` and registering it.

- **`body-fitted`** — boundary-conforming mesh (gmsh): the object contour is exactly represented by
  mesh edges. Best when the boundary must be resolved (Dirichlet BCs, moving walls).
- **`triangular`** — unstructured quality triangular mesh (constrained Delaunay via
  Triangle/meshpy) of the object region. Lightweight, no gmsh needed.
- **`cartesian`** — structured grid aligned with the image pixels; each cell is labelled
  inside/outside the object. Cheap, exactly image-scaled, no boundary fitting.
- **`immersed`** — Lagrangian / immersed-boundary (IBM) setup: a fixed Cartesian background grid
  plus Lagrangian marker points sampled along the contour (written to `*.markers.vtk`). The mesh
  does **not** conform to the boundary; the boundary moves through the grid.

## Python API

```python
from img2mesh import load_image, segment, mask_to_boundary, pixel_scale, get_strategy
from img2mesh.io import write_mesh

img = load_image("photo.png")
mask = segment(img, method="otsu")
boundary = mask_to_boundary(mask, tolerance=1.0)
scale = pixel_scale(boundary.width, physical_width=None)
mesh = get_strategy("body-fitted").generate(boundary, element_size=5.0, scale=scale)
write_mesh(mesh, "mesh.msh")
```

## Tests

```bash
pip install -e '.[test]' && pytest
```
