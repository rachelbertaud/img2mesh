import argparse
import sys

from img2mesh.geometry import mask_to_boundary
from img2mesh.io import write_mesh
from img2mesh.mesh import MESH_TYPES, get_strategy
from img2mesh.scale import pixel_scale
from img2mesh.segmentation import load_image, segment


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="img2mesh",
        description="Turn any image into a 2D computational mesh at the same scale as the image.",
    )
    p.add_argument("input", help="path to the input image (png, jpg, ...)")
    p.add_argument("-o", "--output", required=True, help="output mesh file (.msh, .vtk, .json)")
    p.add_argument(
        "--mesh-type",
        choices=sorted(MESH_TYPES),
        default="body-fitted",
        help="mesh strategy: body-fitted (boundary-conforming), triangular (CDT), "
        "cartesian (pixel grid with inside/outside labels), immersed (Cartesian grid + "
        "Lagrangian boundary markers, IBM-style)",
    )
    p.add_argument("--element-size", type=float, default=5.0, help="target element size in pixels")
    p.add_argument("--threshold", choices=["otsu", "adaptive", "manual"], default="otsu")
    p.add_argument("--threshold-value", type=float, default=None, help="for --threshold manual")
    p.add_argument("--invert", action="store_true", help="object is darker than background")
    p.add_argument("--largest-only", action="store_true", help="keep only the largest object")
    p.add_argument("--tolerance", type=float, default=1.0, help="contour simplification tolerance in px")
    p.add_argument("--physical-width", type=float, default=None,
                 help="physical width of the image (any unit); default 1 px = 1 unit")
    p.add_argument("--quads", action="store_true", help="body-fitted: recombine triangles into quads")
    p.add_argument("--only-inside", action="store_true",
                 help="cartesian/immersed: drop cells outside the object")
    p.add_argument("--marker-spacing", type=float, default=None,
                 help="immersed: spacing of Lagrangian markers in px (default element-size/2)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    img = load_image(args.input)
    mask = segment(
        img,
        method=args.threshold,
        value=args.threshold_value,
        invert=args.invert,
        largest_only=args.largest_only,
    )
    boundary = mask_to_boundary(mask, tolerance=args.tolerance)
    if not boundary.outer:
        print("error: no object found; try --invert or a different --threshold", file=sys.stderr)
        return 1
    scale = pixel_scale(boundary.width, args.physical_width)
    strategy = get_strategy(args.mesh_type)
    kwargs = {}
    if args.mesh_type == "body-fitted":
        kwargs["quads"] = args.quads
    if args.mesh_type in ("cartesian", "immersed"):
        kwargs["only_inside"] = args.only_inside
    if args.mesh_type == "immersed":
        kwargs["marker_spacing"] = args.marker_spacing
    result = strategy.generate(boundary, args.element_size, scale=scale, **kwargs)
    out = write_mesh(result, args.output)
    print(
        f"mesh type   : {args.mesh_type}\n"
        f"image       : {boundary.width}x{boundary.height}px, scale {scale} units/px\n"
        f"points      : {result.n_points}\n"
        f"cells       : {result.n_cells} ({', '.join(f'{t}: {len(c)}' for t, c in result.cells.items())})"
        + (f"\nmarkers     : {len(result.markers)}" if result.markers is not None else "")
        + f"\noutput      : {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
