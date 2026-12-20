import numpy as np
import pytest

from img2mesh import get_strategy, load_image, mask_to_boundary, pixel_scale, sample_polygon, segment
from img2mesh.geometry import point_in_boundary


def test_segmentation_finds_circle(test_image_path):
    mask = segment(load_image(test_image_path))
    assert mask.sum() > 0
    ys, xs = np.nonzero(mask)
    r = np.hypot(xs - 100, ys - 100)
    assert r.max() == pytest.approx(60, abs=2)
    assert (r < 20).sum() == 0


def test_boundary_has_outer_and_hole(boundary):
    assert len(boundary.outer) == 1
    assert len(boundary.holes) == 1
    assert boundary.width == 200 and boundary.height == 200


def test_point_in_boundary(boundary):
    assert point_in_boundary(boundary, 100, 100) is False
    assert point_in_boundary(boundary, 100, 155) is True
    assert point_in_boundary(boundary, 5, 5) is False


def test_pixel_scale():
    assert pixel_scale(200) == 1.0
    assert pixel_scale(200, physical_width=50.0) == 0.25


def test_cartesian_mesh(boundary):
    result = get_strategy("cartesian").generate(boundary, element_size=10.0)
    assert "quad" in result.cells
    assert result.cell_labels is not None
    inside = result.cell_labels.sum()
    expected = np.pi * (60**2 - 20**2) / 100
    assert inside == pytest.approx(expected, rel=0.15)


def test_immersed_markers_on_contour(boundary):
    result = get_strategy("immersed").generate(boundary, element_size=10.0)
    assert result.markers is not None and len(result.markers) > 10
    cy = boundary.height - 100
    r = np.hypot(result.markers[:, 0] - 100, result.markers[:, 1] - cy)
    assert np.all(np.abs(r - 60) < 3.0)


def test_triangular_mesh_covers_object(boundary):
    result = get_strategy("triangular").generate(boundary, element_size=8.0)
    assert "triangle" in result.cells
    pts, tris = result.points, result.cells["triangle"]
    area = 0.5 * np.abs(
        (pts[tris[:, 1], 0] - pts[tris[:, 0], 0]) * (pts[tris[:, 2], 1] - pts[tris[:, 0], 1])
        - (pts[tris[:, 2], 0] - pts[tris[:, 0], 0]) * (pts[tris[:, 1], 1] - pts[tris[:, 0], 1])
    ).sum()
    assert area == pytest.approx(np.pi * (60**2 - 20**2), rel=0.05)


def test_body_fitted_gmsh(boundary):
    try:
        import gmsh  # noqa: F401
    except (ImportError, OSError) as e:
        pytest.skip(f"gmsh backend unavailable in this environment: {e}")
    result = get_strategy("body-fitted").generate(boundary, element_size=10.0)
    assert result.n_cells > 0


def test_sample_polygon_spacing():
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    m = sample_polygon(square, 5.0)
    assert len(m) == 8


def test_cli_cartesian(tmp_path, test_image_path):
    from img2mesh.cli import main

    out = tmp_path / "out.vtk"
    rc = main([str(test_image_path), "-o", str(out), "--mesh-type", "cartesian", "--element-size", "10"])
    assert rc == 0 and out.exists()


def test_cli_immersed_writes_markers(tmp_path, test_image_path):
    from img2mesh.cli import main

    out = tmp_path / "out.json"
    rc = main([str(test_image_path), "-o", str(out), "--mesh-type", "immersed", "--element-size", "10"])
    assert rc == 0 and out.exists()
    assert out.with_suffix(".markers.vtk").exists()
