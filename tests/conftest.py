import cv2
import numpy as np
import pytest


@pytest.fixture(scope="session")
def test_image_path(tmp_path_factory):
    h, w = 200, 200
    img = np.zeros((h, w), np.uint8)
    cv2.circle(img, (100, 100), 60, 255, -1)
    cv2.circle(img, (100, 100), 20, 0, -1)
    path = tmp_path_factory.mktemp("imgs") / "circle.png"
    cv2.imwrite(str(path), img)
    return path


@pytest.fixture(scope="session")
def boundary(test_image_path):
    from img2mesh import load_image, mask_to_boundary, segment

    mask = segment(load_image(test_image_path))
    return mask_to_boundary(mask, tolerance=0.5)
