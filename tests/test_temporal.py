import numpy as np
import torch
import torch.nn.functional as F

from saga_pose.data.temporal import crop_to_crop_grid


def _render(box: np.ndarray, point_xy: tuple[float, float], size: int = 256) -> torch.Tensor:
    """A crop of `box` (source px) with one bright pixel at a source-image point."""
    x0, y0, x1, y1 = box
    u = (point_xy[0] - x0 + 0.5) * size / (x1 - x0) - 0.5
    v = (point_xy[1] - y0 + 0.5) * size / (y1 - y0) - 0.5
    image = torch.zeros(1, 1, size, size)
    image[0, 0, round(v), round(u)] = 1.0
    return image


def _peak(image: torch.Tensor) -> tuple[int, int]:
    flat = int(image.flatten().argmax())
    return flat % image.shape[-1], flat // image.shape[-1]


def test_identity_grid_reproduces_image() -> None:
    box = np.array([100.0, 50.0, 356.0, 306.0])
    image = torch.rand(1, 1, 256, 256)
    out = F.grid_sample(image, crop_to_crop_grid(box, box), align_corners=False)
    assert torch.allclose(out, image, atol=1e-5)


def test_shifted_and_scaled_neighbour_lands_on_same_source_point() -> None:
    current = np.array([100.0, 50.0, 356.0, 306.0])  # 256 px box: 1 crop px = 1 source px
    neighbour = np.array([80.0, 70.0, 592.0, 582.0])  # shifted and twice as large
    point = (200.0, 150.0)
    expected = _peak(_render(current, point))
    warped = F.grid_sample(
        _render(neighbour, point), crop_to_crop_grid(current, neighbour), align_corners=False
    )
    got = _peak(warped)
    assert abs(got[0] - expected[0]) <= 1 and abs(got[1] - expected[1]) <= 1
