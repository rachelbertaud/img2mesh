def pixel_scale(image_width_px: int, physical_width: float | None = None) -> float:
    if physical_width is None:
        return 1.0
    if physical_width <= 0:
        raise ValueError("physical_width must be positive")
    return physical_width / image_width_px
