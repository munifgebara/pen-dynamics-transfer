"""Minimap rendering with configurable stroke width and optional fixed physical scale.

With ``px_per_unit=None`` the geometry is the original per-recording fit. Otherwise every
recording of a task uses the same pixels per tablet unit, its contact bounding box is centred on
the canvas and segments outside the canvas are clipped. Colours come from the unchanged
``surface_segment_signal``.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .dynamic_image import DynamicRenderConfig, surface_segment_signal
from .static_image import StaticRenderConfig, fit_surface_points


def scaled_points(points: np.ndarray, image_size: int, px_per_unit: float) -> np.ndarray:
    surface = points[:, 3] > 0
    x, y = points[:, 1], points[:, 0]
    cx = (x[surface].min() + x[surface].max()) / 2.0
    cy = (y[surface].min() + y[surface].max()) / 2.0
    return np.column_stack((image_size / 2.0 + (x - cx) * px_per_unit,
                            image_size / 2.0 + (y - cy) * px_per_unit))


def render_variant(points: np.ndarray, signals: tuple[str, ...], *, line_width_px: int,
                   px_per_unit: float | None) -> tuple[np.ndarray, float]:
    """RGB minimap and the fraction of contact points outside the canvas."""

    config = DynamicRenderConfig(line_width_px=line_width_px)
    scale = config.antialias_scale
    size = config.image_size * scale
    surface = (points[:-1, 3] > 0) & (points[1:, 3] > 0)
    if not signals:
        colours = np.full((len(surface), 3), 30, dtype=np.uint8)
    else:
        span = config.channel_max - config.channel_min
        values = [surface_segment_signal(points, signal, config) for signal in signals]
        channels = [np.rint(config.channel_min + span * value.normalized).astype(np.uint8) for value in values]
        if len(channels) == 1:
            constant = np.full(len(surface), config.constant_channels[0], dtype=np.uint8)
            channels = [channels[0], constant, constant]
        colours = np.column_stack(channels)
    if px_per_unit is None:
        large = StaticRenderConfig(image_size=size, margin=config.margin * scale, antialias_scale=1,
                                   line_width_px=line_width_px * scale)
        fitted = fit_surface_points(points, large)
    else:
        fitted = scaled_points(points, size, px_per_unit * scale)
    contact = points[:, 3] > 0
    inside = (fitted[:, 0] >= 0) & (fitted[:, 0] < size) & (fitted[:, 1] >= 0) & (fitted[:, 1] < size)
    clipped = float(np.mean(~inside[contact]))
    image = Image.new("RGB", (size, size), config.background_rgb)
    draw = ImageDraw.Draw(image)
    for index in np.flatnonzero(surface):
        draw.line([tuple(fitted[index]), tuple(fitted[index + 1])], fill=tuple(int(v) for v in colours[index]),
                  width=line_width_px * scale)
    image = image.resize((config.image_size, config.image_size), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8), clipped


def render_air_variant(points: np.ndarray, *, contact_width_px: int, air_width_px: int, px_per_unit: float) -> np.ndarray:
    """Fixed-scale minimap that also draws the in-air trajectory.

    Red = in-air speed (in-air segments only), green = position of the segment in the recording
    (all segments), blue = pressure (contact segments only). Unused channels stay at 30; each
    signal uses the same within-recording p05/p95 normalization as the contact encodings.
    Contact strokes are drawn last so they stay on top of in-air movement.
    """

    config = DynamicRenderConfig()
    scale = config.antialias_scale
    size = config.image_size * scale
    x, y, t, state, pressure = points[:, 1], points[:, 0], points[:, 2], points[:, 3] > 0, points[:, 6]
    contact = state[:-1] & state[1:]
    air = ~state[:-1] & ~state[1:]
    dt = np.diff(t)
    span = config.channel_max - config.channel_min

    def normalized(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = np.zeros_like(values, dtype=np.float64)
        if not mask.any():
            return out
        low, high = np.percentile(values[mask], [5, 95])
        out[mask] = 0.5 if high <= low else np.clip((values[mask] - low) / (high - low), 0, 1)
        return out

    speed = np.log1p(np.hypot(np.diff(x), np.diff(y)) / np.where(dt > 0, dt, np.inf))
    red = normalized(speed, air & (dt > 0))
    order = normalized(np.arange(len(dt), dtype=np.float64), contact | air)
    blue = normalized((pressure[:-1] + pressure[1:]) / 2.0, contact)
    colours = np.column_stack([np.where(air, config.channel_min + span * red, config.channel_min),
                               config.channel_min + span * order,
                               np.where(contact, config.channel_min + span * blue, config.channel_min)])
    colours = np.rint(colours).astype(np.uint8)
    fitted = scaled_points(points, size, px_per_unit * scale)
    image = Image.new("RGB", (size, size), config.background_rgb)
    draw = ImageDraw.Draw(image)
    for mask, width in ((air, air_width_px), (contact, contact_width_px)):
        for index in np.flatnonzero(mask):
            draw.line([tuple(fitted[index]), tuple(fitted[index + 1])], fill=tuple(int(v) for v in colours[index]),
                      width=width * scale)
    image = image.resize((config.image_size, config.image_size), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


GLOBAL_SIGNALS = ("speed", "pressure", "altitude", "time")


def segment_values(points: np.ndarray, signal: str) -> tuple[np.ndarray, np.ndarray]:
    """Raw per-segment values on contact segments (speed log1p, mean pressure/altitude, elapsed s)."""

    state = points[:, 3] > 0
    contact = state[:-1] & state[1:]
    dt = np.diff(points[:, 2])
    if signal == "speed":
        valid = contact & (dt > 0)
        step = np.hypot(np.diff(points[:, 1]), np.diff(points[:, 0]))
        values = np.log1p(np.where(valid, step / np.where(dt > 0, dt, 1.0), 0.0))
        return values, valid
    if signal == "time":
        return (points[:-1, 2] - points[0, 2]) / 1000.0, contact
    column = {"pressure": 6, "altitude": 5}[signal]
    return (points[:-1, column] + points[1:, column]) / 2.0, contact


def render_global_variant(points: np.ndarray, signals: tuple[str, str, str], ranges: dict[str, tuple[float, float]],
                          *, line_width_px: int, px_per_unit: float) -> np.ndarray:
    """Fixed-scale RGB minimap whose colours use task-level (cohort) ranges instead of per-recording ones."""

    config = DynamicRenderConfig()
    scale = config.antialias_scale
    size = config.image_size * scale
    state = points[:, 3] > 0
    contact = state[:-1] & state[1:]
    span = config.channel_max - config.channel_min
    channels = []
    for signal in signals:
        values, valid = segment_values(points, signal)
        low, high = ranges[signal]
        unit = np.clip((values - low) / (high - low), 0.0, 1.0) if high > low else np.full_like(values, 0.5)
        channels.append(np.where(valid, config.channel_min + span * unit, config.channel_min))
    colours = np.rint(np.column_stack(channels)).astype(np.uint8)
    fitted = scaled_points(points, size, px_per_unit * scale)
    image = Image.new("RGB", (size, size), config.background_rgb)
    draw = ImageDraw.Draw(image)
    for index in np.flatnonzero(contact):
        draw.line([tuple(fitted[index]), tuple(fitted[index + 1])], fill=tuple(int(v) for v in colours[index]),
                  width=line_width_px * scale)
    image = image.resize((config.image_size, config.image_size), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)
