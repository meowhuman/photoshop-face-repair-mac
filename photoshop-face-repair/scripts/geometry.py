"""Compare face shapes with rotation and uniform scale in eye-distance units."""
import math
from typing import Any
import cv2
import numpy as np

PROFILE_SLICES = (0.35, 0.55, 0.75, 0.90)


class GeometryError(RuntimeError):
    pass


def normalized_shape(points: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    eyes = points[:2].copy()
    landmarks = points[2:].copy()
    eyes = eyes[np.argsort(eyes[:, 0])]
    eye_vector = eyes[1] - eyes[0]
    ipd = float(np.linalg.norm(eye_vector))
    if ipd <= 1e-6:
        raise GeometryError("Inter-pupillary distance is zero or invalid")

    angle = math.atan2(float(eye_vector[1]), float(eye_vector[0]))
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = np.asarray([[cosine, sine], [-sine, cosine]], dtype=np.float64)
    eye_midpoint = eyes.mean(axis=0)
    normalized = ((landmarks - eye_midpoint) @ rotation.T) / ipd

    low = normalized.min(axis=0)
    high = normalized.max(axis=0)
    width = float(high[0] - low[0])
    height = float(high[1] - low[1])
    if width <= 0 or height <= 0:
        raise GeometryError("Landmark face bounds are degenerate")

    profile_widths: dict[str, float | None] = {}
    chin_y = float(high[1])
    hull = cv2.convexHull(normalized.astype(np.float32)).reshape(-1, 2)
    for fraction in PROFILE_SLICES:
        y = chin_y * fraction
        crossings: list[float] = []
        for index, point_a in enumerate(hull):
            point_b = hull[(index + 1) % len(hull)]
            y_a, y_b = float(point_a[1]), float(point_b[1])
            x_a, x_b = float(point_a[0]), float(point_b[0])
            if abs(y_a - y_b) < 1e-8:
                if abs(y - y_a) < 1e-4:
                    crossings.extend((x_a, x_b))
                continue
            if min(y_a, y_b) <= y <= max(y_a, y_b):
                ratio = (y - y_a) / (y_b - y_a)
                crossings.append(x_a + ratio * (x_b - x_a))
        width_at_slice = max(crossings) - min(crossings) if len(crossings) >= 2 else None
        profile_widths[f"{fraction:.2f}"] = (
            round(float(width_at_slice), 6) if width_at_slice is not None else None
        )

    metrics = {
        "face_width_over_ipd": round(width, 6),
        "face_height_over_ipd": round(height, 6),
        "face_width_height_ratio": round(width / height, 6),
        "profile_slice_width_over_ipd": profile_widths,
    }
    return normalized, metrics


def compare_shapes(
    target: np.ndarray,
    reference: np.ndarray,
) -> dict[str, Any]:
    target_shape, target_metrics = normalized_shape(target)
    reference_shape, reference_metrics = normalized_shape(reference)
    if target_shape.shape != reference_shape.shape:
        raise GeometryError("Target/reference landmark topology differs")

    point_errors = np.linalg.norm(target_shape - reference_shape, axis=1)
    profile_deltas: dict[str, float | None] = {}
    target_profile = target_metrics["profile_slice_width_over_ipd"]
    reference_profile = reference_metrics["profile_slice_width_over_ipd"]
    for fraction in target_profile:
        left, right = target_profile[fraction], reference_profile[fraction]
        profile_deltas[fraction] = (
            round(abs(left - right), 6) if left is not None and right is not None else None
        )
    available_deltas = [value for value in profile_deltas.values() if value is not None]

    deltas = {
        "face_width_over_ipd": round(
            abs(target_metrics["face_width_over_ipd"] - reference_metrics["face_width_over_ipd"]),
            6,
        ),
        "face_height_over_ipd": round(
            abs(target_metrics["face_height_over_ipd"] - reference_metrics["face_height_over_ipd"]),
            6,
        ),
        "face_width_height_ratio": round(
            abs(
                target_metrics["face_width_height_ratio"]
                - reference_metrics["face_width_height_ratio"]
            ),
            6,
        ),
        "landmark_rms_ipd": round(float(np.sqrt(np.mean(point_errors**2))), 6),
        "landmark_p95_ipd": round(float(np.quantile(point_errors, 0.95)), 6),
        "profile_slice_width_delta_ipd": round(max(available_deltas), 6)
        if available_deltas
        else None,
    }
    return {
        "target_metrics": target_metrics,
        "reference_metrics": reference_metrics,
        "absolute_deltas": deltas,
        "profile_slice_absolute_deltas_ipd": profile_deltas,
    }
