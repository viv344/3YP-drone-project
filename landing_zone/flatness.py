"""
Flatness analysis module.

Computes surface normals and local depth variance from a metric depth map
to produce a flatness heatmap for landing zone assessment.
"""

import numpy as np
from scipy.ndimage import uniform_filter


def _meters_per_pixel(altitude_m: float, fov_deg: float, image_width_px: int) -> float:
    """Compute ground sampling distance (meters per pixel) for a nadir camera."""
    fov_rad = np.radians(fov_deg)
    ground_width_m = 2.0 * altitude_m * np.tan(fov_rad / 2.0)
    return ground_width_m / image_width_px


def _mpp_per_row(altitude_m: float, tilt_deg: float, vfov_deg: float, h: int, w: int) -> np.ndarray:
    """
    Compute meters-per-pixel for each row when the camera is tilted.

    With tilt, rows closer to the horizon cover more ground per pixel
    (lower resolution) than rows directly below the drone.

    Returns:
        mpp_rows: (h,) float array of meters-per-pixel per row.
    """
    tilt_rad = np.radians(tilt_deg)
    vfov_rad = np.radians(vfov_deg)

    row_fractions = np.linspace(0.5 / h, 1.0 - 0.5 / h, h)
    angle_offsets = (row_fractions - 0.5) * vfov_rad
    row_angles = tilt_rad + angle_offsets

    # Distance to ground at each row
    cos_angles = np.clip(np.cos(row_angles), 0.05, None)
    dist_per_row = altitude_m / cos_angles

    # Horizontal GSD scales with distance
    hfov_rad = vfov_rad * (w / h)  # approximate hfov from vfov + aspect
    mpp_rows = (2.0 * dist_per_row * np.tan(hfov_rad / 2.0)) / w
    return mpp_rows.astype(np.float32)


def compute_flatness(
    depth_map: np.ndarray,
    altitude_m: float,
    package_radius_m: float = 0.5,
    fov_deg: float = 70.0,
    tilt_deg: float = 0.0,
) -> np.ndarray:
    """
    Compute a flatness heatmap from a metric depth map.

    Combines two signals:
    1. Surface normal alignment — how vertical the surface normal is
       (dot product with the camera/down axis). Catches slopes and ledges.
    2. Local depth variance — how uniform the depth is within a window
       sized to the package footprint. Catches rubble and uneven terrain.

    Args:
        depth_map: HxW float32 metric depth in meters (tilt-corrected)
        altitude_m: drone altitude in meters
        package_radius_m: radius of the package footprint in meters
        fov_deg: camera vertical field of view in degrees
        tilt_deg: camera tilt from vertical in degrees (0 = nadir)

    Returns:
        flatness: HxW float32 array in [0, 1]. 1 = perfectly flat.
    """
    h, w = depth_map.shape

    # --- 1. Surface normal score ---
    dz_dy = np.gradient(depth_map, axis=0)
    dz_dx = np.gradient(depth_map, axis=1)

    # Use center-of-image GSD for normal computation
    if abs(tilt_deg) > 0.5:
        mpp_rows = _mpp_per_row(altitude_m, tilt_deg, fov_deg, h, w)
        mpp = float(np.median(mpp_rows))
    else:
        mpp = _meters_per_pixel(altitude_m, fov_deg, w)

    nx = -dz_dx
    ny = -dz_dy
    nz = np.full_like(nx, mpp)

    norm = np.sqrt(nx**2 + ny**2 + nz**2) + 1e-8
    normal_score = np.clip(nz / norm, 0.0, 1.0)

    # --- 2. Local depth variance score ---
    window_px = max(3, int(2 * package_radius_m / mpp))
    if window_px % 2 == 0:
        window_px += 1

    local_mean = uniform_filter(depth_map, size=window_px, mode="reflect")
    local_sq_mean = uniform_filter(depth_map**2, size=window_px, mode="reflect")
    local_var = np.maximum(local_sq_mean - local_mean**2, 0.0)

    variance_threshold = 0.1  # m^2
    variance_score = np.exp(-local_var / variance_threshold)

    # --- Combine ---
    flatness = normal_score * variance_score
    return flatness.astype(np.float32)
