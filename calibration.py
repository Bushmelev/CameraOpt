"""
Camera calibration from HDF5 image_points without using OpenCV calibration routines.

Expected HDF5 layout:
    image_name    : optional, ignored
    image_points  : float array of shape (N, num_points, 2)

The code solves the same reprojection-error minimization problem with different
optimizers. It is designed so new camera models and optimizers can be added
without changing the experiment runner.

Assumption about calibration target:
    The 2D image_points correspond to a planar checkerboard/grid with known
    layout.

Example:
    python calibration.py \
        --h5 corners_selected_100.hdf5 \
        --square-size 0.05 \
        --methods least_squares least_squares_huber \
        --max-nfev 2000 \
        --out-dir runs/calib_exp_001

Dependencies:
    pip install numpy scipy h5py pandas
    pip install matplotlib  # optional, for saved plots
    pip install jax  # optional, for --minimize-gradient jax
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import os
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

Array = np.ndarray


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------


def setup_logger(out_dir: Path, name: str = "calibration") -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(out_dir / "run.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    file_handler.setLevel(logging.INFO)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    stream_handler.setLevel(logging.INFO)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


# -----------------------------------------------------------------------------
# Data loading and target generation
# -----------------------------------------------------------------------------


def load_hdf5_points(
    hdf5_path: Path,
) -> tuple[np.ndarray, list[str], tuple[int, int], tuple[int, int]]:
    """
    Загружает точки, имена изображений, размер доски и размер изображений из HDF5-файла.

    image_names[i] соответствует image_points[i].
    """
    with h5py.File(hdf5_path, "r") as f:
        image_points = f["image_points"][:]
        image_names = [
            name.decode("utf-8") if isinstance(name, bytes) else name
            for name in f["image_names"][:]
        ]

        board_size = (
            int(f.attrs["cols"]),
            int(f.attrs["rows"]),
        )

        image_size = (
            int(f.attrs["height"]),
            int(f.attrs["width"]),
        )
    return image_points, image_names, board_size, image_size


def make_planar_grid_points(
    pattern_rows: int,
    pattern_cols: int,
    square_size: float,
    order: str = "row-major",
) -> Array:
    """
    Generate object points for a planar calibration target z=0.

    pattern_rows/pattern_cols must match the ordering used to generate image_points.
    For a standard checkerboard, these are usually the number of inner corners.
    """
    if pattern_rows <= 0 or pattern_cols <= 0:
        raise ValueError("pattern_rows and pattern_cols must be positive")
    if square_size <= 0:
        raise ValueError("square_size must be positive")

    if order != "row-major":
        raise NotImplementedError("Only row-major ordering is implemented")

    xs, ys = np.meshgrid(np.arange(pattern_cols), np.arange(pattern_rows))
    obj = np.stack(
        [xs.ravel(), ys.ravel(), np.zeros(pattern_rows * pattern_cols)], axis=1
    )
    return obj.astype(np.float64) * square_size


# -----------------------------------------------------------------------------
# Camera model
# -----------------------------------------------------------------------------


@dataclass
class CameraParams:
    """
    Pinhole camera with Brown-Conrady radial/tangential distortion.

    Intrinsics:
        fx, fy, cx, cy
    Distortion:
        k1, k2, p1, p2, k3
    Extrinsics per view:
        rvecs: shape (num_views, 3), Rodrigues rotation vectors
        tvecs: shape (num_views, 3)
    """

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    p1: float
    p2: float
    k3: float
    rvecs: Array
    tvecs: Array

    def pack(self) -> Array:
        intrinsic = np.array(
            [
                self.fx,
                self.fy,
                self.cx,
                self.cy,
                self.k1,
                self.k2,
                self.p1,
                self.p2,
                self.k3,
            ],
            dtype=np.float64,
        )
        return np.concatenate([intrinsic, self.rvecs.ravel(), self.tvecs.ravel()])

    @classmethod
    def unpack(cls, x: Array, num_views: int) -> "CameraParams":
        x = np.asarray(x, dtype=np.float64)
        expected = 9 + 6 * num_views
        if x.size != expected:
            raise ValueError(
                f"Expected parameter vector of size {expected}, got {x.size}"
            )

        fx, fy, cx, cy, k1, k2, p1, p2, k3 = x[:9]
        offset = 9
        rvecs = x[offset : offset + 3 * num_views].reshape(num_views, 3)
        offset += 3 * num_views
        tvecs = x[offset : offset + 3 * num_views].reshape(num_views, 3)
        return cls(fx, fy, cx, cy, k1, k2, p1, p2, k3, rvecs, tvecs)

    def to_jsonable(self) -> dict:
        return {
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "k1": float(self.k1),
            "k2": float(self.k2),
            "p1": float(self.p1),
            "p2": float(self.p2),
            "k3": float(self.k3),
            "rvecs": self.rvecs.tolist(),
            "tvecs": self.tvecs.tolist(),
        }


def _safe_projective_z(z: Array, eps: float = 1e-12) -> Array:
    """Avoid division by zero without flattening all negative depths to +eps."""
    return np.where(np.abs(z) < eps, np.where(z >= 0.0, eps, -eps), z)


def project_points(object_points: Array, params: CameraParams, view_idx: int) -> Array:
    """
    Project 3D object points into image plane.

    For each world point X:
        X_c = R_i X + t_i
        x = X_c / Z_c
        r^2 = x^2 + y^2
        radial = 1 + k1 r^2 + k2 r^4 + k3 r^6
        x_d = x radial + 2 p1 x y + p2 (r^2 + 2 x^2)
        y_d = y radial + p1 (r^2 + 2 y^2) + 2 p2 x y
        u = fx x_d + cx
        v = fy y_d + cy
    """
    rvec = params.rvecs[view_idx]
    tvec = params.tvecs[view_idx]

    R = Rotation.from_rotvec(rvec).as_matrix()
    camera_points = object_points @ R.T + tvec[None, :]

    z = camera_points[:, 2]
    z_safe = _safe_projective_z(z)
    x = camera_points[:, 0] / z_safe
    y = camera_points[:, 1] / z_safe

    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2

    radial = 1.0 + params.k1 * r2 + params.k2 * r4 + params.k3 * r6
    x_dist = x * radial + 2.0 * params.p1 * x * y + params.p2 * (r2 + 2.0 * x * x)
    y_dist = y * radial + params.p1 * (r2 + 2.0 * y * y) + 2.0 * params.p2 * x * y

    u = params.fx * x_dist + params.cx
    v = params.fy * y_dist + params.cy
    return np.stack([u, v], axis=1)


def project_points_all_views(object_points: Array, params: CameraParams) -> Array:
    """Project object points for every view, returning shape (num_views, num_points, 2)."""
    rotations = Rotation.from_rotvec(params.rvecs).as_matrix()
    camera_points = np.einsum("pk,vck->vpc", object_points, rotations)
    camera_points = camera_points + params.tvecs[:, None, :]

    z = camera_points[:, :, 2]
    z_safe = _safe_projective_z(z)
    x = camera_points[:, :, 0] / z_safe
    y = camera_points[:, :, 1] / z_safe

    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2

    radial = 1.0 + params.k1 * r2 + params.k2 * r4 + params.k3 * r6
    x_dist = x * radial + 2.0 * params.p1 * x * y + params.p2 * (r2 + 2.0 * x * x)
    y_dist = y * radial + params.p1 * (r2 + 2.0 * y * y) + 2.0 * params.p2 * x * y

    u = params.fx * x_dist + params.cx
    v = params.fy * y_dist + params.cy
    return np.stack([u, v], axis=2)


def residual_vector(
    packed_params: Array,
    object_points: Array,
    image_points: Array,
    distortion_weight: float = 0.0,
) -> Array:
    """Flattened reprojection residuals for all views."""
    num_views = image_points.shape[0]
    params = CameraParams.unpack(packed_params, num_views)

    pred = project_points_all_views(object_points, params)
    res = (pred - image_points).ravel()

    # Optional weak regularization for distortion to stabilize difficult starts.
    if distortion_weight > 0:
        distortion = np.array([params.k1, params.k2, params.p1, params.p2, params.k3])
        res = np.concatenate([res, math.sqrt(distortion_weight) * distortion])

    return res


def objective_sse(
    packed_params: Array,
    object_points: Array,
    image_points: Array,
    distortion_weight: float = 0.0,
) -> float:
    res = residual_vector(packed_params, object_points, image_points, distortion_weight)
    return 0.5 * float(np.dot(res, res))


class JaxCalibrationBackend:
    """JAX objective/gradient backend for scalar optimizers."""

    def __init__(
        self,
        object_points: Array,
        image_points: Array,
        distortion_weight: float = 0.0,
    ):
        try:
            from jax import config

            config.update("jax_enable_x64", True)
            import jax
            import jax.numpy as jnp
        except Exception as exc:
            raise RuntimeError(
                "JAX backend requested but jax is not importable. Install it with "
                "`pip install jax` or use finite-difference derivatives."
            ) from exc

        self.jax = jax
        self.jnp = jnp
        self.object_points = jnp.asarray(object_points, dtype=jnp.float64)
        self.image_points = jnp.asarray(image_points, dtype=jnp.float64)
        self.distortion_weight = float(distortion_weight)
        self.num_views = int(image_points.shape[0])
        self._value_and_grad = jax.jit(jax.value_and_grad(self._objective))
        jacobian = jax.jacfwd(self._residual_vector)

        def residual_and_jacobian(packed_params):
            return self._residual_vector(packed_params), jacobian(packed_params)

        self._residual_and_jacobian = jax.jit(residual_and_jacobian)

    def _unpack(self, packed_params):
        intr = packed_params[:9]
        offset = 9
        rvecs = packed_params[offset : offset + 3 * self.num_views].reshape(
            self.num_views, 3
        )
        offset += 3 * self.num_views
        tvecs = packed_params[offset : offset + 3 * self.num_views].reshape(
            self.num_views, 3
        )
        return intr, rvecs, tvecs

    def _rotvecs_to_matrices(self, rvecs):
        jnp = self.jnp
        theta2 = jnp.sum(rvecs * rvecs, axis=1)
        theta = jnp.sqrt(theta2)
        small = theta2 < 1e-12

        theta_safe = jnp.where(small, 1.0, theta)
        theta2_safe = jnp.where(small, 1.0, theta2)

        a_direct = jnp.sin(theta) / theta_safe
        b_direct = (1.0 - jnp.cos(theta)) / theta2_safe

        a_taylor = 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0
        b_taylor = 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0

        a = jnp.where(small, a_taylor, a_direct)
        b = jnp.where(small, b_taylor, b_direct)

        wx, wy, wz = rvecs[:, 0], rvecs[:, 1], rvecs[:, 2]
        zeros = jnp.zeros_like(wx)
        skew = jnp.stack(
            [
                zeros,
                -wz,
                wy,
                wz,
                zeros,
                -wx,
                -wy,
                wx,
                zeros,
            ],
            axis=1,
        ).reshape((-1, 3, 3))

        eye = jnp.eye(3, dtype=rvecs.dtype)[None, :, :]
        return eye + a[:, None, None] * skew + b[:, None, None] * (skew @ skew)

    def _residual_vector(self, packed_params):
        jnp = self.jnp
        intr, rvecs, tvecs = self._unpack(packed_params)
        fx, fy, cx, cy, k1, k2, p1, p2, k3 = intr

        rotations = self._rotvecs_to_matrices(rvecs)
        camera_points = jnp.einsum("pk,vck->vpc", self.object_points, rotations)
        camera_points = camera_points + tvecs[:, None, :]

        z = camera_points[:, :, 2]
        eps = 1e-12
        z_safe = jnp.where(jnp.abs(z) < eps, jnp.where(z >= 0.0, eps, -eps), z)

        x = camera_points[:, :, 0] / z_safe
        y = camera_points[:, :, 1] / z_safe

        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2

        radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        x_dist = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        y_dist = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

        u = fx * x_dist + cx
        v = fy * y_dist + cy
        pred = jnp.stack([u, v], axis=2)
        res = (pred - self.image_points).ravel()

        if self.distortion_weight > 0:
            distortion = intr[4:9]
            res = jnp.concatenate(
                [res, jnp.sqrt(self.distortion_weight) * distortion]
            )

        return res

    def _objective(self, packed_params):
        res = self._residual_vector(packed_params)
        return 0.5 * self.jnp.dot(res, res)

    def objective_and_grad(self, packed_params: Array) -> Tuple[float, Array]:
        value, grad = self._value_and_grad(
            self.jnp.asarray(packed_params, dtype=self.jnp.float64)
        )
        return float(value), np.asarray(grad, dtype=np.float64)

    def residual_and_jacobian(self, packed_params: Array) -> Tuple[Array, Array]:
        residual, jacobian = self._residual_and_jacobian(
            self.jnp.asarray(packed_params, dtype=self.jnp.float64)
        )
        return (
            np.asarray(residual, dtype=np.float64),
            np.asarray(jacobian, dtype=np.float64),
        )


def reprojection_metrics_from_residuals(res: Array) -> dict:
    """Compute presentation metrics from flattened 2D reprojection residuals."""
    res = np.asarray(res, dtype=np.float64)
    errors = res.reshape(-1, 2)
    norms = np.linalg.norm(errors, axis=1)
    return {
        "rmse_px": float(np.sqrt(np.mean(np.sum(errors * errors, axis=1)))),
        "mean_abs_px": float(np.mean(norms)),
        "median_abs_px": float(np.median(norms)),
        "max_abs_px": float(np.max(norms)),
        "sse": float(0.5 * np.dot(res, res)),
        "num_residuals": int(res.size),
    }


def reprojection_metrics(
    packed_params: Array, object_points: Array, image_points: Array
) -> dict:
    res = residual_vector(
        packed_params, object_points, image_points, distortion_weight=0.0
    )
    return reprojection_metrics_from_residuals(res)


def per_view_reprojection_metrics(
    packed_params: Array,
    object_points: Array,
    image_points: Array,
    image_names: Optional[List[str]] = None,
) -> List[dict]:
    num_views = image_points.shape[0]
    params = CameraParams.unpack(packed_params, num_views)
    pred = project_points_all_views(object_points, params)
    errors = np.linalg.norm(pred - image_points, axis=2)

    rows = []
    for view_idx in range(num_views):
        view_errors = errors[view_idx]
        row = {
            "view_idx": view_idx,
            "image_name": image_names[view_idx] if image_names is not None else "",
            "rmse_px": float(np.sqrt(np.mean(view_errors * view_errors))),
            "mean_abs_px": float(np.mean(view_errors)),
            "median_abs_px": float(np.median(view_errors)),
            "max_abs_px": float(np.max(view_errors)),
        }
        rows.append(row)

    return rows


# -----------------------------------------------------------------------------
# Initialization
# -----------------------------------------------------------------------------


def estimate_initial_intrinsics(
    image_points: Array,
    image_width: Optional[int],
    image_height: Optional[int],
) -> Tuple[float, float, float, float]:
    """
    Simple robust initial guess.

    Without image size, principal point is estimated from detected points.
    Focal length is initialized from the larger image dimension or the point span.
    """
    all_pts = image_points.reshape(-1, 2)

    if image_width is not None and image_height is not None:
        cx = image_width / 2.0
        cy = image_height / 2.0
        f = 1.2 * max(image_width, image_height)
    else:
        mn = all_pts.min(axis=0)
        mx = all_pts.max(axis=0)
        cx, cy = 0.5 * (mn + mx)
        f = 2.0 * max(mx[0] - mn[0], mx[1] - mn[1])

    return float(f), float(f), float(cx), float(cy)


def estimate_homography_dlt(object_points: Array, image_points: Array) -> Array:
    """
    Estimate homography H from planar object points (X, Y, 1)
    to image points (u, v, 1).

    Convention:
        [u, v, 1]^T ~ H [X, Y, 1]^T

    H is stored in the usual row-major matrix form:
        H = [[h11, h12, h13],
             [h21, h22, h23],
             [h31, h32, h33]]
    """
    xy = object_points[:, :2]
    uv = image_points

    A = []

    for (X, Y), (u, v) in zip(xy, uv):
        # X^T H1 - u X^T H3 = 0
        A.append(
            [
                X,
                Y,
                1.0,
                0.0,
                0.0,
                0.0,
                -u * X,
                -u * Y,
                -u,
            ]
        )

        # -X^T H2 + v X^T H3 = 0
        A.append(
            [
                0.0,
                0.0,
                0.0,
                -X,
                -Y,
                -1.0,
                v * X,
                v * Y,
                v,
            ]
        )

    A = np.asarray(A, dtype=np.float64)

    _, _, vh = np.linalg.svd(A)
    H = vh[-1].reshape(3, 3)

    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]

    return H


def _v_ij(H: Array, i: int, j: int) -> Array:
    h = H.T
    hi = h[i]
    hj = h[j]

    return np.array(
        [
            hi[0] * hj[0],
            hi[0] * hj[1] + hi[1] * hj[0],
            hi[1] * hj[1],
            hi[2] * hj[0] + hi[0] * hj[2],
            hi[2] * hj[1] + hi[1] * hj[2],
            hi[2] * hj[2],
        ],
        dtype=np.float64,
    )


def estimate_intrinsics_zhang(
    homographies: List[Array],
) -> Tuple[float, float, float, float]:
    """
    Estimate fx, fy, cx, cy from homographies using Zhang's method.

    Important:
        The null-space vector b is defined up to scale and sign.
        Therefore absolute thresholds like abs(denom) < 1e-12 are dangerous.
    """
    if len(homographies) < 3:
        raise ValueError("Need at least 3 homographies for Zhang initialization")

    V = []

    for H in homographies:
        # H is defined up to scale. This normalization is okay for numerical stability.
        if abs(H[2, 2]) > 1e-12:
            H = H / H[2, 2]

        V.append(_v_ij(H, 0, 1))
        V.append(_v_ij(H, 0, 0) - _v_ij(H, 1, 1))

    V = np.asarray(V, dtype=np.float64)

    _, _, vh = np.linalg.svd(V)
    b0 = vh[-1]

    last_error = None

    # b and -b are both valid.
    for sign in (1.0, -1.0):
        b = sign * b0

        B11, B12, B22, B13, B23, B33 = b

        denom = B11 * B22 - B12 * B12

        try:
            if abs(B11) < np.finfo(float).eps:
                raise ValueError(f"B11 is too small: {B11}")

            if abs(denom) < np.finfo(float).eps:
                raise ValueError(
                    f"Degenerate or nearly singular B: "
                    f"denom={denom}, "
                    f"B11={B11}, B12={B12}, B22={B22}"
                )

            cy = (B12 * B13 - B11 * B23) / denom

            lambda_ = B33 - (B13 * B13 + cy * (B12 * B13 - B11 * B23)) / B11

            fx2 = lambda_ / B11
            fy2 = lambda_ * B11 / denom

            if lambda_ <= 0:
                raise ValueError(f"lambda is non-positive: {lambda_}")

            if fx2 <= 0 or fy2 <= 0:
                raise ValueError(
                    f"Negative focal squared: fx2={fx2}, fy2={fy2}, "
                    f"lambda={lambda_}, B11={B11}, denom={denom}"
                )

            fx = math.sqrt(fx2)
            fy = math.sqrt(fy2)

            gamma = -B12 * fx * fx * fy / lambda_
            cx = gamma * cy / fy - B13 * fx * fx / lambda_

            vals = np.array([fx, fy, cx, cy], dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"Non-finite intrinsics: {vals}")

            return float(fx), float(fy), float(cx), float(cy)

        except Exception as exc:
            last_error = exc

    raise ValueError(f"Invalid Zhang initialization for both signs: {last_error}")


def extrinsics_from_homography(
    H: Array,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> Tuple[Array, Array]:
    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    K_inv = np.linalg.inv(K)

    # H is defined up to arbitrary sign. Choose sign so initial tz is positive.
    if (K_inv @ H[:, 2])[2] < 0:
        H = -H

    kh1 = K_inv @ H[:, 0]
    kh2 = K_inv @ H[:, 1]
    kh3 = K_inv @ H[:, 2]

    norm1 = np.linalg.norm(kh1)
    norm2 = np.linalg.norm(kh2)

    if norm1 < 1e-12 or norm2 < 1e-12:
        raise ValueError("Degenerate homography: cannot recover extrinsics")

    scale = 2.0 / (norm1 + norm2)

    r1 = scale * kh1
    r2 = scale * kh2
    r3 = np.cross(r1, r2)
    t = scale * kh3

    R_approx = np.column_stack([r1, r2, r3])

    U, _, Vt = np.linalg.svd(R_approx)
    R = U @ Vt

    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt

    rvec = Rotation.from_matrix(R).as_rotvec()

    return rvec.astype(np.float64), t.astype(np.float64)


def valid_intrinsics(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    image_width: Optional[int],
    image_height: Optional[int],
) -> bool:
    values = np.array([fx, fy, cx, cy], dtype=np.float64)

    if not np.all(np.isfinite(values)):
        return False

    if fx <= 0 or fy <= 0:
        return False

    if image_width is not None and image_height is not None:
        max_dim = max(image_width, image_height)

        if not (0.05 * max_dim <= fx <= 20.0 * max_dim):
            return False

        if not (0.05 * max_dim <= fy <= 20.0 * max_dim):
            return False

        if not (-0.5 * image_width <= cx <= 1.5 * image_width):
            return False

        if not (-0.5 * image_height <= cy <= 1.5 * image_height):
            return False

    return True


def make_initial_params(
    object_points: Array,
    image_points: Array,
    image_width: Optional[int],
    image_height: Optional[int],
) -> CameraParams:
    homographies = []

    for i in range(image_points.shape[0]):
        H = estimate_homography_dlt(object_points, image_points[i])
        homographies.append(H)

    try:
        fx, fy, cx, cy = estimate_intrinsics_zhang(homographies)

        if not valid_intrinsics(fx, fy, cx, cy, image_width, image_height):
            raise ValueError(
                f"Invalid Zhang intrinsics: fx={fx}, fy={fy}, cx={cx}, cy={cy}"
            )

    except Exception:
        fx, fy, cx, cy = estimate_initial_intrinsics(
            image_points,
            image_width,
            image_height,
        )

    rvecs = np.zeros((image_points.shape[0], 3), dtype=np.float64)
    tvecs = np.zeros((image_points.shape[0], 3), dtype=np.float64)

    for i, H in enumerate(homographies):
        try:
            rvec, tvec = extrinsics_from_homography(H, fx, fy, cx, cy)
            rvecs[i] = rvec
            tvecs[i] = tvec
        except Exception:
            # fallback per view
            rvecs[i] = np.zeros(3)
            tvecs[i] = np.array([0.0, 0.0, 1.0])

    return CameraParams(
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        k1=0.0,
        k2=0.0,
        p1=0.0,
        p2=0.0,
        k3=0.0,
        rvecs=rvecs,
        tvecs=tvecs,
    )


def make_bounds(
    num_views: int,
    image_width: Optional[int],
    image_height: Optional[int],
) -> Tuple[Array, Array]:
    """
    Bounds for optimizers that support them.

    Must match CameraParams.pack() layout:
        intrinsics, all rvecs, all tvecs
    """
    if image_width is not None and image_height is not None:
        max_dim = max(image_width, image_height)
        fx_min, fx_max = 0.05 * max_dim, 20.0 * max_dim
        fy_min, fy_max = 0.05 * max_dim, 20.0 * max_dim
        cx_min, cx_max = -0.5 * image_width, 1.5 * image_width
        cy_min, cy_max = -0.5 * image_height, 1.5 * image_height
    else:
        fx_min, fx_max = 1e-3, 1e6
        fy_min, fy_max = 1e-3, 1e6
        cx_min, cx_max = -1e6, 1e6
        cy_min, cy_max = -1e6, 1e6

    lower_intr = np.array(
        [fx_min, fy_min, cx_min, cy_min, -5.0, -5.0, -1.0, -1.0, -5.0],
        dtype=np.float64,
    )
    upper_intr = np.array(
        [fx_max, fy_max, cx_max, cy_max, 5.0, 5.0, 1.0, 1.0, 5.0],
        dtype=np.float64,
    )

    lower_rvecs = np.tile(
        np.array([-np.pi, -np.pi, -np.pi], dtype=np.float64), num_views
    )
    upper_rvecs = np.tile(np.array([np.pi, np.pi, np.pi], dtype=np.float64), num_views)

    lower_tvecs = np.tile(np.array([-1e4, -1e4, 1e-6], dtype=np.float64), num_views)
    upper_tvecs = np.tile(np.array([1e4, 1e4, 1e4], dtype=np.float64), num_views)

    lower = np.concatenate([lower_intr, lower_rvecs, lower_tvecs])
    upper = np.concatenate([upper_intr, upper_rvecs, upper_tvecs])

    return lower, upper


# -----------------------------------------------------------------------------
# Optimizer abstraction
# -----------------------------------------------------------------------------


@dataclass
class CalibrationResult:
    method: str
    success: bool
    message: str
    time_sec: float
    nfev: Optional[int]
    nit: Optional[int]
    raw_status: Optional[int]
    optimality: Optional[float]
    fun_calls_observed: Optional[int]
    jac_calls_observed: Optional[int]
    jax_evals_observed: Optional[int]
    final_objective: float
    metrics: dict
    params: dict


class CalibrationSolver(ABC):
    name: str

    @abstractmethod
    def solve(
        self,
        x0: Array,
        object_points: Array,
        image_points: Array,
        bounds: Tuple[Array, Array],
        logger: logging.Logger,
        distortion_weight: float,
    ) -> Tuple[Array, dict]:
        raise NotImplementedError


def make_jac_sparsity(
    num_views: int,
    num_points: int,
    distortion_weight: float = 0.0,
) -> "lil_matrix":
    """
    Sparsity pattern for calibration residuals.

    Parameter layout:
        0:9                       intrinsics + distortion
        9 : 9 + 3*num_views        rvecs
        9 + 3*num_views : end      tvecs

    Residual layout:
        for each view i:
            2*num_points residuals
    """
    num_params = 9 + 6 * num_views

    num_reproj_residuals = 2 * num_views * num_points
    num_reg_residuals = 5 if distortion_weight > 0 else 0
    num_residuals = num_reproj_residuals + num_reg_residuals

    S = lil_matrix((num_residuals, num_params), dtype=int)

    for view_idx in range(num_views):
        row_start = 2 * num_points * view_idx
        row_end = row_start + 2 * num_points

        # Все residuals этого изображения зависят от intrinsics/distortion.
        S[row_start:row_end, 0:9] = 1

        # rvec конкретного изображения.
        r_start = 9 + 3 * view_idx
        r_end = r_start + 3
        S[row_start:row_end, r_start:r_end] = 1

        # tvec конкретного изображения.
        t_start = 9 + 3 * num_views + 3 * view_idx
        t_end = t_start + 3
        S[row_start:row_end, t_start:t_end] = 1

    if distortion_weight > 0:
        # Последние 5 residuals — регуляризация k1,k2,p1,p2,k3.
        reg_row_start = num_reproj_residuals

        # Индексы distortion-параметров в x:
        # fx fy cx cy k1 k2 p1 p2 k3
        # 0  1  2  3  4  5  6  7  8
        for j, param_idx in enumerate([4, 5, 6, 7, 8]):
            S[reg_row_start + j, param_idx] = 1

    return S.tocsr()


class LeastSquaresSolver(CalibrationSolver):
    name = "least_squares"

    def __init__(
        self,
        loss: str = "linear",
        max_nfev: int = 2000,
        verbose: int = 0,
        x_scale: str | float | Array = "jac",
        jac_backend: str = "finite",
        f_scale: float = 1.0,
        ftol: float = 1e-6,
        xtol: float = 1e-8,
        gtol: float = 1e-8,
    ):
        self.loss = loss
        self.max_nfev = max_nfev
        self.verbose = verbose
        self.x_scale = x_scale
        self.jac_backend = jac_backend
        self.f_scale = f_scale
        self.ftol = ftol
        self.xtol = xtol
        self.gtol = gtol

    def solve(self, x0, object_points, image_points, bounds, logger, distortion_weight):
        call_counter = {"n": 0}
        iteration_counter = {"n": 0}
        jac_counter = {"n": 0}
        jax_eval_counter = {"n": 0}
        jax_cache = {"x": None, "residual": None, "jacobian": None}
        t0 = time.perf_counter()
        num_reprojection_residuals = image_points.size
        initial_residual = residual_vector(
            x0,
            object_points,
            image_points,
            distortion_weight,
        )
        history = [
            {
                "iter": 0,
                "nfev": 0,
                "fun_call": 0,
                "objective": 0.5 * float(np.dot(initial_residual, initial_residual)),
                "time_sec": 0.0,
                **reprojection_metrics_from_residuals(
                    initial_residual[:num_reprojection_residuals]
                ),
            }
        ]

        def fun(x):
            call_counter["n"] += 1

            r = residual_vector(x, object_points, image_points, distortion_weight)
            return r

        jac = "2-point"
        jac_sparsity = None

        if self.jac_backend == "jax-dense":
            jax_backend = JaxCalibrationBackend(
                object_points=object_points,
                image_points=image_points,
                distortion_weight=distortion_weight,
            )

            def eval_jax(x):
                cached_x = jax_cache["x"]
                if cached_x is None or not np.array_equal(x, cached_x):
                    residual, jacobian = jax_backend.residual_and_jacobian(x)
                    jax_cache["x"] = np.array(x, dtype=np.float64, copy=True)
                    jax_cache["residual"] = residual
                    jax_cache["jacobian"] = jacobian
                    jax_eval_counter["n"] += 1
                return jax_cache["residual"], jax_cache["jacobian"]

            def fun(x):
                call_counter["n"] += 1
                r, _ = eval_jax(x)
                return r

            def jac(x):
                jac_counter["n"] += 1
                _, jacobian = eval_jax(x)
                return jacobian

        num_views = image_points.shape[0]
        num_points = image_points.shape[1]

        if self.jac_backend == "finite":
            jac_sparsity = make_jac_sparsity(
                num_views=num_views,
                num_points=num_points,
                distortion_weight=distortion_weight,
            )

            logger.info(
                "least_squares jac_sparsity shape=%s nnz=%d density=%.6f",
                jac_sparsity.shape,
                jac_sparsity.nnz,
                jac_sparsity.nnz / (jac_sparsity.shape[0] * jac_sparsity.shape[1]),
            )
        else:
            num_residuals = residual_vector(
                x0,
                object_points,
                image_points,
                distortion_weight,
            ).size
            dense_jac_mb = num_residuals * x0.size * 8 / 1024**2
            logger.info(
                "least_squares using dense JAX Jacobian shape=(%d, %d) estimated_memory=%.1f MB",
                num_residuals,
                x0.size,
                dense_jac_mb,
            )

        logger.info(
            "least_squares settings: loss=%s max_nfev=%d x_scale=%s jac_backend=%s f_scale=%g ftol=%g xtol=%g gtol=%g",
            self.loss,
            self.max_nfev,
            self.x_scale,
            self.jac_backend,
            self.f_scale,
            self.ftol,
            self.xtol,
            self.gtol,
        )

        def callback(intermediate_result):
            iteration = int(intermediate_result.nit)
            iteration_counter["n"] = iteration
            r = np.asarray(intermediate_result.fun, dtype=np.float64)
            metrics = reprojection_metrics_from_residuals(
                r[:num_reprojection_residuals]
            )
            objective = 0.5 * float(np.dot(r, r))
            if iteration == 1 or iteration % 50 == 0:
                logger.info(
                    "least_squares iter=%d nfev=%d fun_calls=%d objective=%.6g "
                    "rmse_px=%.6f",
                    iteration,
                    int(intermediate_result.nfev),
                    call_counter["n"],
                    objective,
                    metrics["rmse_px"],
                )
            history.append(
                {
                    "iter": iteration,
                    "nfev": int(intermediate_result.nfev),
                    "fun_call": int(call_counter["n"]),
                    "objective": objective,
                    "time_sec": float(time.perf_counter() - t0),
                    **metrics,
                }
            )

        least_squares_kwargs = {
            "bounds": bounds,
            "method": "trf",
            "jac": jac,
            "loss": self.loss,
            "f_scale": self.f_scale,
            "x_scale": self.x_scale,
            "jac_sparsity": jac_sparsity,
            "tr_solver": "lsmr",
            "max_nfev": self.max_nfev,
            "ftol": self.ftol,
            "xtol": self.xtol,
            "gtol": self.gtol,
            "verbose": self.verbose,
        }
        if "callback" in inspect.signature(least_squares).parameters:
            least_squares_kwargs["callback"] = callback
        else:
            logger.warning(
                "SciPy least_squares callback is unavailable; iteration-level "
                "history requires SciPy >= 1.16"
            )

        result = least_squares(fun, x0, **least_squares_kwargs)

        final_residual = residual_vector(
            result.x,
            object_points,
            image_points,
            distortion_weight,
        )
        final_iteration = iteration_counter["n"]
        final_record = {
            "iter": final_iteration,
            "nfev": int(result.nfev),
            "fun_call": int(call_counter["n"]),
            "objective": 0.5 * float(np.dot(final_residual, final_residual)),
            "time_sec": float(time.perf_counter() - t0),
            **reprojection_metrics_from_residuals(
                final_residual[:num_reprojection_residuals]
            ),
        }
        if history and history[-1]["iter"] == final_record["iter"]:
            history[-1] = final_record
        else:
            history.append(final_record)

        info = {
            "success": bool(result.success),
            "message": str(result.message),
            "nfev": int(result.nfev),
            "nit": final_iteration,
            "objective": float(result.cost),
            "raw_status": int(result.status),
            "optimality": float(result.optimality),
            "fun_calls_observed": int(call_counter["n"]),
            "jac_calls_observed": int(jac_counter["n"]),
            "jax_evals_observed": int(jax_eval_counter["n"]),
            "history": history,
        }
        return result.x, info


class MinimizeSolver(CalibrationSolver):
    """L-BFGS-B wrapper around scipy.optimize.minimize."""

    def __init__(
        self,
        method: str,
        maxiter: int = 1000,
        maxfun: Optional[int] = None,
        gradient_backend: str = "finite",
        log_every: int = 10,
        scale_mode: str = "x0",
        lbfgsb_ftol: float = 1e-12,
        lbfgsb_gtol: float = 1e-8,
        lbfgsb_maxcor: int = 20,
        lbfgsb_maxls: int = 50,
    ):
        if method != "L-BFGS-B":
            raise ValueError(f"Unsupported minimize method: {method}")
        self.name = method.lower().replace("-", "")
        self.method = method
        self.maxiter = maxiter
        self.maxfun = maxfun
        self.gradient_backend = gradient_backend
        self.log_every = log_every
        self.scale_mode = scale_mode
        self.lbfgsb_ftol = lbfgsb_ftol
        self.lbfgsb_gtol = lbfgsb_gtol
        self.lbfgsb_maxcor = lbfgsb_maxcor
        self.lbfgsb_maxls = lbfgsb_maxls

    def solve(self, x0, object_points, image_points, bounds, logger, distortion_weight):
        iteration = {"i": 0}
        objective_calls = {"n": 0}
        t0 = time.perf_counter()
        scale = make_first_order_scale(x0, self.scale_mode)
        y0 = x0 / scale
        initial_objective = objective_sse(
            x0,
            object_points,
            image_points,
            distortion_weight,
        )
        history = [
            {
                "iter": 0,
                "objective": initial_objective,
                "time_sec": 0.0,
                **reprojection_metrics(x0, object_points, image_points),
            }
        ]

        def unpack(y):
            return y * scale

        def obj(y):
            objective_calls["n"] += 1
            return objective_sse(
                unpack(y),
                object_points,
                image_points,
                distortion_weight,
            )

        objective = obj
        jac = None

        if self.gradient_backend == "jax":
            jax_backend = JaxCalibrationBackend(
                object_points=object_points,
                image_points=image_points,
                distortion_weight=distortion_weight,
            )

            def obj_and_grad(y):
                objective_calls["n"] += 1
                value, grad_x = jax_backend.objective_and_grad(unpack(y))
                return value, grad_x * scale

            objective = obj_and_grad
            jac = True

        def callback(yk):
            iteration["i"] += 1
            if iteration["i"] % self.log_every == 0:
                val = obj(yk)
                xk = unpack(yk)
                metrics = reprojection_metrics(xk, object_points, image_points)
                logger.info(
                    "%s iter=%d objective=%.6g rmse_px=%.6f",
                    self.method,
                    iteration["i"],
                    val,
                    metrics["rmse_px"],
                )
                history.append(
                    {
                        "iter": iteration["i"],
                        "objective": val,
                        "time_sec": float(time.perf_counter() - t0),
                        **metrics,
                    }
                )

        if self.maxfun is None:
            if self.gradient_backend == "jax":
                maxfun = max(15000, 2 * (self.maxiter + 1))
            else:
                maxfun = max(15000, 2 * (self.maxiter + 1) * (x0.size + 1))
        else:
            maxfun = self.maxfun

        options = {
            "maxiter": self.maxiter,
            "maxfun": maxfun,
            "ftol": self.lbfgsb_ftol,
            "gtol": self.lbfgsb_gtol,
            "maxcor": self.lbfgsb_maxcor,
            "maxls": self.lbfgsb_maxls,
        }
        logger.info(
            "%s settings: maxiter=%d maxfun=%d num_params=%d "
            "gradient_backend=%s scale_mode=%s ftol=%g gtol=%g maxcor=%d maxls=%d",
            self.method,
            self.maxiter,
            maxfun,
            x0.size,
            self.gradient_backend,
            self.scale_mode,
            self.lbfgsb_ftol,
            self.lbfgsb_gtol,
            self.lbfgsb_maxcor,
            self.lbfgsb_maxls,
        )

        lo, hi = bounds
        scipy_bounds = list(zip(lo / scale, hi / scale))

        result = minimize(
            objective,
            y0,
            method=self.method,
            jac=jac,
            bounds=scipy_bounds,
            callback=callback,
            options=options,
        )

        final_iteration = int(result.nit) if hasattr(result, "nit") else iteration["i"]
        final_x = unpack(result.x)
        final_record = {
            "iter": final_iteration,
            "objective": float(result.fun),
            "time_sec": float(time.perf_counter() - t0),
            **reprojection_metrics(final_x, object_points, image_points),
        }
        if history and history[-1]["iter"] == final_iteration:
            history[-1] = final_record
        else:
            history.append(final_record)

        info = {
            "success": bool(result.success),
            "message": str(result.message),
            "nfev": int(result.nfev) if hasattr(result, "nfev") else None,
            "nit": final_iteration,
            "raw_status": int(result.status) if hasattr(result, "status") else None,
            "objective": float(result.fun),
            "fun_calls_observed": int(objective_calls["n"]),
            "history": history,
        }
        return final_x, info


def make_first_order_scale(x0: Array, mode: str) -> Array:
    if mode == "unit":
        return np.ones_like(x0, dtype=np.float64)
    if mode == "x0":
        return np.maximum(np.abs(x0), 1.0).astype(np.float64)
    raise ValueError(f"Unsupported first-order scale mode: {mode}")


class GradientDescentSolver(CalibrationSolver):
    name = "gradient_descent"

    def __init__(
        self,
        optimizer: str = "adam",
        learning_rate: float = 1e-2,
        maxiter: int = 1000,
        lr_schedule: str = "constant",
        lr_final: Optional[float] = None,
        lr_decay: float = 0.5,
        lr_step_size: Optional[int] = None,
        scale_mode: str = "x0",
        grad_clip: Optional[float] = None,
        log_every: int = 50,
        history_every: int = 100,
        early_stop_patience: int = 0,
        min_delta: float = 0.0,
    ):
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.maxiter = maxiter
        self.lr_schedule = lr_schedule
        self.lr_final = lr_final
        self.lr_decay = lr_decay
        self.lr_step_size = lr_step_size
        self.scale_mode = scale_mode
        self.grad_clip = grad_clip
        self.log_every = log_every
        self.history_every = history_every
        self.early_stop_patience = early_stop_patience
        self.min_delta = min_delta

    def _final_learning_rate(self) -> float:
        if self.lr_final is not None:
            return self.lr_final
        if self.lr_schedule == "constant":
            return self.learning_rate
        return 0.01 * self.learning_rate

    def _schedule_step_size(self) -> int:
        if self.lr_step_size is not None:
            return self.lr_step_size
        return max(1, self.maxiter // 10)

    def learning_rate_at(self, iteration: int) -> float:
        final_lr = self._final_learning_rate()

        if self.lr_schedule == "constant":
            return self.learning_rate

        if self.lr_schedule == "cosine":
            if self.maxiter <= 1:
                progress = 1.0
            else:
                progress = (iteration - 1) / (self.maxiter - 1)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return final_lr + (self.learning_rate - final_lr) * cosine

        if self.lr_schedule == "step":
            decay_count = (iteration - 1) // self._schedule_step_size()
            return max(final_lr, self.learning_rate * self.lr_decay**decay_count)

        if self.lr_schedule == "exponential":
            exponent = (iteration - 1) / self._schedule_step_size()
            return max(final_lr, self.learning_rate * self.lr_decay**exponent)

        raise ValueError(f"Unsupported learning-rate schedule: {self.lr_schedule}")

    def _validate(self):
        if self.learning_rate <= 0:
            raise ValueError("--gd-lr must be positive")
        if self.maxiter <= 0:
            raise ValueError("--gd-maxiter must be positive")
        if self.log_every <= 0:
            raise ValueError("--gd-log-every must be positive")
        if self.history_every <= 0:
            raise ValueError("--gd-history-every must be positive")
        if self._final_learning_rate() < 0:
            raise ValueError("--gd-lr-final must be non-negative")
        if self.lr_schedule in {"step", "exponential"} and not (
            0.0 < self.lr_decay <= 1.0
        ):
            raise ValueError("--gd-lr-decay must be in (0, 1] for decay schedules")
        if self.lr_step_size is not None and self.lr_step_size <= 0:
            raise ValueError("--gd-lr-step-size must be positive")
        if self.early_stop_patience < 0:
            raise ValueError("--gd-early-stop-patience must be non-negative")
        if self.min_delta < 0:
            raise ValueError("--gd-min-delta must be non-negative")

    def solve(self, x0, object_points, image_points, bounds, logger, distortion_weight):
        self._validate()

        backend = JaxCalibrationBackend(
            object_points=object_points,
            image_points=image_points,
            distortion_weight=distortion_weight,
        )

        lo, hi = bounds
        scale = make_first_order_scale(x0, self.scale_mode)
        y = np.clip(x0, lo, hi) / scale
        y_lo = lo / scale
        y_hi = hi / scale

        m = np.zeros_like(y)
        v = np.zeros_like(y)
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8

        best_x = np.clip(y * scale, lo, hi)
        best_value = objective_sse(
            best_x, object_points, image_points, distortion_weight
        )
        initial_metrics = reprojection_metrics(best_x, object_points, image_points)
        last_improved_iter = 0
        history = [
            {
                "iter": 0,
                "objective": float(best_value),
                "learning_rate": float(self.learning_rate_at(1)),
                "grad_norm": np.nan,
                "step_norm": 0.0,
                "best_objective": float(best_value),
                "best_rmse_px": initial_metrics["rmse_px"],
                "time_sec": 0.0,
                **initial_metrics,
            }
        ]

        logger.info(
            "gradient_descent settings: optimizer=%s learning_rate=%g maxiter=%d "
            "lr_schedule=%s lr_final=%g lr_decay=%g lr_step_size=%s "
            "scale_mode=%s grad_clip=%s log_every=%d history_every=%d "
            "early_stop_patience=%d min_delta=%g",
            self.optimizer,
            self.learning_rate,
            self.maxiter,
            self.lr_schedule,
            self._final_learning_rate(),
            self.lr_decay,
            self.lr_step_size,
            self.scale_mode,
            self.grad_clip,
            self.log_every,
            self.history_every,
            self.early_stop_patience,
            self.min_delta,
        )

        t0 = time.perf_counter()
        performed_iterations = 0
        stopped_early = False
        message = "Maximum gradient descent iterations reached"

        for iteration in range(1, self.maxiter + 1):
            performed_iterations = iteration
            current_lr = self.learning_rate_at(iteration)
            x = np.clip(y * scale, lo, hi)
            value, grad_x = backend.objective_and_grad(x)
            grad_y = grad_x * scale

            grad_norm = float(np.linalg.norm(grad_y))
            if self.grad_clip is not None and grad_norm > self.grad_clip:
                grad_y = grad_y * (self.grad_clip / grad_norm)
                grad_norm = self.grad_clip

            if self.optimizer == "adam":
                m = beta1 * m + (1.0 - beta1) * grad_y
                v = beta2 * v + (1.0 - beta2) * (grad_y * grad_y)
                m_hat = m / (1.0 - beta1**iteration)
                v_hat = v / (1.0 - beta2**iteration)
                step = current_lr * m_hat / (np.sqrt(v_hat) + eps)
            elif self.optimizer == "gd":
                step = current_lr * grad_y
            else:
                raise ValueError(f"Unsupported gradient optimizer: {self.optimizer}")

            y = np.clip(y - step, y_lo, y_hi)

            improvement = best_value - value
            if improvement > 0.0:
                best_value = float(value)
                best_x = x.copy()
                if improvement > self.min_delta:
                    last_improved_iter = iteration

            should_log = iteration == 1 or iteration % self.log_every == 0
            should_record = (
                should_log
                or iteration % self.history_every == 0
                or iteration == self.maxiter
            )
            if should_record:
                metrics = reprojection_metrics(x, object_points, image_points)
                best_metrics = reprojection_metrics(
                    best_x, object_points, image_points
                )
                if should_log:
                    logger.info(
                        "gradient_descent iter=%d objective=%.6g rmse_px=%.6f "
                        "best_rmse_px=%.6f lr=%.6g grad_norm=%.6g step_norm=%.6g",
                        iteration,
                        value,
                        metrics["rmse_px"],
                        best_metrics["rmse_px"],
                        current_lr,
                        grad_norm,
                        float(np.linalg.norm(step)),
                    )
                history.append(
                    {
                        "iter": iteration,
                        "objective": float(value),
                        "learning_rate": float(current_lr),
                        "grad_norm": grad_norm,
                        "step_norm": float(np.linalg.norm(step)),
                        "best_objective": float(best_value),
                        "best_rmse_px": best_metrics["rmse_px"],
                        "time_sec": float(time.perf_counter() - t0),
                        **metrics,
                    }
                )

            if (
                self.early_stop_patience > 0
                and iteration - last_improved_iter >= self.early_stop_patience
            ):
                stopped_early = True
                message = (
                    "Early stop: no objective improvement greater than "
                    f"{self.min_delta:g} for {self.early_stop_patience} iterations"
                )
                logger.info(
                    "gradient_descent early stop at iter=%d best_objective=%.6g",
                    iteration,
                    best_value,
                )
                break

        final_x = np.clip(y * scale, lo, hi)
        final_value = objective_sse(
            final_x, object_points, image_points, distortion_weight
        )
        if final_value < best_value:
            best_x = final_x
            best_value = float(final_value)

        info = {
            "success": stopped_early,
            "message": message,
            "nfev": int(performed_iterations),
            "nit": int(performed_iterations),
            "raw_status": 1 if stopped_early else 0,
            "objective": float(best_value),
            "fun_calls_observed": int(performed_iterations),
            "jax_evals_observed": int(performed_iterations),
            "history": history,
        }
        return best_x, info


SOLVER_REGISTRY: Dict[str, Callable[[argparse.Namespace], CalibrationSolver]] = {
    "least_squares": lambda args: LeastSquaresSolver(
        loss="linear",
        max_nfev=args.max_nfev,
        verbose=0,
        x_scale=args.x_scale_value,
        jac_backend=args.least_squares_jac,
        f_scale=1.0,
        ftol=args.ftol,
        xtol=args.xtol,
        gtol=args.gtol,
    ),
    "least_squares_huber": lambda args: LeastSquaresSolver(
        loss="huber",
        max_nfev=args.max_nfev,
        verbose=0,
        x_scale=args.x_scale_value,
        jac_backend=args.least_squares_jac,
        f_scale=args.huber_f_scale,
        ftol=args.ftol,
        xtol=args.xtol,
        gtol=args.gtol,
    ),
    "gradient_descent": lambda args: GradientDescentSolver(
        optimizer=args.gd_optimizer,
        learning_rate=args.gd_lr,
        maxiter=args.gd_maxiter,
        lr_schedule=args.gd_lr_schedule,
        lr_final=args.gd_lr_final,
        lr_decay=args.gd_lr_decay,
        lr_step_size=args.gd_lr_step_size,
        scale_mode=args.gd_scale,
        grad_clip=args.gd_grad_clip,
        log_every=args.gd_log_every,
        history_every=args.gd_history_every,
        early_stop_patience=args.gd_early_stop_patience,
        min_delta=args.gd_min_delta,
    ),
    "lbfgsb": lambda args: MinimizeSolver(
        method="L-BFGS-B",
        maxiter=args.minimize_maxiter,
        maxfun=args.minimize_maxfun,
        gradient_backend=args.minimize_gradient,
        log_every=10,
        scale_mode=args.minimize_scale,
        lbfgsb_ftol=args.lbfgsb_ftol,
        lbfgsb_gtol=args.lbfgsb_gtol,
        lbfgsb_maxcor=args.lbfgsb_maxcor,
        lbfgsb_maxls=args.lbfgsb_maxls,
    ),
}


_PYPLOT = None
_PYPLOT_LOAD_ATTEMPTED = False


def load_pyplot(logger: logging.Logger):
    global _PYPLOT, _PYPLOT_LOAD_ATTEMPTED

    if _PYPLOT_LOAD_ATTEMPTED:
        return _PYPLOT

    _PYPLOT_LOAD_ATTEMPTED = True
    try:
        cache_root = Path(tempfile.gettempdir()) / "calibration-matplotlib-cache"
        mpl_cache = cache_root / "matplotlib"
        xdg_cache = cache_root / "xdg"
        mpl_cache.mkdir(parents=True, exist_ok=True)
        xdg_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
        os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache))

        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        _PYPLOT = plt
    except Exception as exc:
        logger.warning(
            "Plots were not saved because matplotlib is unavailable: %s. "
            "Install it with `pip install matplotlib`.",
            exc,
        )
        return None
    return _PYPLOT


def save_figure(fig, output_base: Path, logger: logging.Logger) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        output_path = output_base.with_suffix(suffix)
        fig.savefig(
            output_path,
            dpi=180 if suffix == ".png" else None,
            bbox_inches="tight",
            pad_inches=0.16,
            facecolor="white",
        )
    logger.info(
        "Saved plots: %s and %s",
        output_base.with_suffix(".png").resolve(),
        output_base.with_suffix(".svg").resolve(),
    )


def configure_plot_axis(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)


def set_log_scale_if_wide(ax, values: List[Array], threshold: float = 10.0) -> None:
    positive = []
    for value in values:
        array = np.asarray(value, dtype=np.float64)
        positive.extend(array[np.isfinite(array) & (array > 0)].tolist())
    if positive and max(positive) / min(positive) >= threshold:
        ax.set_yscale("log")


def save_history_plots(
    history: pd.DataFrame,
    method_dir: Path,
    method_name: str,
    logger: logging.Logger,
) -> None:
    if history.empty:
        return

    plt = load_pyplot(logger)
    if plt is None:
        return

    x_column = "iter" if "iter" in history.columns else "fun_call"
    if x_column not in history.columns:
        history = history.copy()
        history["sample"] = np.arange(1, len(history) + 1)
        x_column = "sample"

    x = history[x_column].to_numpy(dtype=np.float64)
    x_label = "Iteration" if x_column == "iter" else "Residual function call"

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    objective_values = []
    if "objective" in history.columns:
        objective = history["objective"].to_numpy(dtype=np.float64)
        axes[0].plot(x, objective, color="#2563eb", label="current objective")
        objective_values.append(objective)
    if "best_objective" in history.columns:
        best_objective = history["best_objective"].to_numpy(dtype=np.float64)
        axes[0].plot(
            x,
            best_objective,
            color="#16a34a",
            linestyle="--",
            label="best objective",
        )
        objective_values.append(best_objective)
    configure_plot_axis(axes[0], x_label, "Objective", "Objective convergence")
    set_log_scale_if_wide(axes[0], objective_values)
    if objective_values:
        axes[0].legend()
    else:
        axes[0].set_visible(False)

    rmse_values = []
    if "rmse_px" in history.columns:
        rmse = history["rmse_px"].to_numpy(dtype=np.float64)
        axes[1].plot(x, rmse, color="#dc2626", label="current RMSE")
        rmse_values.append(rmse)
    if "best_rmse_px" in history.columns:
        best_rmse = history["best_rmse_px"].to_numpy(dtype=np.float64)
        axes[1].plot(
            x,
            best_rmse,
            color="#16a34a",
            linestyle="--",
            label="best RMSE",
        )
        rmse_values.append(best_rmse)
    configure_plot_axis(axes[1], x_label, "RMSE, px", "Reprojection RMSE")
    set_log_scale_if_wide(axes[1], rmse_values)
    if rmse_values:
        axes[1].legend()
    else:
        axes[1].set_visible(False)

    error_values = []
    for column, label, color in (
        ("mean_abs_px", "mean", "#2563eb"),
        ("median_abs_px", "median", "#16a34a"),
        ("max_abs_px", "maximum", "#dc2626"),
    ):
        if column not in history.columns:
            continue
        values = history[column].to_numpy(dtype=np.float64)
        axes[2].plot(x, values, label=label, color=color)
        error_values.append(values)
    configure_plot_axis(axes[2], x_label, "Error, px", "Reprojection error statistics")
    set_log_scale_if_wide(axes[2], error_values)
    if error_values:
        axes[2].legend()
    else:
        axes[2].set_visible(False)

    fig.suptitle(f"{method_name}: optimization convergence", fontsize=14)
    fig.tight_layout()
    save_figure(fig, method_dir / "convergence", logger)
    plt.close(fig)

    if "time_sec" in history.columns:
        elapsed = history["time_sec"].to_numpy(dtype=np.float64)
        timed_plots = []
        if "objective" in history.columns:
            timed_plots.append(
                (
                    "objective",
                    "Objective",
                    "Objective convergence by runtime",
                    "#2563eb",
                )
            )
        if "rmse_px" in history.columns:
            timed_plots.append(
                ("rmse_px", "RMSE, px", "Reprojection RMSE by runtime", "#dc2626")
            )

        if timed_plots:
            fig, axes = plt.subplots(
                1,
                len(timed_plots),
                figsize=(6.5 * len(timed_plots), 4.8),
            )
            axes = np.atleast_1d(axes)
            for ax, (column, ylabel, title, color) in zip(axes, timed_plots):
                values = history[column].to_numpy(dtype=np.float64)
                ax.plot(elapsed, values, color=color)
                configure_plot_axis(ax, "Runtime, seconds", ylabel, title)
                set_log_scale_if_wide(ax, [values])
            fig.suptitle(f"{method_name}: convergence by runtime", fontsize=14)
            fig.tight_layout()
            save_figure(fig, method_dir / "convergence_vs_time", logger)
            plt.close(fig)

    diagnostics = [
        ("learning_rate", "Learning rate", "#7c3aed"),
        ("grad_norm", "Gradient norm", "#dc2626"),
        ("step_norm", "Step norm", "#2563eb"),
    ]
    available = [item for item in diagnostics if item[0] in history.columns]
    if available:
        fig, axes = plt.subplots(1, len(available), figsize=(5.5 * len(available), 4.5))
        axes = np.atleast_1d(axes)
        for ax, (column, title, color) in zip(axes, available):
            values = history[column].to_numpy(dtype=np.float64)
            ax.plot(x, values, color=color)
            configure_plot_axis(ax, x_label, title, title)
            set_log_scale_if_wide(ax, [values])
        fig.suptitle(f"{method_name}: optimizer diagnostics", fontsize=14)
        fig.tight_layout()
        save_figure(fig, method_dir / "optimizer_diagnostics", logger)
        plt.close(fig)


def save_view_error_plots(
    view_metrics: pd.DataFrame,
    method_dir: Path,
    method_name: str,
    logger: logging.Logger,
) -> None:
    if view_metrics.empty:
        return

    plt = load_pyplot(logger)
    if plt is None:
        return

    sorted_views = view_metrics.sort_values("rmse_px", ascending=False).reset_index(
        drop=True
    )
    top_count = min(15, len(sorted_views))
    worst = sorted_views.head(top_count).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    rank = np.arange(1, len(sorted_views) + 1)
    axes[0].plot(
        rank,
        sorted_views["rmse_px"],
        color="#2563eb",
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="view RMSE",
    )
    axes[0].axhline(
        sorted_views["rmse_px"].median(),
        color="#16a34a",
        linestyle="--",
        label="median view RMSE",
    )
    configure_plot_axis(
        axes[0],
        "View rank, worst to best",
        "RMSE, px",
        "RMSE across all views",
    )
    axes[0].legend()

    labels = [
        f"{int(row.view_idx)}: {row.image_name}"
        for row in worst.itertuples(index=False)
    ]
    axes[1].barh(labels, worst["rmse_px"], color="#dc2626", alpha=0.8)
    configure_plot_axis(
        axes[1],
        "RMSE, px",
        "View",
        f"Worst {top_count} views",
    )

    fig.suptitle(f"{method_name}: per-view reprojection error", fontsize=14)
    fig.tight_layout()
    save_figure(fig, method_dir / "view_errors", logger)
    plt.close(fig)


def save_methods_comparison_plot(
    summary: pd.DataFrame,
    out_dir: Path,
    logger: logging.Logger,
) -> None:
    if summary.empty:
        return

    plt = load_pyplot(logger)
    if plt is None:
        return

    ordered = summary.sort_values("rmse_px").reset_index(drop=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    plots = (
        ("rmse_px", "RMSE, px", "#2563eb"),
        ("mean_abs_px", "Mean reprojection error, px", "#16a34a"),
        ("max_abs_px", "Maximum reprojection error, px", "#dc2626"),
        ("time_sec", "Runtime, seconds", "#7c3aed"),
    )
    for ax, (column, title, color) in zip(axes.ravel(), plots):
        values = ordered[column].to_numpy(dtype=np.float64)
        bars = ax.bar(ordered["method"], values, color=color, alpha=0.85)
        configure_plot_axis(ax, "Method", title, title)
        ax.tick_params(axis="x", rotation=20)
        ax.bar_label(bars, fmt="%.3g", padding=5)
        finite_values = values[np.isfinite(values)]
        if finite_values.size and np.max(finite_values) > 0:
            ax.set_ylim(bottom=0, top=float(np.max(finite_values)) * 1.12)
    fig.suptitle("Calibration method comparison", fontsize=15)
    fig.tight_layout()
    save_figure(fig, out_dir / "methods_comparison", logger)
    plt.close(fig)


def save_combined_convergence_plots(
    histories: Dict[str, pd.DataFrame],
    out_dir: Path,
    logger: logging.Logger,
) -> None:
    frames = []
    for method_name, history in histories.items():
        if history.empty or "time_sec" not in history.columns:
            continue

        frame = history.copy()
        if "iter" in frame.columns:
            frame["progress_step"] = frame["iter"]
            frame["progress_kind"] = "iteration"
        elif "fun_call" in frame.columns:
            frame["progress_step"] = frame["fun_call"]
            frame["progress_kind"] = "residual function call"
        else:
            frame["progress_step"] = np.arange(len(frame), dtype=np.int64)
            frame["progress_kind"] = "history sample"
        frame.insert(0, "method", method_name)
        frames.append(frame)

    if not frames:
        return

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined.to_csv(out_dir / "combined_convergence_history.csv", index=False)

    plt = load_pyplot(logger)
    if plt is None:
        return

    progress_kinds = set(combined["progress_kind"].dropna().astype(str))
    iteration_label = (
        "Iteration"
        if progress_kinds == {"iteration"}
        else "Optimizer progress step"
    )

    for x_column, x_label, output_name, figure_title in (
        (
            "progress_step",
            iteration_label,
            "methods_convergence_by_iteration",
            "Calibration convergence by optimizer iteration",
        ),
        (
            "time_sec",
            "Runtime, seconds",
            "methods_convergence_by_time",
            "Calibration convergence by runtime",
        ),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
        all_objectives = []
        all_rmse = []

        for method_name, group in combined.groupby("method", sort=False):
            group = group.sort_values(x_column)
            x = group[x_column].to_numpy(dtype=np.float64)

            if "objective" in group.columns:
                objective = group["objective"].to_numpy(dtype=np.float64)
                valid = np.isfinite(x) & np.isfinite(objective)
                axes[0].plot(
                    x[valid],
                    objective[valid],
                    linewidth=1.8,
                    label=method_name,
                )
                all_objectives.append(objective[valid])

            if "rmse_px" in group.columns:
                rmse = group["rmse_px"].to_numpy(dtype=np.float64)
                valid = np.isfinite(x) & np.isfinite(rmse)
                axes[1].plot(
                    x[valid],
                    rmse[valid],
                    linewidth=1.8,
                    label=method_name,
                )
                all_rmse.append(rmse[valid])

        configure_plot_axis(
            axes[0],
            x_label,
            "Objective (0.5 * sum of squared residuals)",
            "Objective convergence",
        )
        configure_plot_axis(
            axes[1],
            x_label,
            "Reprojection RMSE, px",
            "Reprojection error convergence",
        )
        set_log_scale_if_wide(axes[0], all_objectives)
        set_log_scale_if_wide(axes[1], all_rmse)
        axes[0].legend()
        axes[1].legend()

        fig.suptitle(figure_title, fontsize=15)
        fig.tight_layout()
        save_figure(fig, out_dir / output_name, logger)
        plt.close(fig)

    logger.info(
        "Saved combined convergence history: %s",
        (out_dir / "combined_convergence_history.csv").resolve(),
    )


def method_display_name(method_name: str, gd_optimizer: str) -> str:
    labels = {
        "least_squares": "Least Squares",
        "least_squares_huber": "Least Squares (Huber)",
        "lbfgsb": "L-BFGS-B",
    }
    if method_name == "gradient_descent":
        return "Adam" if gd_optimizer == "adam" else "Gradient Descent"
    return labels.get(method_name, method_name)


def run_one_method(
    method_name: str,
    solver: CalibrationSolver,
    x0: Array,
    object_points: Array,
    image_points: Array,
    image_names: Optional[List[str]],
    bounds: Tuple[Array, Array],
    out_dir: Path,
    logger: logging.Logger,
    distortion_weight: float,
) -> Tuple[CalibrationResult, Array, pd.DataFrame]:
    logger.info("Starting method=%s", method_name)

    num_residuals = residual_vector(
        x0,
        object_points,
        image_points,
        distortion_weight,
    ).size

    num_params = x0.size
    dense_jac_mb = num_residuals * num_params * 8 / 1024**2

    logger.info(
        "%s problem size: num_params=%d num_residuals=%d dense_jacobian_estimate=%.1f MB",
        method_name,
        num_params,
        num_residuals,
        dense_jac_mb,
    )

    t0 = time.perf_counter()

    try:
        x_opt, info = solver.solve(
            x0=x0.copy(),
            object_points=object_points,
            image_points=image_points,
            bounds=bounds,
            logger=logger,
            distortion_weight=distortion_weight,
        )
        success = bool(info.get("success", False))
        message = str(info.get("message", ""))
    except Exception as exc:
        logger.exception("Method %s failed", method_name)
        x_opt = x0.copy()
        info = {"success": False, "message": repr(exc), "nfev": None, "nit": None}
        success = False
        message = repr(exc)

    elapsed = time.perf_counter() - t0
    metrics = reprojection_metrics(x_opt, object_points, image_points)
    params = CameraParams.unpack(x_opt, image_points.shape[0]).to_jsonable()

    final_objective = objective_sse(
        x_opt, object_points, image_points, distortion_weight
    )
    result = CalibrationResult(
        method=method_name,
        success=success,
        message=message,
        time_sec=float(elapsed),
        nfev=info.get("nfev"),
        nit=info.get("nit"),
        raw_status=info.get("raw_status"),
        optimality=info.get("optimality"),
        fun_calls_observed=info.get("fun_calls_observed"),
        jac_calls_observed=info.get("jac_calls_observed"),
        jax_evals_observed=info.get("jax_evals_observed"),
        final_objective=float(final_objective),
        metrics=metrics,
        params=params,
    )

    method_dir = out_dir / method_name
    method_dir.mkdir(parents=True, exist_ok=True)

    with open(method_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2, ensure_ascii=False)

    view_metrics = pd.DataFrame(
        per_view_reprojection_metrics(
            x_opt,
            object_points,
            image_points,
            image_names=image_names,
        )
    )
    view_metrics.to_csv(method_dir / "view_metrics.csv", index=False)

    worst_views = view_metrics.nlargest(min(5, len(view_metrics)), "rmse_px")
    logger.info(
        "%s worst views by rmse_px:\n%s",
        method_name,
        worst_views.to_string(index=False),
    )

    history = pd.DataFrame(info.get("history", []))
    if "history" in info:
        history.to_csv(method_dir / "history.csv", index=False)

    try:
        save_view_error_plots(view_metrics, method_dir, method_name, logger)
        save_history_plots(history, method_dir, method_name, logger)
    except Exception:
        logger.exception("%s plots could not be saved", method_name)

    logger.info(
        "Finished method=%s success=%s optimization_time=%.2fs rmse_px=%.6f "
        "mean_px=%.6f max_px=%.6f message=%s",
        method_name,
        success,
        elapsed,
        metrics["rmse_px"],
        metrics["mean_abs_px"],
        metrics["max_abs_px"],
        message,
    )
    return result, x_opt, history


# -----------------------------------------------------------------------------
# CLI experiment runner
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", type=Path, required=True, help="Path to HDF5 file")
    parser.add_argument(
        "--square-size",
        type=float,
        default=1.0,
        help="Target square size in any metric unit",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("calibration_runs"))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["least_squares"],
        choices=sorted(SOLVER_REGISTRY.keys()),
        help=(
            "Optimization methods to run. least_squares is the practical default; "
            "lbfgsb supports finite-difference or JAX autodiff gradients."
        ),
    )
    parser.add_argument(
        "--max-nfev",
        type=int,
        default=2000,
        help="Maximum least_squares residual evaluations reported by SciPy.",
    )
    parser.add_argument(
        "--minimize-maxiter",
        type=int,
        default=500,
        help="Maximum L-BFGS-B iterations.",
    )
    parser.add_argument(
        "--minimize-maxfun",
        type=int,
        default=None,
        help=(
            "Maximum L-BFGS-B function evaluations. An automatic limit is "
            "derived when omitted."
        ),
    )
    parser.add_argument(
        "--minimize-gradient",
        choices=["finite", "jax"],
        default="finite",
        help=(
            "Gradient backend for L-BFGS-B. 'jax' gives an autodiff objective "
            "gradient."
        ),
    )
    parser.add_argument(
        "--minimize-scale",
        choices=["x0", "unit"],
        default="x0",
        help=(
            "Parameter scaling for L-BFGS-B. 'x0' is strongly recommended for "
            "calibration."
        ),
    )
    parser.add_argument(
        "--lbfgsb-ftol",
        type=float,
        default=1e-12,
        help="Relative objective-change tolerance for L-BFGS-B.",
    )
    parser.add_argument(
        "--lbfgsb-gtol",
        type=float,
        default=1e-8,
        help="Projected-gradient tolerance for L-BFGS-B.",
    )
    parser.add_argument(
        "--lbfgsb-maxcor",
        type=int,
        default=20,
        help="Number of correction vectors retained by L-BFGS-B.",
    )
    parser.add_argument(
        "--lbfgsb-maxls",
        type=int,
        default=50,
        help="Maximum line-search steps per L-BFGS-B iteration.",
    )
    parser.add_argument(
        "--gd-optimizer",
        choices=["adam", "gd"],
        default="adam",
        help="First-order optimizer used by the gradient_descent method.",
    )
    parser.add_argument(
        "--gd-lr",
        type=float,
        default=1e-2,
        help="Learning rate for the gradient_descent method.",
    )
    parser.add_argument(
        "--gd-maxiter",
        type=int,
        default=1000,
        help="Maximum iterations for the gradient_descent method.",
    )
    parser.add_argument(
        "--gd-lr-schedule",
        choices=["constant", "cosine", "step", "exponential"],
        default="constant",
        help="Learning-rate schedule for the gradient_descent method.",
    )
    parser.add_argument(
        "--gd-lr-final",
        type=float,
        default=None,
        help=(
            "Final/floor learning rate for scheduled gradient_descent runs. "
            "Defaults to 1%% of --gd-lr for non-constant schedules."
        ),
    )
    parser.add_argument(
        "--gd-lr-decay",
        type=float,
        default=0.5,
        help="Decay factor for step/exponential gradient_descent schedules.",
    )
    parser.add_argument(
        "--gd-lr-step-size",
        type=int,
        default=None,
        help=(
            "Iterations per decay step for step/exponential schedules. Defaults "
            "to one tenth of --gd-maxiter."
        ),
    )
    parser.add_argument(
        "--gd-scale",
        choices=["x0", "unit"],
        default="x0",
        help="Parameter scaling for gradient_descent updates.",
    )
    parser.add_argument(
        "--gd-grad-clip",
        type=float,
        default=None,
        help="Optional global norm clip for gradient_descent gradients.",
    )
    parser.add_argument(
        "--gd-log-every",
        type=int,
        default=50,
        help="Logging interval for gradient_descent.",
    )
    parser.add_argument(
        "--gd-history-every",
        type=int,
        default=100,
        help=(
            "Metric sampling interval used by gradient_descent history.csv and "
            "convergence plots."
        ),
    )
    parser.add_argument(
        "--gd-early-stop-patience",
        type=int,
        default=0,
        help=(
            "Stop gradient_descent after this many iterations without objective "
            "improvement. Zero disables early stopping."
        ),
    )
    parser.add_argument(
        "--gd-min-delta",
        type=float,
        default=0.0,
        help="Minimum objective improvement counted by gradient_descent early stop.",
    )
    parser.add_argument(
        "--x-scale",
        choices=["jac", "unit"],
        default="jac",
        help="least_squares parameter scaling; 'jac' is much better for calibration.",
    )
    parser.add_argument(
        "--least-squares-jac",
        choices=["finite", "jax-dense"],
        default="finite",
        help=(
            "Jacobian backend for least_squares. 'finite' uses SciPy sparse "
            "finite differences; 'jax-dense' uses an experimental dense autodiff "
            "Jacobian."
        ),
    )
    parser.add_argument(
        "--huber-f-scale",
        type=float,
        default=2.0,
        help=(
            "Huber soft margin in pixels per residual coordinate. Use Huber after "
            "a linear least_squares pass, not directly from the initial guess."
        ),
    )
    parser.add_argument(
        "--huber-start",
        choices=["x0", "previous"],
        default="previous",
        help=(
            "Initial point for least_squares_huber. 'previous' warm-starts from "
            "the preceding method result when available."
        ),
    )
    parser.add_argument(
        "--ftol",
        type=float,
        default=1e-6,
        help="least_squares relative cost-change tolerance.",
    )
    parser.add_argument(
        "--xtol",
        type=float,
        default=1e-8,
        help="least_squares step-size tolerance.",
    )
    parser.add_argument(
        "--gtol",
        type=float,
        default=1e-8,
        help="least_squares gradient tolerance.",
    )
    parser.add_argument(
        "--distortion-weight",
        type=float,
        default=0.0,
        help="Optional L2 regularization weight for k1,k2,p1,p2,k3",
    )
    args = parser.parse_args()
    args.x_scale_value = "jac" if args.x_scale == "jac" else 1.0
    return args


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(args.out_dir)

    logger.info("Arguments: %s", vars(args))
    if load_pyplot(logger) is not None:
        logger.info(
            "Plotting enabled with the non-interactive Agg backend; PNG/SVG files "
            "will be saved under %s",
            args.out_dir.resolve(),
        )
    else:
        logger.warning("Plotting disabled; optimization results will still be saved")
    logger.info(
        "summary.csv time_sec measures optimizer runtime and excludes result "
        "serialization and plot generation"
    )

    image_points, image_names, (board_cols, board_rows), (image_height, image_width) = (
        load_hdf5_points(args.h5)
    )
    image_points = image_points.astype(np.float64, copy=False)
    object_points = make_planar_grid_points(board_rows, board_cols, args.square_size)

    if image_points.shape[1] != object_points.shape[0]:
        raise ValueError(
            f"HDF5 has num_points={image_points.shape[1]}, but generated target has "
            f"{object_points.shape[0]} points. Check pattern_rows/pattern_cols."
        )

    logger.info(
        "Loaded image_points shape=%s, object_points shape=%s",
        image_points.shape,
        object_points.shape,
    )

    initial = make_initial_params(
        object_points=object_points,
        image_points=image_points,
        image_width=image_width,
        image_height=image_height,
    )

    x0 = initial.pack()
    bounds = make_bounds(image_points.shape[0], image_width, image_height)

    logger.info("x0.size=%d", x0.size)
    logger.info("image_points dtype=%s", image_points.dtype)
    logger.info("object_points dtype=%s", object_points.dtype)

    logger.info(
        "image_points memory=%.3f MB object_points memory=%.3f MB x0 memory=%.6f MB",
        image_points.nbytes / 1024**2,
        object_points.nbytes / 1024**2,
        x0.nbytes / 1024**2,
    )

    lo, hi = bounds
    bad_low = np.where(x0 < lo)[0]
    bad_high = np.where(x0 > hi)[0]

    if len(bad_low) or len(bad_high):
        logger.error("Initial guess is outside bounds")
        logger.error("bad_low indices: %s", bad_low.tolist())
        logger.error("bad_high indices: %s", bad_high.tolist())
        logger.error("x0[bad_low]: %s", x0[bad_low].tolist())
        logger.error("lo[bad_low]: %s", lo[bad_low].tolist())
        logger.error("x0[bad_high]: %s", x0[bad_high].tolist())
        logger.error("hi[bad_high]: %s", hi[bad_high].tolist())
        raise ValueError("Initial guess is outside bounds")

    initial_metrics = reprojection_metrics(x0, object_points, image_points)
    logger.info("Initial metrics: %s", initial_metrics)

    with open(args.out_dir / "initial_params.json", "w", encoding="utf-8") as f:
        json.dump(initial.to_jsonable(), f, indent=2, ensure_ascii=False)

    results: List[CalibrationResult] = []
    method_histories: Dict[str, pd.DataFrame] = {}
    previous_x_opt: Optional[Array] = None
    for method_name in args.methods:
        if (
            method_name == "lbfgsb"
            and args.minimize_gradient == "finite"
            and x0.size > 100
        ):
            logger.warning(
                "%s uses a finite-difference gradient for this problem size "
                "(num_params=%d). Expect it to be much slower than least_squares "
                "or use --minimize-gradient jax.",
                method_name,
                x0.size,
            )

        method_x0 = x0
        if method_name == "least_squares_huber":
            if args.huber_start == "previous" and previous_x_opt is not None:
                logger.info(
                    "Warm-starting least_squares_huber from previous method result"
                )
                method_x0 = previous_x_opt
            elif args.huber_start == "previous":
                logger.warning(
                    "least_squares_huber has no previous solution; starting from "
                    "initial parameters. Prefer --methods least_squares "
                    "least_squares_huber for robust refinement."
                )

        solver = SOLVER_REGISTRY[method_name](args)
        result, previous_x_opt, history = run_one_method(
            method_name=method_name,
            solver=solver,
            x0=method_x0,
            object_points=object_points,
            image_points=image_points,
            image_names=image_names,
            bounds=bounds,
            out_dir=args.out_dir,
            logger=logger,
            distortion_weight=args.distortion_weight,
        )
        results.append(result)
        method_histories[method_display_name(method_name, args.gd_optimizer)] = history

    summary_rows = []
    for r in results:
        summary_rows.append(
            {
                "method": r.method,
                "success": r.success,
                "time_sec": r.time_sec,
                "nfev": r.nfev,
                "nit": r.nit,
                "raw_status": r.raw_status,
                "optimality": r.optimality,
                "fun_calls_observed": r.fun_calls_observed,
                "jac_calls_observed": r.jac_calls_observed,
                "jax_evals_observed": r.jax_evals_observed,
                "final_objective": r.final_objective,
                **r.metrics,
                "message": r.message,
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values("rmse_px")
    summary.to_csv(args.out_dir / "summary.csv", index=False)

    try:
        save_methods_comparison_plot(summary, args.out_dir, logger)
        save_combined_convergence_plots(method_histories, args.out_dir, logger)
    except Exception:
        logger.exception("Combined method comparison plots could not be saved")

    logger.info("Summary:\n%s", summary.to_string(index=False))
    logger.info("Best method by rmse_px: %s", summary.iloc[0]["method"])


if __name__ == "__main__":
    main()
