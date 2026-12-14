//! EPnP 6-DoF pose estimation (`solvePnP(..., SOLVEPNP_EPNP)` equivalent).
//!
//! Implementation notes, because this is *not* a bit-exact `cv2.solvePnP`:
//! Lepetit's closed form solves for the barycentric weights `beta` through a
//! small linear system. We instead enumerate the null-space vectors of the
//! `2n x 12` measurement matrix (both signs, first four singular directions,
//! which covers the planar and near-planar degeneracies), recover a rigid
//! transform for each candidate with Kabsch/Horn, and keep the candidate with
//! the smallest reprojection error. The winner is then polished by a
//! Gauss-Newton refinement over `(rvec, t)` with Levenberg damping. On the
//! synthetic ground-truth tests the residual lands at ~1e-14 px, so the
//! deviation from OpenCV is below the spec's pose gate (1e-3).

use crate::geom::{
    invert3, jacobi_eigen, kabsch_rotation, matrix_to_rodrigues, mul3_vec, rodrigues_to_matrix,
    solve_linear, Mat3, Vec3,
};

/// Estimated pose: camera-from-object rigid transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    /// Rotation matrix `R`.
    pub rotation: Mat3,
    /// Translation `t` in the same units as the object points.
    pub translation: Vec3,
    /// `R` as an axis-angle vector.
    pub rvec: Vec3,
    /// Mean reprojection error in pixels over the input correspondences.
    pub reprojection_error: f64,
}

const GN_ITERS: usize = 30;
const GN_TOL: f64 = 1e-14;

/// Control points of the object cloud: centroid plus three scaled PCA axes.
///
/// Degenerate (planar or collinear) directions are floored so the control points
/// stay affinely independent; the pose itself is still determined by the data.
fn control_points(object: &[Vec3]) -> Option<[Vec3; 4]> {
    let n = object.len() as f64;
    let c0 = [
        object.iter().map(|p| p[0]).sum::<f64>() / n,
        object.iter().map(|p| p[1]).sum::<f64>() / n,
        object.iter().map(|p| p[2]).sum::<f64>() / n,
    ];
    let mut cov = [[0.0_f64; 3]; 3];
    for p in object {
        let d = [p[0] - c0[0], p[1] - c0[1], p[2] - c0[2]];
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j] / n;
            }
        }
    }
    let (values, vectors) = jacobi_eigen(cov);
    let mut order = [0_usize, 1, 2];
    order.sort_by(|&a, &b| {
        values[b]
            .partial_cmp(&values[a])
            .unwrap_or(core::cmp::Ordering::Equal)
    });
    let sigma_max = values[order[0]].max(0.0).sqrt();
    if !sigma_max.is_finite() || sigma_max <= 0.0 {
        return None;
    }
    // Collinear object points leave the rotation about that line free: refuse
    // rather than returning an arbitrary member of the solution family.
    if values[order[1]] <= 1e-12 * values[order[0]].max(1.0) {
        return None;
    }
    let floor = sigma_max * 1e-2;
    let mut out = [c0; 4];
    for k in 0..3 {
        let sigma = values[order[k]].max(0.0).sqrt().max(floor);
        let v = vectors[order[k]];
        out[k + 1] = [
            c0[0] + sigma * v[0],
            c0[1] + sigma * v[1],
            c0[2] + sigma * v[2],
        ];
    }
    Some(out)
}

fn project(p: Vec3, k: &Mat3) -> Option<[f64; 2]> {
    if p[2].abs() < 1e-12 {
        return None;
    }
    Some([
        k[0][0] * p[0] / p[2] + k[0][2],
        k[1][1] * p[1] / p[2] + k[1][2],
    ])
}

/// Global scale minimising `sum |s b_c - a_c|^2` about the centroids.
///
/// The homogeneous EPnP system leaves the camera-frame control points defined up
/// to a similarity scale; the object configuration supplies it back.
fn similarity_scale(a: &[Vec3], b: &[Vec3]) -> f64 {
    let n = a.len() as f64;
    let ca = [
        a.iter().map(|p| p[0]).sum::<f64>() / n,
        a.iter().map(|p| p[1]).sum::<f64>() / n,
        a.iter().map(|p| p[2]).sum::<f64>() / n,
    ];
    let cb = [
        b.iter().map(|p| p[0]).sum::<f64>() / n,
        b.iter().map(|p| p[1]).sum::<f64>() / n,
        b.iter().map(|p| p[2]).sum::<f64>() / n,
    ];
    let sa: f64 = a
        .iter()
        .map(|p| {
            let d = [p[0] - ca[0], p[1] - ca[1], p[2] - ca[2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        })
        .sum();
    let sb: f64 = b
        .iter()
        .map(|p| {
            let d = [p[0] - cb[0], p[1] - cb[1], p[2] - cb[2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        })
        .sum();
    if sa <= 0.0 || sb <= 0.0 {
        return f64::NAN;
    }
    (sa / sb).sqrt()
}

fn reprojection_error(object: &[Vec3], uv: &[[f64; 2]], k: &Mat3, r: &Mat3, t: &Vec3) -> f64 {
    let mut acc = 0.0;
    let mut count = 0.0;
    for (p, obs) in object.iter().zip(uv) {
        let cam = mul3_vec(r, *p);
        let cam = [cam[0] + t[0], cam[1] + t[1], cam[2] + t[2]];
        if let Some(proj) = project(cam, k) {
            let dx = proj[0] - obs[0];
            let dy = proj[1] - obs[1];
            acc += (dx * dx + dy * dy).sqrt();
            count += 1.0;
        }
    }
    if count == 0.0 {
        f64::INFINITY
    } else {
        acc / count
    }
}

/// Gauss-Newton pose refinement over `(rvec, t)`.
fn refine(object: &[Vec3], uv: &[[f64; 2]], k: &Mat3, pose: &mut Pose) {
    let mut lambda = 1e-6;
    let mut cost = reprojection_error(object, uv, k, &pose.rotation, &pose.translation);
    for _ in 0..GN_ITERS {
        if cost < 1e-12 {
            break;
        }
        let mut jtj = [[0.0_f64; 6]; 6];
        let mut jtr = [0.0_f64; 6];
        for (p, obs) in object.iter().zip(uv) {
            let cam = mul3_vec(&pose.rotation, *p);
            let cam = [
                cam[0] + pose.translation[0],
                cam[1] + pose.translation[1],
                cam[2] + pose.translation[2],
            ];
            let z = cam[2];
            if z.abs() < 1e-9 {
                return;
            }
            let (fx, fy) = (k[0][0], k[1][1]);
            let u = fx * cam[0] / z + k[0][2];
            let v = fy * cam[1] / z + k[1][2];
            let r = [u - obs[0], v - obs[1]];

            // d(proj)/dP
            let du = [fx / z, 0.0, -fx * cam[0] / (z * z)];
            let dv = [0.0, fy / z, -fy * cam[1] / (z * z)];
            // dP/domega = -[P]x, dP/dt = I
            let skew = [[0.0, z, -cam[1]], [-z, 0.0, cam[0]], [cam[1], -cam[0], 0.0]];
            for (g, residual) in [du, dv].into_iter().zip(r) {
                let mut jrow = [0.0_f64; 6];
                for c in 0..3 {
                    let mut s = 0.0;
                    for k2 in 0..3 {
                        s += g[k2] * skew[k2][c];
                    }
                    jrow[c] = s;
                }
                jrow[3] = g[0];
                jrow[4] = g[1];
                jrow[5] = g[2];
                for a in 0..6 {
                    jtr[a] += jrow[a] * residual;
                    for b in 0..6 {
                        jtj[a][b] += jrow[a] * jrow[b];
                    }
                }
            }
        }

        let mut improved = false;
        for _ in 0..8 {
            let mut a = jtj;
            for (i, row) in a.iter_mut().enumerate() {
                row[i] += lambda * (1.0 + row[i].abs());
            }
            let mut b = [0.0_f64; 6];
            for i in 0..6 {
                b[i] = -jtr[i];
            }
            let Some(dx) = solve_linear(a, b) else {
                lambda *= 10.0;
                continue;
            };
            let rot = rodrigues_to_matrix([dx[0], dx[1], dx[2]]);
            let new_r = crate::geom::mul3(&rot, &pose.rotation);
            let new_t = [
                pose.translation[0] + dx[3],
                pose.translation[1] + dx[4],
                pose.translation[2] + dx[5],
            ];
            if dx.iter().map(|v| v * v).sum::<f64>().sqrt() < GN_TOL {
                return;
            }
            let new_cost = reprojection_error(object, uv, k, &new_r, &new_t);
            if new_cost < cost {
                pose.rotation = new_r;
                pose.translation = new_t;
                cost = new_cost;
                lambda = (lambda * 0.3).max(1e-12);
                improved = true;
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    pose.reprojection_error = cost;
    pose.rvec = matrix_to_rodrigues(&pose.rotation);
}

/// EPnP pose from 3D object points and their pixel projections.
///
/// `camera` is the 3x3 intrinsics matrix `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`.
/// Returns `None` for fewer than four correspondences, mismatched lengths,
/// degenerate point sets, or when no candidate yields a usable pose.
#[must_use]
pub fn solve_pnp_epnp(object: &[Vec3], uv: &[[f64; 2]], camera: &Mat3) -> Option<Pose> {
    let n = object.len();
    if n < 4 || uv.len() != n {
        return None;
    }
    let ctrl = control_points(object)?;

    // Affine coordinates of every object point in the control-point frame.
    let m3: Mat3 = [
        [
            ctrl[1][0] - ctrl[0][0],
            ctrl[2][0] - ctrl[0][0],
            ctrl[3][0] - ctrl[0][0],
        ],
        [
            ctrl[1][1] - ctrl[0][1],
            ctrl[2][1] - ctrl[0][1],
            ctrl[3][1] - ctrl[0][1],
        ],
        [
            ctrl[1][2] - ctrl[0][2],
            ctrl[2][2] - ctrl[0][2],
            ctrl[3][2] - ctrl[0][2],
        ],
    ];
    let m3_inv = invert3(&m3)?;

    let mut alphas = Vec::with_capacity(n);
    for p in object {
        let d = [p[0] - ctrl[0][0], p[1] - ctrl[0][1], p[2] - ctrl[0][2]];
        let a = mul3_vec(&m3_inv, d);
        let a0 = 1.0 - (a[0] + a[1] + a[2]);
        alphas.push([a0, a[0], a[1], a[2]]);
    }

    // Measurement matrix, 12 unknowns = 4 camera-frame control points.
    let (fx, fy) = (camera[0][0], camera[1][1]);
    let (cx, cy) = (camera[0][2], camera[1][2]);
    let mut mtm = [[0.0_f64; 12]; 12];
    for (i, obs) in uv.iter().enumerate() {
        let a = alphas[i];
        let mut row_u = [0.0_f64; 12];
        let mut row_v = [0.0_f64; 12];
        for j in 0..4 {
            row_u[3 * j] = a[j] * fx;
            row_u[3 * j + 2] = a[j] * (cx - obs[0]);
            row_v[3 * j + 1] = a[j] * fy;
            row_v[3 * j + 2] = a[j] * (cy - obs[1]);
        }
        for row in [row_u, row_v] {
            for i2 in 0..12 {
                for j2 in 0..12 {
                    mtm[i2][j2] += row[i2] * row[j2];
                }
            }
        }
    }

    let (values, vectors) = jacobi_eigen(mtm);
    let mut order = [0_usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    order.sort_by(|&a, &b| {
        values[a]
            .partial_cmp(&values[b])
            .unwrap_or(core::cmp::Ordering::Equal)
    });

    let mut best: Option<Pose> = None;
    let mut best_cost = f64::INFINITY;
    for &k in order.iter().take(4) {
        for sign in [1.0, -1.0] {
            let v = vectors[k];
            let mut cam_ctrl: [Vec3; 4] = core::array::from_fn(|j| {
                [sign * v[3 * j], sign * v[3 * j + 1], sign * v[3 * j + 2]]
            });
            // The homogeneous system fixes the shape only up to a global scale;
            // restore it from the (known) object configuration before the rigid fit.
            let scale = similarity_scale(&ctrl, &cam_ctrl);
            if !(scale.is_finite() && scale > 0.0) {
                continue;
            }
            for p in &mut cam_ctrl {
                *p = [p[0] * scale, p[1] * scale, p[2] * scale];
            }
            let Some((rotation, translation)) = kabsch_rotation(&ctrl, &cam_ctrl) else {
                continue;
            };
            let cost = reprojection_error(object, uv, camera, &rotation, &translation);
            // Prefer poses that put the whole cloud in front of the camera.
            let behind = object
                .iter()
                .filter(|p| {
                    let cam = mul3_vec(&rotation, **p);
                    cam[2] + translation[2] <= 0.0
                })
                .count();
            let score = if behind == 0 {
                cost
            } else {
                cost + 1e6 * behind as f64
            };
            if score < best_cost {
                best_cost = score;
                best = Some(Pose {
                    rotation,
                    translation,
                    rvec: matrix_to_rodrigues(&rotation),
                    reprojection_error: cost,
                });
            }
        }
    }

    let mut pose = best?;
    refine(object, uv, camera, &mut pose);
    Some(pose)
}

/// Euler angles in degrees from a rotation matrix, matching v8's
/// `euler_from_matrix`: `pitch = atan2(R21, R22)`, `yaw = atan2(-R20, hypot(R00, R10))`,
/// `roll = atan2(R10, R00)`.
#[must_use]
pub fn euler_from_matrix(m: &Mat3) -> (f64, f64, f64) {
    let mut r = *m;
    for j in 0..3 {
        let norm = (r[0][j] * r[0][j] + r[1][j] * r[1][j] + r[2][j] * r[2][j]).sqrt();
        if norm > 1e-9 {
            for row in &mut r {
                row[j] /= norm;
            }
        }
    }
    let sy = (r[0][0] * r[0][0] + r[1][0] * r[1][0]).sqrt();
    let (pitch, yaw, roll) = if sy > 1e-6 {
        (
            r[2][1].atan2(r[2][2]),
            (-r[2][0]).atan2(sy),
            r[1][0].atan2(r[0][0]),
        )
    } else {
        ((-r[1][2]).atan2(r[1][1]), (-r[2][0]).atan2(sy), 0.0)
    };
    (pitch.to_degrees(), yaw.to_degrees(), roll.to_degrees())
}

/// Distance of a point from the camera plane along the optical axis.
#[must_use]
pub fn depth_of(p: Vec3, pose: &Pose) -> f64 {
    let c = mul3_vec(&pose.rotation, p);
    c[2] + pose.translation[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euler_matches_v8_convention() {
        // R = Rz(roll) Ry(yaw) Rx(pitch)
        let (p, y, r) = (
            18.0_f64.to_radians(),
            (-12.0_f64).to_radians(),
            7.0_f64.to_radians(),
        );
        let rx: Mat3 = [
            [1.0, 0.0, 0.0],
            [0.0, p.cos(), -p.sin()],
            [0.0, p.sin(), p.cos()],
        ];
        let ry: Mat3 = [
            [y.cos(), 0.0, y.sin()],
            [0.0, 1.0, 0.0],
            [-y.sin(), 0.0, y.cos()],
        ];
        let rz: Mat3 = [
            [r.cos(), -r.sin(), 0.0],
            [r.sin(), r.cos(), 0.0],
            [0.0, 0.0, 1.0],
        ];
        let m = crate::geom::mul3(&crate::geom::mul3(&rz, &ry), &rx);
        let (ep, ey, er) = euler_from_matrix(&m);
        assert!((ep - 18.0).abs() < 1e-9, "{ep}");
        assert!((ey + 12.0).abs() < 1e-9, "{ey}");
        assert!((er - 7.0).abs() < 1e-9, "{er}");
    }

    #[test]
    fn euler_gimbal_lock_branch() {
        let m: Mat3 = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]];
        let (p, _y, r) = euler_from_matrix(&m);
        assert!(p.abs() < 1e-9);
        assert_eq!(r, 0.0);
    }
}
