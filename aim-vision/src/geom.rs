//! Small dense linear algebra in `f64`, written for this crate only.
//!
//! Deliberately dependency free: 3x3 projective geometry, Jacobi eigen
//! decomposition of symmetric matrices up to 12x12, Gaussian elimination and
//! Kabsch/Horn rotation fitting are all that the vision kernels need.

/// Column-major-free 3x3 matrix, `m[row][col]`.
pub type Mat3 = [[f64; 3]; 3];
/// 3-vector.
pub type Vec3 = [f64; 3];
/// 2-vector.
pub type Vec2 = [f64; 2];

/// Identity 3x3.
pub const IDENTITY3: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Matrix product `a * b`.
#[must_use]
pub fn mul3(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

/// Matrix-vector product.
#[must_use]
pub fn mul3_vec(a: &Mat3, v: Vec3) -> Vec3 {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// Transpose.
#[must_use]
pub fn transpose3(a: &Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

/// Determinant.
#[must_use]
pub fn det3(a: &Mat3) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// Inverse, `None` when (numerically) singular.
#[must_use]
pub fn invert3(a: &Mat3) -> Option<Mat3> {
    let d = det3(a);
    if !d.is_finite() || d.abs() < 1e-14 {
        return None;
    }
    let inv = 1.0 / d;
    Some([
        [
            (a[1][1] * a[2][2] - a[1][2] * a[2][1]) * inv,
            (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * inv,
            (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * inv,
        ],
        [
            (a[1][2] * a[2][0] - a[1][0] * a[2][2]) * inv,
            (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * inv,
            (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * inv,
        ],
        [
            (a[1][0] * a[2][1] - a[1][1] * a[2][0]) * inv,
            (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * inv,
            (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * inv,
        ],
    ])
}

/// Euclidean norm of a 3-vector.
#[must_use]
pub fn norm3(v: Vec3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Euclidean norm of a 2-vector.
#[must_use]
pub fn norm2(v: Vec2) -> f64 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

/// Distance between two 2D points.
#[must_use]
pub fn dist2(a: Vec2, b: Vec2) -> f64 {
    norm2([a[0] - b[0], a[1] - b[1]])
}

/// Dot product of 3-vectors.
#[must_use]
pub fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product.
#[must_use]
pub fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Solve `a x = b` by Gaussian elimination with partial pivoting.
///
/// Returns `None` when the matrix is singular to working precision.
#[must_use]
pub fn solve_linear<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    let scale = a
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |acc, v| acc.max(v.abs()))
        .max(1.0);
    let eps = 1e-13 * scale;

    for col in 0..N {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for (row, cells) in a.iter().enumerate().skip(col + 1) {
            let v = cells[col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best <= eps {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let d = a[col][col];
        for row in col + 1..N {
            let factor = a[row][col] / d;
            if factor == 0.0 {
                continue;
            }
            for k in col..N {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0; N];
    for i in (0..N).rev() {
        let mut s = b[i];
        for j in i + 1..N {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

/// Jacobi eigen decomposition of a symmetric matrix.
///
/// Returns `(eigenvalues, eigenvectors)` where `vectors[k]` is the unit
/// eigenvector belonging to `values[k]`. The order is whatever the sweeps
/// converge to — callers sort.
#[must_use]
pub fn jacobi_eigen<const N: usize>(input: [[f64; N]; N]) -> ([f64; N], [[f64; N]; N]) {
    let mut a = input;
    // Symmetrise so a caller-supplied lower/upper triangle cannot mislead us.
    for i in 0..N {
        for j in i + 1..N {
            let m = 0.5 * (a[i][j] + a[j][i]);
            a[i][j] = m;
            a[j][i] = m;
        }
    }
    // `v[col][k]` holds component `col` of eigenvector `k`.
    let mut v = [[0.0; N]; N];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _ in 0..64 {
        let mut off = 0.0;
        for (i, cells) in a.iter().enumerate() {
            for v in cells.iter().skip(i + 1) {
                off += v * v;
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..N {
            for q in p + 1..N {
                let apq = a[p][q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (theta * theta + 1.0).sqrt())
                } else {
                    -1.0 / (-theta + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;

                for cells in a.iter_mut() {
                    let akp = cells[p];
                    let akq = cells[q];
                    cells[p] = c * akp - s * akq;
                    cells[q] = s * akp + c * akq;
                }
                for k in 0..N {
                    let apk = a[p][k];
                    let aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let vkp = row[p];
                    let vkq = row[q];
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }

    let mut values = [0.0; N];
    let mut vectors = [[0.0; N]; N];
    for (k, value) in values.iter_mut().enumerate() {
        *value = a[k][k];
        for i in 0..N {
            vectors[k][i] = v[i][k];
        }
    }
    (values, vectors)
}

/// Eigenvector of the smallest eigenvalue, plus that eigenvalue.
///
/// `matrix` is symmetric; used by DLT and by the EPnP null-space extraction.
#[must_use]
pub fn smallest_eigenvector<const N: usize>(matrix: [[f64; N]; N]) -> (f64, [f64; N]) {
    let (values, vectors) = jacobi_eigen(matrix);
    let mut best = 0;
    for k in 1..N {
        if values[k] < values[best] {
            best = k;
        }
    }
    (values[best], vectors[best])
}

/// Rigid transform `(R, t)` minimising `sum |R a_i + t - b_i|^2` (Kabsch/Horn).
///
/// Uses Horn's quaternion formulation: the unit quaternion maximising
/// `q^T N q` is the largest eigenvector of the 4x4 matrix `N` built from the
/// scattered matrix `sum a_i b_i^T`. Returns `None` when fewer than three
/// points are given or the point set is degenerate.
#[must_use]
pub fn kabsch_rotation(a: &[Vec3], b: &[Vec3]) -> Option<(Mat3, Vec3)> {
    if a.len() != b.len() || a.len() < 3 {
        return None;
    }
    let n = a.len() as f64;
    let ma = [
        a.iter().map(|p| p[0]).sum::<f64>() / n,
        a.iter().map(|p| p[1]).sum::<f64>() / n,
        a.iter().map(|p| p[2]).sum::<f64>() / n,
    ];
    let mb = [
        b.iter().map(|p| p[0]).sum::<f64>() / n,
        b.iter().map(|p| p[1]).sum::<f64>() / n,
        b.iter().map(|p| p[2]).sum::<f64>() / n,
    ];

    // S[model_axis][camera_axis] = sum (a - ma)(b - mb)^T
    let mut s = [[0.0_f64; 3]; 3];
    for (pa, pb) in a.iter().zip(b) {
        let da = [pa[0] - ma[0], pa[1] - ma[1], pa[2] - ma[2]];
        let db = [pb[0] - mb[0], pb[1] - mb[1], pb[2] - mb[2]];
        for (i, row) in s.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell += da[i] * db[j];
            }
        }
    }

    let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = s;
    let n4 = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let (values, vectors) = jacobi_eigen(n4);
    let mut best = 0;
    for k in 1..4 {
        if values[k] > values[best] {
            best = k;
        }
    }
    if !values[best].is_finite() || values[best] <= 0.0 {
        return None;
    }
    let q = vectors[best];
    let total = norm4(q);
    if !total.is_finite() || total <= 1e-12 {
        return None;
    }
    let [w, x, y, z] = [q[0] / total, q[1] / total, q[2] / total, q[3] / total];

    let r = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];

    // t = mb - R ma
    let rma = mul3_vec(&r, ma);
    let t = [mb[0] - rma[0], mb[1] - rma[1], mb[2] - rma[2]];
    Some((r, t))
}

fn norm4(v: [f64; 4]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt()
}

/// Rotation matrix from a rotation vector (axis * angle, radians).
#[must_use]
pub fn rodrigues_to_matrix(rvec: Vec3) -> Mat3 {
    let theta = norm3(rvec);
    if theta < 1e-12 {
        return IDENTITY3;
    }
    let k = [rvec[0] / theta, rvec[1] / theta, rvec[2] / theta];
    let c = theta.cos();
    let s = theta.sin();
    let v = 1.0 - c;
    [
        [
            c + k[0] * k[0] * v,
            k[0] * k[1] * v - k[2] * s,
            k[0] * k[2] * v + k[1] * s,
        ],
        [
            k[1] * k[0] * v + k[2] * s,
            c + k[1] * k[1] * v,
            k[1] * k[2] * v - k[0] * s,
        ],
        [
            k[2] * k[0] * v - k[1] * s,
            k[2] * k[1] * v + k[0] * s,
            c + k[2] * k[2] * v,
        ],
    ]
}

/// Rotation vector from a rotation matrix (inverse of [`rodrigues_to_matrix`]).
#[must_use]
pub fn matrix_to_rodrigues(r: &Mat3) -> Vec3 {
    let cos_theta = ((r[0][0] + r[1][1] + r[2][2]) - 1.0) / 2.0;
    let theta = cos_theta.clamp(-1.0, 1.0).acos();
    if theta < 1e-9 {
        return [0.0; 3];
    }
    if (core::f64::consts::PI - theta).abs() < 1e-6 {
        // 180 deg: recover the axis from the symmetric part.
        let xx = (r[0][0] + 1.0) / 2.0;
        let yy = (r[1][1] + 1.0) / 2.0;
        let zz = (r[2][2] + 1.0) / 2.0;
        let axis = if xx >= yy && xx >= zz {
            [
                xx.sqrt(),
                (r[0][1] + r[1][0]) / (4.0 * xx.sqrt()),
                (r[0][2] + r[2][0]) / (4.0 * xx.sqrt()),
            ]
        } else if yy >= zz {
            [
                (r[0][1] + r[1][0]) / (4.0 * yy.sqrt()),
                yy.sqrt(),
                (r[1][2] + r[2][1]) / (4.0 * yy.sqrt()),
            ]
        } else {
            [
                (r[0][2] + r[2][0]) / (4.0 * zz.sqrt()),
                (r[1][2] + r[2][1]) / (4.0 * zz.sqrt()),
                zz.sqrt(),
            ]
        };
        let n = norm3(axis);
        return [
            axis[0] / n * theta,
            axis[1] / n * theta,
            axis[2] / n * theta,
        ];
    }
    let k = 0.5 / theta.sin();
    [
        (r[2][1] - r[1][2]) * k * theta,
        (r[0][2] - r[2][0]) * k * theta,
        (r[1][0] - r[0][1]) * k * theta,
    ]
}

/// Clamp helper shared by the kernels.
#[must_use]
pub fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_mat_close(a: &Mat3, b: &Mat3, tol: f64) {
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (a[i][j] - b[i][j]).abs() <= tol,
                    "m[{i}][{j}] {} vs {}",
                    a[i][j],
                    b[i][j]
                );
            }
        }
    }

    #[test]
    fn solve_linear_recovers_solution() {
        let a = [[4.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 4.0]];
        let x_exact = [1.0, 2.0, 3.0];
        let mut b = [0.0; 3];
        for (i, row) in a.iter().enumerate() {
            b[i] = row[0] * x_exact[0] + row[1] * x_exact[1] + row[2] * x_exact[2];
        }
        let x = solve_linear(a, b).unwrap();
        for i in 0..3 {
            assert!((x[i] - x_exact[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn solve_linear_singular_is_none() {
        assert!(solve_linear([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0]).is_none());
    }

    #[test]
    fn invert3_roundtrip() {
        let a = [[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]];
        let inv = invert3(&a).unwrap();
        assert_mat_close(&mul3(&a, &inv), &IDENTITY3, 1e-12);
    }

    #[test]
    fn jacobi_eigen_diagonal() {
        let (values, vectors) = jacobi_eigen([[3.0, 0.0], [0.0, 5.0]]);
        let mut order: Vec<usize> = (0..2).collect();
        order.sort_by(|&a, &b| values[a].partial_cmp(&values[b]).unwrap());
        assert!((values[order[0]] - 3.0).abs() < 1e-12);
        assert!((values[order[1]] - 5.0).abs() < 1e-12);
        assert!((vectors[order[0]][0].abs() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn jacobi_eigen_reconstructs_symmetric_matrix() {
        let a = [[4.0, 1.0, 2.0], [1.0, 3.0, 0.5], [2.0, 0.5, 1.0]];
        let (values, vectors) = jacobi_eigen(a);
        // A = sum lambda_k v_k v_k^T
        let mut rebuild = [[0.0_f64; 3]; 3];
        for k in 0..3 {
            for i in 0..3 {
                for j in 0..3 {
                    rebuild[i][j] += values[k] * vectors[k][i] * vectors[k][j];
                }
            }
        }
        assert_mat_close(&rebuild, &a, 1e-10);
    }

    #[test]
    fn rodrigues_roundtrip() {
        let rvec = [0.3, -0.7, 0.2];
        let r = rodrigues_to_matrix(rvec);
        let back = matrix_to_rodrigues(&r);
        for i in 0..3 {
            assert!((back[i] - rvec[i]).abs() < 1e-12, "{back:?} vs {rvec:?}");
        }
    }

    #[test]
    fn kabsch_recovers_known_rotation() {
        let a = [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.5],
            [0.0, 0.0, 2.0],
        ];
        let r_true = rodrigues_to_matrix([0.2, -0.4, 0.15]);
        let t_true = [3.0, -2.0, 10.0];
        let b: Vec<Vec3> = a
            .iter()
            .map(|p| {
                let rp = mul3_vec(&r_true, *p);
                [rp[0] + t_true[0], rp[1] + t_true[1], rp[2] + t_true[2]]
            })
            .collect();
        let (r, t) = kabsch_rotation(&a, &b).unwrap();
        assert_mat_close(&r, &r_true, 1e-12);
        for i in 0..3 {
            assert!((t[i] - t_true[i]).abs() < 1e-12);
        }
    }
}
