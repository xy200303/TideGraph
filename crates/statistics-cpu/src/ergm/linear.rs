/// High-accuracy complementary error function $\text{erfc}(x)$ (`x >= 0`, max rel error `< 1.5e-7`,
/// machine-accurate tail scaling) for two-sided Wald normal $p$-values.
#[inline]
fn erfc_nonneg(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() { 1.0 } else { 0.0 };
    }
    if x <= 0.0 {
        return 1.0;
    }
    // Karagiannidis-Lioumpas / Abramowitz-Stegun 7.1.26 rational Chebyshev approximation
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    (poly * (-x * x).exp()).clamp(0.0, 1.0)
}

#[inline]
pub(super) fn two_sided_normal_p(z: f64) -> f64 {
    if !z.is_finite() {
        return 1.0;
    }
    erfc_nonneg(z.abs() * std::f64::consts::FRAC_1_SQRT_2)
}

#[inline]
pub(super) fn sigmoid_stable(eta: f64) -> f64 {
    if eta >= 0.0 {
        let z = (-eta).exp();
        1.0 / (1.0 + z)
    } else {
        let z = eta.exp();
        z / (1.0 + z)
    }
}

#[inline]
pub(super) fn softplus_stable(eta: f64) -> f64 {
    if eta > 32.0 {
        eta
    } else if eta < -32.0 {
        eta.exp()
    } else {
        eta.max(0.0) + (1.0 + (-eta.abs()).exp()).ln()
    }
}
/// Solve $A x = b$ for symmetric positive-(semi)definite $p \times p$ matrix $A$ using
/// partial-pivoting Gaussian elimination with adaptive diagonal floor (`>= 1e-12`).
pub(super) fn solve_linear_f64(
    ws: &tg_core::Workspace,
    a_in: &[f64],
    b_in: &[f64],
    p: usize,
    diag_damping: f64,
) -> tg_core::Result<tg_core::WorkspaceBuffer<f64>> {
    let mut a = ws.copy(a_in)?;
    let mut b = ws.copy(b_in)?;
    for i in 0..p {
        a[i * p + i] += diag_damping.max(1e-12);
    }

    for col in 0..p {
        let mut piv = col;
        let mut max_abs = a[col * p + col].abs();
        for row in (col + 1)..p {
            let v = a[row * p + col].abs();
            if v > max_abs {
                max_abs = v;
                piv = row;
            }
        }
        if piv != col {
            for k in col..p {
                a.swap(col * p + k, piv * p + k);
            }
            b.swap(col, piv);
        }
        let diag = a[col * p + col];
        if diag.abs() <= 1e-13 {
            continue;
        }
        let inv_diag = 1.0 / diag;
        for row in (col + 1)..p {
            let factor = a[row * p + col] * inv_diag;
            if factor == 0.0 {
                continue;
            }
            a[row * p + col] = 0.0;
            for k in (col + 1)..p {
                a[row * p + k] -= factor * a[col * p + k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = ws.alloc_filled(p, 0.0_f64)?;
    for row in (0..p).rev() {
        let diag = a[row * p + row];
        if diag.abs() <= 1e-13 {
            x[row] = 0.0;
            continue;
        }
        let mut acc = b[row];
        for k in (row + 1)..p {
            acc -= a[row * p + k] * x[k];
        }
        x[row] = acc / diag;
    }
    Ok(x)
}

/// Invert a $p \times p$ symmetric Fisher / covariance matrix via pivoted Gauss-Jordan elimination.
pub(super) fn invert_matrix_f64(
    ws: &tg_core::Workspace,
    a_in: &[f64],
    p: usize,
    diag_damping: f64,
) -> tg_core::Result<tg_core::WorkspaceBuffer<f64>> {
    let mut aug = ws.alloc_filled(p * 2 * p, 0.0_f64)?;
    let w = 2 * p;
    for r in 0..p {
        for c in 0..p {
            aug[r * w + c] = a_in[r * p + c];
        }
        aug[r * w + r] += diag_damping.max(1e-12);
        aug[r * w + p + r] = 1.0;
    }

    for col in 0..p {
        let mut piv = col;
        let mut max_abs = aug[col * w + col].abs();
        for row in (col + 1)..p {
            let v = aug[row * w + col].abs();
            if v > max_abs {
                max_abs = v;
                piv = row;
            }
        }
        if piv != col {
            for k in 0..w {
                aug.swap(col * w + k, piv * w + k);
            }
        }
        let diag = aug[col * w + col];
        if diag.abs() <= 1e-13 {
            continue;
        }
        let inv_diag = 1.0 / diag;
        for k in col..w {
            aug[col * w + k] *= inv_diag;
        }
        for row in 0..p {
            if row == col {
                continue;
            }
            let factor = aug[row * w + col];
            if factor == 0.0 {
                continue;
            }
            for k in col..w {
                aug[row * w + k] -= factor * aug[col * w + k];
            }
        }
    }

    let mut inv = ws.alloc_filled(p * p, 0.0_f64)?;
    for r in 0..p {
        for c in 0..p {
            inv[r * p + c] = aug[r * w + p + c];
        }
    }
    Ok(inv)
}
