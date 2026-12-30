use super::design::Design;
use super::linear::{sigmoid_stable, softplus_stable, solve_linear_f64};
use tg_core::{Result, Workspace};

struct IrlsAccumulator {
    log_obj: f64,
    grad: tg_core::WorkspaceBuffer<f64>,
    hess: tg_core::WorkspaceBuffer<f64>,
}

impl IrlsAccumulator {
    fn zeros(ws: &Workspace, p: usize) -> Result<Self> {
        Ok(Self {
            log_obj: 0.0,
            grad: ws.alloc_filled(p, 0.0_f64)?,
            hess: ws.alloc_filled(p * p, 0.0_f64)?,
        })
    }

    #[inline]
    fn add_row(&mut self, x: &[f64], y: f64, row_weight: f64, theta: &[f64], offset: f64) {
        let p = theta.len();
        let mut dot = offset;
        for k in 0..p {
            dot += theta[k] * x[k];
        }
        let mu = sigmoid_stable(dot);
        self.log_obj += row_weight * (y * dot - softplus_stable(dot));
        let diff = row_weight * (y - mu);
        let w = row_weight * (mu * (1.0 - mu)).max(1e-12);
        for r in 0..p {
            let xr = x[r];
            self.grad[r] += diff * xr;
            let wxr = w * xr;
            let row_off = r * p;
            for c in r..p {
                self.hess[row_off + c] += wxr * x[c];
            }
        }
    }

    fn finalize_symmetry(&mut self, p: usize) {
        for r in 0..p {
            for c in 0..r {
                self.hess[r * p + c] = self.hess[c * p + r];
            }
        }
    }

    fn merge(mut self, other: Self) -> Self {
        self.log_obj += other.log_obj;
        for (a, b) in self.grad.iter_mut().zip(other.grad.iter()) {
            *a += *b;
        }
        for (a, b) in self.hess.iter_mut().zip(other.hess.iter()) {
            *a += *b;
        }
        self
    }
}

pub(super) struct MpleSolution {
    pub(super) theta: tg_core::WorkspaceBuffer<f64>,
    pub(super) hess: tg_core::WorkspaceBuffer<f64>,
    pub(super) iterations: u32,
    pub(super) converged: bool,
}

pub(super) struct IrlsConfig {
    pub(super) p: usize,
    pub(super) neg_weight: f64,
    pub(super) l2_penalty: f64,
    pub(super) max_iters: u32,
    pub(super) tol: f64,
}

pub(super) fn fit_irls(
    ws: &Workspace,
    design: &Design<'_>,
    vertex_weights: Option<&[f64]>,
    cfg: IrlsConfig,
) -> Result<MpleSolution> {
    let IrlsConfig {
        p,
        neg_weight,
        l2_penalty,
        max_iters,
        tol,
    } = cfg;
    let mut theta = ws.alloc_filled(p, 0.0_f64)?;
    let mut converged = false;
    let mut iters_used = 0_u32;
    let eff_iters = max_iters.max(1);
    let mut last_hess = ws.alloc_filled(p * p, 0.0_f64)?;

    let eval_at = |th: &[f64]| -> Result<IrlsAccumulator> {
        let mut acc = design.try_fold(
            ws,
            || IrlsAccumulator::zeros(ws, p),
            |local, d, row| {
                let base_w = if d.is_edge { 1.0 } else { neg_weight };
                let weight = match vertex_weights {
                    Some(vw) => base_w * vw[d.u as usize] * vw[d.v as usize],
                    None => base_w,
                };
                local.add_row(row, if d.is_edge { 1.0 } else { 0.0 }, weight, th, 0.0);
            },
            IrlsAccumulator::merge,
        )?;
        acc.finalize_symmetry(p);
        if l2_penalty > 0.0 {
            for k in 0..p {
                acc.log_obj -= 0.5 * l2_penalty * th[k] * th[k];
                acc.grad[k] -= l2_penalty * th[k];
                acc.hess[k * p + k] += l2_penalty;
            }
        }
        Ok(acc)
    };

    let mut cur_acc = eval_at(&theta)?;
    for step in 0..eff_iters {
        ws.check_cancelled()?;
        iters_used = step + 1;
        last_hess.copy_from_slice(&cur_acc.hess);

        let grad_inf = cur_acc.grad.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if grad_inf <= tol * 0.1 {
            converged = true;
            break;
        }

        let mut delta =
            solve_linear_f64(ws, &cur_acc.hess, &cur_acc.grad, p, l2_penalty.max(1e-9))?;
        let max_step = delta.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if max_step > 5.0 {
            let scale = 5.0 / max_step;
            for d in &mut delta {
                *d *= scale;
            }
        }

        let mut alpha = 1.0_f64;
        let mut accepted_acc: Option<IrlsAccumulator> = None;
        let mut next_theta = ws.copy(&theta)?;
        for _bt in 0..12 {
            ws.check_cancelled()?;
            for k in 0..p {
                next_theta[k] = (theta[k] + alpha * delta[k]).clamp(-25.0, 25.0);
            }
            let cand = eval_at(&next_theta)?;
            if cand.log_obj >= cur_acc.log_obj - 1e-10 {
                accepted_acc = Some(cand);
                break;
            }
            alpha *= 0.5;
        }

        let Some(accepted) = accepted_acc else { break };
        let step_inf = theta
            .iter()
            .zip(next_theta.iter())
            .fold(0.0_f64, |m, (a, b)| m.max((b - a).abs()));
        theta = next_theta;
        cur_acc = accepted;
        last_hess.copy_from_slice(&cur_acc.hess);

        if step_inf <= tol {
            converged = true;
            break;
        }
    }

    Ok(MpleSolution {
        theta,
        hess: last_hess,
        iterations: iters_used,
        converged,
    })
}
