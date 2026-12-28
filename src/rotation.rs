//! Small robust attitude fit on the sphere. The lens is held fixed.

use crate::{Axes, FOCAL, V3};

#[derive(Clone, Copy)]
pub(crate) struct Constraint {
    pub ray: V3,
    pub target: V3,
    pub weight: f64,
}

fn solve(a: [[f64; 3]; 3], v: V3) -> Option<V3> {
    // Symmetric positive definite when at least two distinct sight lines constrain roll.
    let mut l = [[0.; 3]; 3];
    let tol = 1e-10 * (a[0][0] + a[1][1] + a[2][2]);
    for i in 0..3 {
        for j in 0..=i {
            let mut entry = a[i][j];
            for (&x, &y) in l[i][..j].iter().zip(&l[j][..j]) {
                entry -= x * y;
            }
            l[i][j] = if i == j {
                if entry <= tol || !entry.is_finite() {
                    return None;
                }
                entry.sqrt()
            } else {
                entry / l[j][j]
            };
        }
    }
    let mut x = v.array();
    for i in 0..3 {
        for j in 0..i {
            x[i] -= l[i][j] * x[j];
        }
        x[i] /= l[i][i];
    }
    for i in (0..3).rev() {
        for j in i + 1..3 {
            x[i] -= l[j][i] * x[j];
        }
        x[i] /= l[i][i];
    }
    Some(V3(x[0], x[1], x[2]))
}

fn step(axes: Axes, points: &[Constraint], width: f64) -> Option<V3> {
    let mut h = [[0.; 3]; 3];
    let mut b = V3::default();
    let scale2 = (FOCAL / width).powi(2);
    for p in points {
        let target = axes.inverse(p.target);
        let delta = p.ray - target;
        let w = p.weight / (1. + scale2 * delta.dot(delta));
        // For a right perturbation, D(ω) r ≈ r + ω × r.
        // The normal equations reduce to Σw(I−rrᵀ) ω = Σw(r × target).
        b = b + p.ray.cross(target) * w;
        let r = p.ray.array();
        for i in 0..3 {
            h[i][i] += w;
            for j in 0..3 {
                h[i][j] -= w * r[i] * r[j];
            }
        }
    }
    solve(h, b)
}

pub(crate) fn update(axes: Axes, omega: V3) -> Option<Axes> {
    let angle = omega.norm();
    if !angle.is_finite() || angle > 0.03 {
        return None;
    }
    let (a, b) = if angle < 1e-7 {
        (1. - angle * angle / 6., 0.5 - angle * angle / 24.)
    } else {
        (
            angle.sin() / angle,
            0.5 * ((0.5 * angle).sin() / (0.5 * angle)).powi(2),
        )
    };
    let rotate = |v| {
        let cross = omega.cross(v);
        axes.apply(v + cross * a + omega.cross(cross) * b)
    };
    Axes::new(rotate(Axes::IDENTITY.z), rotate(Axes::IDENTITY.x))
}

pub(crate) fn fit(axes: Axes, points: &[Constraint]) -> Option<Axes> {
    let mut current = axes;
    for width in [1.5, 0.5, 0.15, 0.08, 0.08, 0.08] {
        current = update(current, step(current, points, width)?)?;
    }
    Some(current)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_and_bad_system() {
        let a = [[4., 2., 1.], [2., 5., 2.], [1., 2., 6.]];
        let x = solve(a, V3(5., -2., 3.)).unwrap();
        for (row, t) in a.iter().zip([5., -2., 3.]) {
            assert!((V3(row[0], row[1], row[2]).dot(x) - t).abs() < 1e-10);
        }
        assert!(solve([[0.; 3]; 3], V3(1., 2., 3.)).is_none());
        assert!(fit(Axes::IDENTITY, &[]).is_none());
        assert!(update(Axes::IDENTITY, V3(1., 0., 0.)).is_none());
    }

    #[test]
    fn genuine_rotation_and_outlier() {
        let truth = Axes::new(V3(0.01, -0.1, -0.93), V3(0.3, -0.8, 0.1)).unwrap();
        let start = update(truth, V3(0.00013, -0.00017, 0.0011)).unwrap();
        let mut stars = Vec::new();
        for i in -4..=4 {
            for j in -4..=4 {
                let ray = V3::ray([i as f64 * 240., j as f64 * 240.]);
                stars.push(Constraint {
                    ray,
                    target: truth.apply(ray),
                    weight: 1.,
                });
            }
        }
        let exact = fit(start, &stars).unwrap();
        assert!(exact.x.arcseconds(truth.x).unwrap() < 1e-8);
        assert!(fit(start, &[stars[0]; 20]).is_none());
        for j in (0..stars.len()).step_by(10) {
            let ray = stars[j].ray;
            let shifted = (ray + V3(0.0002, 0., 0.)).unit().unwrap();
            stars[j].target = truth.apply(shifted);
        }
        let robust = fit(start, &stars).unwrap();
        assert!(robust.z.arcseconds(truth.z).unwrap() < 0.02);
        assert!(robust.x.arcseconds(truth.x).unwrap() < 0.1);
        assert!(robust.x.dot(robust.y).abs() < 1e-14);
        assert!((robust.x.cross(robust.y) - robust.z).norm() < 1e-14);
    }
}
