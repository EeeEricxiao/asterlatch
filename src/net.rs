//! Tiny fixed-shape inference. Model files are row-major PyTorch weights then bias.
//! Transpose on load so one activation can update a contiguous vector of outputs.

pub(crate) struct Weights<'a>(&'a [u8]);

impl<'a> Weights<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    fn take(&mut self) -> Result<f32, &'static str> {
        let Some((a, b)) = self.0.split_first_chunk::<4>() else {
            return Err("truncated weight array");
        };
        self.0 = b;
        let v = f32::from_le_bytes(*a);
        if !v.is_finite() || v.abs() > 128. {
            return Err("invalid model weight");
        }
        Ok(v)
    }

    pub fn finish(self) -> Result<(), &'static str> {
        if !self.0.is_empty() {
            return Err("trailing model data");
        }
        Ok(())
    }
}

pub(crate) struct Linear<const IN: usize, const OUT: usize> {
    weights: Vec<[f32; OUT]>,
    bias: [f32; OUT],
}

impl<const IN: usize, const OUT: usize> Linear<IN, OUT> {
    pub fn read(source: &mut Weights<'_>) -> Result<Self, &'static str> {
        let mut weights = vec![[0f32; OUT]; IN];
        let mut bias = [0f32; OUT];
        for j in 0..OUT {
            for column in weights.iter_mut() {
                column[j] = source.take()?;
            }
        }
        for b in &mut bias {
            *b = source.take()?;
        }
        Ok(Self { weights, bias })
    }

    #[inline]
    pub fn apply(&self, x: &[f32; IN]) -> [f32; OUT] {
        let mut y = self.bias;
        for (column, &v) in self.weights.iter().zip(x) {
            for (out, &w) in y.iter_mut().zip(column) {
                *out += w * v;
            }
        }
        y
    }

    #[inline]
    pub fn hidden(&self, x: &[f32; IN]) -> [f32; OUT] {
        self.apply(x).map(|v| v.max(v * 0.0625))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_square_transpose() {
        let bytes: Vec<_> = [1f32, 2., 3., -8., 4., 5., 1., -2.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut r = Weights::new(&bytes);
        let fc = Linear::<3, 2>::read(&mut r).unwrap();
        assert_eq!(fc.apply(&[2., 1., 0.]), [5., -14.]);
        assert_eq!(fc.hidden(&[2., 1., 0.]), [5., -14. / 16.]);
        assert!(r.finish().is_ok());
    }

    #[test]
    fn invalid_and_trailing_weights() {
        for x in [f32::NAN, f32::INFINITY, 129.] {
            assert!(Weights::new(&x.to_le_bytes()).take().is_err());
        }
        assert!(Weights::new(&[0; 3]).take().is_err());
        assert!(Weights::new(&[0; 1]).finish().is_err());
    }
}
