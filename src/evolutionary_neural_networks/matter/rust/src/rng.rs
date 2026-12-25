//! JAX-compatible threefry2x32 draws, so each cell gets the same number as in the JAX passes.
//!
//! With `jax_threefry_partitionable` on, the draw at a flat index depends only on the key and that index.
//! A pass can therefore draw for active cells alone and still match the full-grid JAX arrays.

pub type Key = [u32; 2];

#[inline(always)]
fn threefry(key: Key, x: [u32; 2]) -> [u32; 2] {
    let ks = [key[0], key[1], key[0] ^ key[1] ^ 0x1BD1_1BDA];
    const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
    let mut a = x[0].wrapping_add(ks[0]);
    let mut b = x[1].wrapping_add(ks[1]);
    let mut round = 0;
    while round < 5 {
        let rotations = ROTATIONS[round % 2];
        let mut i = 0;
        while i < 4 {
            a = a.wrapping_add(b);
            b = b.rotate_left(rotations[i]) ^ a;
            i += 1;
        }
        a = a.wrapping_add(ks[(round + 1) % 3]);
        b = b.wrapping_add(ks[(round + 2) % 3]).wrapping_add(round as u32 + 1);
        round += 1;
    }
    [a, b]
}

/// `jax.random.fold_in(key, data)`.
pub fn fold_in(key: Key, data: u32) -> Key {
    threefry(key, [0, data])
}

/// Element `index` of `jax.random.split(key, n)`; the value does not depend on `n`.
pub fn split(key: Key, index: u32) -> Key {
    threefry(key, [0, index])
}

/// The 32 random bits at flat `index` of `jax.random.bits(key, shape)`.
#[inline(always)]
pub fn bits(key: Key, index: usize) -> u32 {
    let [a, b] = threefry(key, [0, index as u32]);
    a ^ b
}

/// The value at flat `index` of `jax.random.uniform(key, shape)`, in `[0, 1)`.
#[inline(always)]
pub fn uniform(key: Key, index: usize) -> f32 {
    (bits(key, index) >> 9) as f32 * (1.0 / 8_388_608.0)
}

/// Fill `out` with the uniform values at flat indices `start..start + out.len()`; the loop vectorizes.
#[inline]
pub fn fill_uniform(key: Key, start: usize, out: &mut [f32]) {
    for (i, value) in out.iter_mut().enumerate() {
        *value = uniform(key, start + i);
    }
}

/// `jax.random.randint(key, shape, 0, span)` as int32, at one flat index.
pub struct RandInt {
    high: Key,
    low: Key,
    span: u32,
    multiplier: u32,
}

impl RandInt {
    pub fn new(key: Key, span: u32) -> Self {
        let half = 65_536 % span;
        Self { high: split(key, 0), low: split(key, 1), span, multiplier: half.wrapping_mul(half) % span }
    }

    #[inline(always)]
    pub fn at(&self, index: usize) -> u32 {
        let high = (bits(self.high, index) % self.span).wrapping_mul(self.multiplier);
        high.wrapping_add(bits(self.low, index) % self.span) % self.span
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The expected numbers come from `jax.random` with `PRNGKey(7)`.
    #[test]
    fn draws_match_jax() {
        let key = fold_in([0, 7], 12345);
        assert_eq!(key, [3187294848, 248916179]);
        assert_eq!(split(key, 2), [3509752718, 247491862]);
        assert_eq!(uniform(key, (2 * 5 + 3) * 6 + 4), 0.338_447_93);
        assert_eq!(bits(key, 0), 2380884285);
        assert_eq!(bits(key, 33), 3888410786);
        let choice = RandInt::new(key, 6);
        let drawn: Vec<u32> = (0..12).map(|index| choice.at(index)).collect();
        assert_eq!(drawn, [4, 5, 3, 1, 3, 5, 2, 4, 0, 3, 4, 4]);
    }
}
