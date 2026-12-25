//! Helpers for passes that read the 6 face neighbors. A neighbor outside the grid reads as the border cell itself.
//!
//! The passes add neighbors in the order `+x, -x, +y, -y, +z, -z`, because float sums depend on the order.

/// Start index of the row along z of the `+x, -x, +y, -y` neighbors of row `(x, y)`.
#[inline]
pub fn side_rows([nx, ny, nz]: [usize; 3], x: usize, y: usize) -> [usize; 4] {
    let row = |x: usize, y: usize| (x * ny + y) * nz;
    [row((x + 1).min(nx - 1), y), row(x.saturating_sub(1), y), row(x, (y + 1).min(ny - 1)), row(x, y.saturating_sub(1))]
}

/// Write the `+z` neighbors of `row` to `up` and the `-z` neighbors to `down`.
#[inline]
pub fn shift_row<T: Copy>(row: &[T], up: &mut [T], down: &mut [T]) {
    let last = row.len() - 1;
    up[..last].copy_from_slice(&row[1..]);
    up[last] = row[last];
    down[1..].copy_from_slice(&row[..last]);
    down[0] = row[0];
}

/// Replace a subnormal value by zero, because XLA flushes subnormals on the CPU.
#[inline(always)]
pub fn flush(value: f32) -> f32 {
    if value.abs() < f32::MIN_POSITIVE {
        0.0
    } else {
        value
    }
}

/// One value for each ordered material pair. The 256 by 256 layout needs no bounds check for `u8` materials.
pub struct PairTable(Box<[f32; 65_536]>);

impl PairTable {
    /// Fill the pairs of `n` materials; other pairs hold zero.
    pub fn new(n: usize, value: impl Fn(usize, usize) -> f32) -> Self {
        let mut table: Box<[f32; 65_536]> = vec![0.0; 65_536].into_boxed_slice().try_into().unwrap();
        for first in 0..n {
            for second in 0..n {
                table[first << 8 | second] = value(first, second);
            }
        }
        Self(table)
    }

    #[inline(always)]
    pub fn get(&self, first: u8, second: u8) -> f32 {
        self.0[(first as usize) << 8 | second as usize]
    }
}

/// One row along z: its materials, its values, and the one material that fills it inside the shell, if any.
#[derive(Clone, Copy)]
pub struct Row<'a> {
    materials: &'a [u8],
    values: &'a [f32],
    inside: Option<u8>,
}

/// The rows of a material grid and a value grid of one shape, with buffers for the neighbors along z.
pub struct Rows<'a> {
    shape: [usize; 3],
    materials: &'a [u8],
    values: &'a [f32],
    inside: Vec<Option<u8>>,
    shifted_materials: [Vec<u8>; 2],
    shifted_values: [Vec<f32>; 2],
}

impl<'a> Rows<'a> {
    pub fn new(shape: [usize; 3], materials: &'a [u8], values: &'a [f32]) -> Self {
        let nz = shape[2];
        let inside = |row: &[u8]| {
            let differs = row[1..nz - 1].iter().fold(0, |any, &m| any | (m ^ row[1]));
            (differs == 0).then_some(row[1])
        };
        Self {
            shape,
            materials,
            values,
            inside: materials.chunks_exact(nz).map(inside).collect(),
            shifted_materials: [vec![0; nz], vec![0; nz]],
            shifted_values: [vec![0.0; nz], vec![0.0; nz]],
        }
    }

    fn row(&self, start: usize) -> Row<'a> {
        let nz = self.shape[2];
        let cells = start..start + nz;
        Row { materials: &self.materials[cells.clone()], values: &self.values[cells], inside: self.inside[start / nz] }
    }

    /// Add `share * (neighbor value - own value)` over the 6 neighbors to each cell of row `(x, y)`.
    #[inline]
    pub fn add_gains(&mut self, gain: &mut [f32], share: &PairTable, x: usize, y: usize) {
        let own = self.row((x * self.shape[1] + y) * self.shape[2]);
        for side in side_rows(self.shape, x, y) {
            add_gain(gain, share, own, self.row(side));
        }
        let ([material_up, material_down], [up, down]) = (&mut self.shifted_materials, &mut self.shifted_values);
        shift_row(own.materials, material_up, material_down);
        shift_row(own.values, up, down);
        for (materials, values) in [(material_up, up), (material_down, down)] {
            add_gain(gain, share, own, Row { materials, values, inside: own.inside });
        }
    }
}

/// Add the gain from one neighbor row. A row pair with equal values adds zero, so it is skipped.
#[inline]
fn add_gain(gain: &mut [f32], share: &PairTable, own: Row, other: Row) {
    if own.values == other.values {
        return;
    }
    let pairs = own.materials.iter().zip(other.materials);
    let gaps = own.values.iter().zip(other.values).map(|(here, there)| there - here);
    let (Some(m), Some(other_m)) = (own.inside, other.inside) else {
        for ((gain, (&m, &other_m)), gap) in gain.iter_mut().zip(pairs).zip(gaps) {
            *gain += share.get(m, other_m) * gap;
        }
        return;
    };
    // One share fits all cells but the outer two at each end, where the shell can be on either side of the pair.
    let last = gain.len() - 1;
    let ends = [0, 1, last - 1, last].map(|z| {
        let gap = other.values[z] - own.values[z];
        (z, gain[z] + share.get(own.materials[z], other.materials[z]) * gap)
    });
    let share = share.get(m, other_m);
    for (gain, gap) in gain.iter_mut().zip(gaps) {
        *gain += share * gap;
    }
    for (z, value) in ends {
        gain[z] = value;
    }
}
