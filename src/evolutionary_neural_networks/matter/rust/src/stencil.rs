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

/// The rows of a material grid and a value grid of one shape, with buffers for one row.
pub struct Rows<'a> {
    shape: [usize; 3],
    materials: &'a [u8],
    values: &'a [f32],
    /// The one material that fills a row inside the shell, if any.
    inside: Vec<Option<u8>>,
    /// The own materials and values with one more cell at each end, which repeats the border cell.
    padded_materials: Vec<u8>,
    padded_values: Vec<f32>,
    shares: [Shares; 6],
}

impl<'a> Rows<'a> {
    pub fn new(shape: [usize; 3], materials: &'a [u8], values: &'a [f32]) -> Self {
        let nz = shape[2];
        Self {
            shape,
            materials,
            values,
            inside: materials.chunks_exact(nz).map(inside).collect(),
            padded_materials: vec![0; nz + 2],
            padded_values: vec![0.0; nz + 2],
            shares: std::array::from_fn(|_| Shares { values: vec![0.0; nz], filled_for: None }),
        }
    }

    /// The one material that fills row `row` inside the shell, if any.
    #[inline]
    pub fn inside(&self, row: usize) -> Option<u8> {
        self.inside[row]
    }

    /// Write the sum of `share * (neighbor value - own value)` over the 6 neighbors for each cell of row `(x, y)`.
    #[inline]
    pub fn gains(&mut self, gain: &mut [f32], share: &PairTable, x: usize, y: usize) {
        let nz = self.shape[2];
        let row = x * self.shape[1] + y;
        let own = &self.materials[row * nz..][..nz];
        let here = &self.values[row * nz..][..nz];
        let sides = side_rows(self.shape, x, y);
        pad(own, &mut self.padded_materials);
        pad(here, &mut self.padded_values);
        let (materials, values) = (&self.padded_materials, &self.padded_values);
        let others = [&materials[2..], &materials[..nz]];
        for (side, shares) in self.shares.iter_mut().enumerate() {
            let (other, other_inside) = match sides.get(side) {
                Some(&start) => (&self.materials[start..][..nz], self.inside[start / nz]),
                None => (others[side - 4], self.inside[row]),
            };
            shares.fill(share, [own, other], [self.inside[row], other_inside]);
        }
        let [a, b, c, d] = sides.map(|start| &self.values[start..][..nz]);
        let (up, down) = (&values[2..][..nz], &values[..nz]);
        let [share_a, share_b, share_c, share_d, share_up, share_down] =
            self.shares.each_ref().map(|row| &row.values[..nz]);
        let gain = &mut gain[..nz];
        for z in 0..nz {
            let mut sum = share_a[z] * (a[z] - here[z]);
            sum += share_b[z] * (b[z] - here[z]);
            sum += share_c[z] * (c[z] - here[z]);
            sum += share_d[z] * (d[z] - here[z]);
            sum += share_up[z] * (up[z] - here[z]);
            sum += share_down[z] * (down[z] - here[z]);
            gain[z] = sum;
        }
    }
}

/// Return the one material that fills a row along z inside the shell, if any.
#[inline]
pub fn inside(row: &[u8]) -> Option<u8> {
    let differs = row[1..row.len() - 1].iter().fold(0, |any, &m| any | (m ^ row[1]));
    (differs == 0).then_some(row[1])
}

/// Write `table[m]` for each material `m` of a row. One value fits most rows between the shell cells.
#[inline]
pub fn look_up<T: Copy>(table: &[T; 256], row: &[u8], inside: Option<u8>, out: &mut [T]) {
    if let Some(m) = inside {
        let last = row.len() - 1;
        out.fill(table[m as usize]);
        out[0] = table[row[0] as usize];
        out[last] = table[row[last] as usize];
        return;
    }
    out.iter_mut().zip(row).for_each(|(out, &m)| *out = table[m as usize]);
}

/// Return whether `test` holds for a material of a row.
#[inline]
pub fn any_material(row: &[u8], test: impl Fn(u8) -> bool) -> bool {
    match inside(row) {
        Some(m) => test(m) || test(row[0]) || test(row[row.len() - 1]),
        None => row.iter().any(|&m| test(m)),
    }
}

/// Copy `row` to the middle of `padded` and repeat its border cells at both ends.
#[inline]
fn pad<T: Copy>(row: &[T], padded: &mut [T]) {
    let last = row.len() - 1;
    padded[1..last + 2].copy_from_slice(row);
    padded[0] = row[0];
    padded[last + 2] = row[last];
}

/// The share of each pair of two rows.
struct Shares {
    values: Vec<f32>,
    /// The materials that decide `values` when one pair fills both rows inside the shell: that pair and the four ends.
    /// The next row often has the same, and then its shares stand already.
    filled_for: Option<[u8; 6]>,
}

impl Shares {
    /// Look up the shares of two rows, given the material that fills each row inside the shell.
    #[inline]
    fn fill(&mut self, share: &PairTable, [own, other]: [&[u8]; 2], inside: [Option<u8>; 2]) {
        let [Some(m), Some(other_m)] = inside else {
            self.filled_for = None;
            for (out, (&m, &other_m)) in self.values.iter_mut().zip(own.iter().zip(other)) {
                *out = share.get(m, other_m);
            }
            return;
        };
        let last = own.len() - 1;
        let pairs = Some([m, other_m, own[0], other[0], own[last], other[last]]);
        if self.filled_for == pairs {
            return;
        }
        self.filled_for = pairs;
        self.values.fill(share.get(m, other_m));
        // A shifted row holds a shell cell one place further in.
        for z in [0, 1, last - 1, last] {
            self.values[z] = share.get(own[z], other[z]);
        }
    }
}
