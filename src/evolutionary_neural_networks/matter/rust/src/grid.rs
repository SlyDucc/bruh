//! One world's cell fields, borrowed from the caller's arrays, and the 2x2x2 block layout.
//!
//! The flat index of `[x, y, z]` is `(x * ny + y) * nz + z`, as in the NumPy arrays. Gravity acts toward `y = 0`.

pub struct World<'a> {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub material: &'a mut [u8],
    /// bfloat16 bits, degrees.
    pub temp: &'a mut [u16],
    pub charge: &'a mut [i8],
    pub burn: &'a mut [u8],
    pub age: &'a mut [u8],
    /// bfloat16 bits.
    pub light: &'a mut [u16],
    /// bfloat16 bits at half resolution on each axis.
    pub odor: &'a mut [u16],
    /// bfloat16 bits at half resolution on each axis.
    pub sound: &'a mut [u16],
    pub dig_progress: Option<&'a mut [u8]>,
    pub moisture: Option<&'a mut [u8]>,
    /// Present when the face solver moves the fluids.
    pub flow: Option<Flow<'a>>,
}

/// Fluid motion on the faces of the cells. A face points from its cell toward the next cell on the axis.
pub struct Flow<'a> {
    /// Pa, one value per cell.
    pub pressure_pa: &'a mut [f32],
    /// Three grids in a row, one per axis.
    pub velocity_m_s: &'a mut [f32],
    /// Volume waiting to cross each face, in cells, laid out as the velocity.
    pub displacement: &'a mut [f32],
    /// Vertical counterflow with zero net flux, shape `[nx, ny - 1, nz]`.
    pub exchange_m_s: &'a mut [f32],
    /// In cells, shape `[nx, ny - 1, nz]`.
    pub exchange_displacement: &'a mut [f32],
}

impl World<'_> {
    pub fn shape(&self) -> [usize; 3] {
        [self.nx, self.ny, self.nz]
    }

    pub fn cell_count(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    #[inline(always)]
    pub fn at(&self, x: usize, y: usize, z: usize) -> usize {
        (x * self.ny + y) * self.nz + z
    }

    /// Exchange the matter of two cells. Light, odor, sound and dig progress belong to the place and stay.
    #[inline]
    pub fn swap_matter(&mut self, a: usize, b: usize) {
        self.material.swap(a, b);
        self.temp.swap(a, b);
        self.charge.swap(a, b);
        self.burn.swap(a, b);
        self.age.swap(a, b);
        if let Some(moisture) = self.moisture.as_deref_mut() {
            moisture.swap(a, b);
        }
    }
}

/// Return `table[material]` for each cell. The wide table lets the compiler read many cells at once.
pub fn classify(material: &[u8], table: &[u8; 256]) -> Vec<u8> {
    let table = table.map(u32::from);
    let mut out = vec![0; material.len()];
    out.iter_mut().zip(material).for_each(|(class, &id)| *class = table[id as usize] as u8);
    out
}

/// Return whether any byte is not zero.
#[inline]
pub fn any_set(row: &[u8]) -> bool {
    row.iter().fold(0, |any, &value| any | value) != 0
}

/// Flat index steps to the next cell on each axis.
pub fn strides([_, ny, nz]: [usize; 3]) -> [usize; 3] {
    [ny * nz, nz, 1]
}

/// Call `row(start)` with the flat index of `[x, y, 1]` for each row of `nz - 2` cells inside the outer shell.
pub fn interior_rows([nx, ny, nz]: [usize; 3], mut row: impl FnMut(usize)) {
    for x in 1..nx - 1 {
        for y in 1..ny - 1 {
            row((x * ny + y) * nz + 1);
        }
    }
}

/// Mark the cells of the outer shell.
pub fn shell_mask(shape: [usize; 3]) -> Vec<bool> {
    let mut shell = vec![true; shape.iter().product()];
    interior_rows(shape, |start| shell[start..start + shape[2] - 2].fill(false));
    shell
}

/// The `(x, y, z)` block offset of a phase in `0..8`: one bit per axis.
pub fn block_offset(phase: u32) -> [usize; 3] {
    let p = phase as usize % 8;
    [p & 1, (p >> 1) & 1, (p >> 2) & 1]
}
