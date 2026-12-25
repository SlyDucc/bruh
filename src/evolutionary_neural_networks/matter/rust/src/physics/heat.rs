//! Heat pass: conduction, boundary temperatures and phase changes, as `matter_physics/physics/heat.py`.

use crate::bf16::to_f32;
use crate::chem::Chem;
use crate::grid::World;
use crate::rng::{bits, Key};
use crate::stencil::{flush, PairTable, Rows};

/// Six neighbors at this cap move at most 3/4 of a cell's heat.
const MAX_PAIR_SHARE: f32 = 0.125;

fn share_table(chem: &Chem) -> PairTable {
    let capacity = |m: usize| chem.density[m] * chem.heat_capacity[m];
    let factor = chem.heat_speedup * chem.tick_s / (chem.cell_size_m * chem.cell_size_m);
    PairTable::new(chem.n, |cell, neighbor| {
        let (cap, other_cap) = (capacity(cell), capacity(neighbor));
        let (k, other_k) = (chem.diffusivity[cell] * cap, chem.diffusivity[neighbor] * other_cap);
        let sum = k + other_k;
        let pair = if sum > 0.0 { 2.0 * k * other_k / sum } else { 0.0 };
        let conductance = (pair * factor).min(MAX_PAIR_SHARE * cap.min(other_cap));
        if cap > 0.0 {
            conductance / cap
        } else {
            0.0
        }
    })
}

/// The temperatures at which each material changes, or infinities.
struct Limits {
    high: [f32; 256],
    low: [f32; 256],
}

impl Limits {
    fn new(chem: &Chem) -> Self {
        let limit = |into: i32, value: f32, never: f32| if into >= 0 { value } else { never };
        Self {
            high: std::array::from_fn(|m| limit(chem.high_into[m], chem.temp_high[m], f32::INFINITY)),
            low: std::array::from_fn(|m| limit(chem.low_into[m], chem.temp_low[m], f32::NEG_INFINITY)),
        }
    }

    /// Return whether a cell of a row passed a threshold. `inside` is the material that fills it between the ends.
    #[inline]
    fn passed(&self, materials: &[u8], temps: &[f32], inside: Option<u8>) -> bool {
        let over = |m: u8, t: f32| (t > self.high[m as usize]) | (t < self.low[m as usize]);
        let Some(m) = inside else {
            return materials.iter().zip(temps).fold(false, |any, (&m, &t)| any | over(m, t));
        };
        let last = temps.len() - 1;
        let (high, low) = (self.high[m as usize], self.low[m as usize]);
        over(materials[0], temps[0])
            | over(materials[last], temps[last])
            | (temps[1..last].iter().fold(0, |count, &t| count + ((t > high) | (t < low)) as u32) > 0)
    }
}

/// Change the cells of a row past a threshold of their material; the high threshold comes first.
fn change_phases(world: &mut World, chem: &Chem, limits: &Limits, start: usize, temps: &[f32]) {
    for (index, &t) in (start..).zip(temps) {
        let m = world.material[index] as usize;
        let into = if t > limits.high[m] {
            chem.high_into[m]
        } else if t < limits.low[m] {
            chem.low_into[m]
        } else {
            continue;
        };
        world.material[index] = into as u8;
        world.burn[index] = 0;
        world.age[index] = 0;
        if let Some(moisture) = world.moisture.as_deref_mut() {
            moisture[index] = 0;
        }
    }
}

/// Round to bfloat16 up or down at random, so that the mean stays exact; one hash of the cell index gives the draw.
#[inline]
fn store(out: &mut [u16], temp: &[f32], first: u32) {
    for ((index, out), &value) in (0u32..).zip(out).zip(temp) {
        let mixed = first.wrapping_add(index).wrapping_mul(0x9E37_79B1);
        let draw = (mixed ^ (mixed >> 15)).wrapping_mul(0x85EB_CA6B) >> 16;
        *out = (value.to_bits().wrapping_add(draw) >> 16) as u16;
    }
}

pub fn run(world: &mut World, chem: &Chem, key: Key, _phase: u32) {
    let share = chem.heat_share.get_or_init(|| share_table(chem));
    let limits = Limits::new(chem);
    let offset = bits(key, 0);
    let shape @ [nx, ny, nz] = [world.nx, world.ny, world.nz];
    let temp: Vec<f32> = world.temp.iter().map(|&bits| to_f32(bits)).collect();
    let mut warmed = vec![0.0; nz];
    // The neighbors of a row read its old material, so the phase changes wait until the end.
    let mut changes = Vec::new();
    let mut rows = Rows::new(shape, world.material, &temp);
    for x in 0..nx {
        for y in 0..ny {
            let row = x * ny + y;
            let cells = row * nz..(row + 1) * nz;
            if y == 0 || y == ny - 1 {
                warmed.fill(if y == 0 { chem.geo_temp } else { chem.sky_temp });
            } else {
                rows.gains(&mut warmed, share, x, y);
                for (value, &old) in warmed.iter_mut().zip(&temp[cells.clone()]) {
                    *value = flush(old + *value);
                }
            }
            if limits.passed(&world.material[cells.clone()], &warmed, rows.inside(row)) {
                changes.push((cells.start, warmed.clone()));
            }
            store(&mut world.temp[cells.clone()], &warmed, offset.wrapping_add(cells.start as u32));
        }
    }
    for (start, temps) in changes {
        change_phases(world, chem, &limits, start, &temps);
    }
}
