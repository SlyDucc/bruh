//! Fields pass: diffusion and decay of odor and sound at half resolution, as `matter_physics/signals/fields.py`.

use crate::bf16::{from_f32, to_f32};
use crate::chem::Chem;
use crate::grid::World;
use crate::rng::Key;
use crate::stencil::{any_material, flush, shift_row, side_rows};

/// Half-life in seconds that gives a factor of 0.9 at a tick of 0.05 seconds.
const HALF_LIFE_S: f32 = 0.328_940_67;
const DIFFUSE_RATE_PER_S: f32 = 3.0;
/// Bound that keeps the 6-neighbor diffusion a convex combination.
const MAX_COEFF: f32 = 1.0 / 6.0;

/// Diffuse and decay `field` (bfloat16 bits of shape `shape`), then add `sources`.
fn spread(field: &mut [u16], shape: [usize; 3], chem: &Chem, sources: Option<&[f32]>) {
    if sources.is_none() && field.iter().fold(0, |any, &bits| any | bits) == 0 {
        return;
    }
    let coeff = (DIFFUSE_RATE_PER_S * chem.tick_s).min(MAX_COEFF);
    let decay = 0.5f32.powf(chem.tick_s / HALF_LIFE_S);
    let nz = shape[2];
    let old: Vec<f32> = field.iter().map(|&bits| flush(to_f32(bits))).collect();
    let (mut up, mut down) = (vec![0.0; nz], vec![0.0; nz]);
    let quiet = vec![0.0; nz];
    for (row, out) in field.chunks_exact_mut(nz).enumerate() {
        let start = row * nz;
        let own = &old[start..start + nz];
        let [a, b, c, d] = side_rows(shape, row / shape[1], row % shape[1]).map(|side| &old[side..side + nz]);
        shift_row(own, &mut up, &mut down);
        let (up, down) = (&up[..nz], &down[..nz]);
        let sources = sources.map_or(&quiet[..], |sources| &sources[start..start + nz]);
        let out = &mut out[..nz];
        for z in 0..nz {
            let near = a[z] + b[z] + c[z] + d[z] + up[z] + down[z];
            let gain = flush(coeff * flush(near - 6.0 * own[z]));
            let kept = flush(decay * flush(own[z] + gain)).max(0.0);
            out[z] = from_f32((kept + sources[z]).max(0.0));
        }
    }
}

/// Mean odor rate of each 2x2x2 block, or `None` when no cell smells.
fn pool_odor(world: &World, chem: &Chem) -> Option<Vec<f32>> {
    let (ny, nz) = (world.ny / 2, world.nz / 2);
    let mut pooled = None;
    for (row, materials) in world.material.chunks_exact(world.nz).enumerate() {
        if !any_material(materials, |m| chem.odor[m as usize] != 0.0) {
            continue;
        }
        let (x, y) = (row / world.ny / 2, row % world.ny / 2);
        let pooled = pooled.get_or_insert_with(|| vec![0.0; world.odor.len()]);
        let out = &mut pooled[(x * ny + y) * nz..][..nz];
        for (sum, pair) in out.iter_mut().zip(materials.as_chunks::<2>().0) {
            *sum += chem.odor[pair[0] as usize];
            *sum += chem.odor[pair[1] as usize];
        }
    }
    if let Some(pooled) = &mut pooled {
        pooled.iter_mut().for_each(|sum| *sum /= 8.0);
    }
    pooled
}

pub fn run(world: &mut World, chem: &Chem, _key: Key, _phase: u32) {
    let shape = [world.nx / 2, world.ny / 2, world.nz / 2];
    let sources = pool_odor(world, chem);
    spread(world.odor, shape, chem, sources.as_deref());
    spread(world.sound, shape, chem, None);
}
