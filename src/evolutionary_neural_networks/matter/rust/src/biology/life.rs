//! Light, age and emit rules, as `matter/biology/life/`.
//!
//! Emits read a snapshot taken after aging. Draws happen only for cells that pass every other test of a slot.

use crate::bf16::{from_f32, to_f32};
use crate::chem::{Chem, E_MAX};
use crate::grid::{any_set, classify, World};
use crate::rng::{split, uniform, Key, RandInt};

/// Emit directions of `matter_physics/schema/base.py`.
const UP: i32 = 0;
const DOWN: i32 = 1;
const ANY: i32 = 2;
/// Batch code of an emit that replaces its own cell. Batches write in code order.
const SELF_CODE: usize = 8;
/// Target offset for each batch code before `SELF_CODE`: up, down, then the 6 faces of an `any` draw.
const OFFSETS: [[isize; 3]; SELF_CODE] =
    [[0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
/// Rows that XLA multiplies in one run before it multiplies the runs; the split changes the last bit.
const PRODUCT_RUN: usize = 16;

/// Store the light of each cell. The top two rows have light 1, and the shell transparency never counts.
fn store_light(world: &mut World, chem: &Chem) {
    let (ny, nz) = (world.ny, world.nz);
    let one = from_f32(1.0);
    let interior = ny - 2;
    let padding = interior.next_multiple_of(PRODUCT_RUN) - interior;
    let dims = classify(world.material, &chem.transparency.map(|share| (share != 1.0) as u8));
    let mut above = vec![1.0f32; nz];
    let mut run = vec![1.0f32; nz];
    let mut lit = vec![1; nz];
    let planes = world.material.chunks_exact(ny * nz).zip(dims.chunks_exact(ny * nz));
    for (light, (material, dims)) in world.light.chunks_exact_mut(ny * nz).zip(planes) {
        light[interior * nz..].fill(one);
        above.fill(1.0);
        run.fill(1.0);
        lit.fill(1);
        for from_top in 0..interior {
            if (padding + from_top) % PRODUCT_RUN == 0 {
                above.iter_mut().zip(&mut run).for_each(|(above, run)| *above *= std::mem::replace(run, 1.0));
            }
            let row = (interior - from_top) * nz;
            let (below, own) = light[row - nz..row + nz].split_at_mut(nz);
            // A clear cell keeps the product, and a product of zero stays zero.
            if dims[row..row + nz].iter().zip(&lit).fold(0, |any, (dim, lit)| any | dim & lit) == 0 {
                below.copy_from_slice(own);
                continue;
            }
            for (run, &id) in run.iter_mut().zip(&material[row..row + nz]) {
                *run *= chem.transparency[id as usize];
            }
            let shares = above.iter().zip(&run);
            for ((light, lit), (above, run)) in below.iter_mut().zip(&mut lit).zip(shares) {
                *light = from_f32(above * run);
                *lit = (above * run != 0.0) as u8;
            }
            if !any_set(&lit) {
                light[..row - nz].fill(0);
                break;
            }
        }
    }
}

/// Add one tick of age, apply `age_into`, and return the cells whose new material can emit.
fn advance_age(world: &mut World, chem: &Chem) -> Vec<usize> {
    const AGES: u8 = 1;
    const EMITS: u8 = 2;
    let mut kinds = [0; 256];
    for material in 0..chem.n {
        if chem.max_age[material] > 0 && chem.age_into[material] >= 0 {
            kinds[material] |= AGES;
        }
        let mut slots = material * E_MAX..(material + 1) * E_MAX;
        if slots.any(|slot| chem.emit_product[slot] >= 0 && chem.emit_chance[slot] > 0.0) {
            kinds[material] |= EMITS;
        }
    }
    let mut emitters = Vec::new();
    world.age.iter_mut().for_each(|age| *age = age.saturating_add(1));
    for (row, classes) in classify(world.material, &kinds).chunks_exact(world.nz).enumerate() {
        if !any_set(classes) {
            continue;
        }
        for (cell, &class) in (row * world.nz..).zip(classes).filter(|(_, &class)| class != 0) {
            let mut material = world.material[cell] as usize;
            if class & AGES != 0 && world.age[cell] as i32 >= chem.max_age[material] {
                material = chem.age_into[material] as usize;
                world.material[cell] = material as u8;
                world.age[cell] = 0;
                world.burn[cell] = 0;
            }
            if kinds[material] & EMITS != 0 {
                emitters.push(cell);
            }
        }
    }
    emitters
}

/// Return the cell at an offset, or `None` outside the grid.
fn shifted(world: &World, cell: usize, [dx, dy, dz]: [isize; 3]) -> Option<usize> {
    let (row, z) = (cell / world.nz, cell % world.nz);
    let x = (row / world.ny).checked_add_signed(dx).filter(|&x| x < world.nx)?;
    let y = (row % world.ny).checked_add_signed(dy).filter(|&y| y < world.ny)?;
    let z = z.checked_add_signed(dz).filter(|&z| z < world.nz)?;
    Some(world.at(x, y, z))
}

/// The state that every emit slot reads.
struct Snapshot {
    material: Vec<u8>,
    moisture: Option<Vec<u8>>,
}

/// One emit that passed its tests: the batch code, the source cell, and its `(material, slot)` table index.
struct Emit {
    code: usize,
    source: usize,
    rule: usize,
}

impl Snapshot {
    /// Return whether one of the 26 neighbors holds `need`.
    fn touches(&self, world: &World, cell: usize, need: i32) -> bool {
        (0..27).filter(|&i| i != 13).any(|i| {
            let offset = [i / 9 - 1, i / 3 % 3 - 1, i % 3 - 1];
            shifted(world, cell, offset).is_some_and(|neighbor| self.material[neighbor] as i32 == need)
        })
    }

    /// Return the moisture below a cell in `0..=1`, clamped to the capacity of the material there.
    fn moisture_below(&self, chem: &Chem, below: Option<usize>) -> f32 {
        let (Some(cell), Some(moisture)) = (below, &self.moisture) else { return 0.0 };
        (moisture[cell] as f32 * (1.0 / 255.0)).min(chem.water_capacity[self.material[cell] as usize])
    }

    fn allows(&self, world: &World, chem: &Chem, cell: usize, rule: usize) -> bool {
        let temp = to_f32(world.temp[cell]);
        if chem.emit_product[rule] < 0
            || temp < chem.emit_temp_lo[rule]
            || temp > chem.emit_temp_hi[rule]
            || to_f32(world.light[cell]) < chem.emit_min_light[rule]
        {
            return false;
        }
        let below = shifted(world, cell, [0, -1, 0]);
        let (need, need_below) = (chem.emit_need[rule], chem.emit_need_below[rule]);
        (need_below < 0 || below.is_some_and(|below| self.material[below] as i32 == need_below))
            && self.moisture_below(chem, below) >= chem.emit_need_moisture_below[rule]
            && (need < 0 || self.touches(world, cell, need))
    }

    /// Return the emits of one slot in write order.
    fn slot_emits(&self, world: &World, chem: &Chem, emitters: &[usize], slot: usize, key: Key) -> Vec<Emit> {
        let chance_key = split(key, 0);
        let faces = RandInt::new(split(key, 1), 6);
        let mut emits = Vec::new();
        for &source in emitters {
            let rule = self.material[source] as usize * E_MAX + slot;
            let chance = chem.emit_chance[rule];
            if chance > 0.0 && self.allows(world, chem, source, rule) && uniform(chance_key, source) < chance {
                let code = match chem.emit_dir[rule] {
                    UP => 0,
                    DOWN => 1,
                    ANY => 2 + faces.at(source) as usize,
                    _ => SELF_CODE,
                };
                emits.push(Emit { code, source, rule });
            }
        }
        emits.sort_by_key(|emit| emit.code);
        emits
    }
}

/// Write the emits into free cells, first come first served, and drain the cell below each emit that wrote.
fn apply_emits(world: &mut World, chem: &Chem, key: Key, emitters: &[usize]) {
    let snapshot =
        Snapshot { material: world.material.to_vec(), moisture: world.moisture.as_deref().map(<[u8]>::to_vec) };
    let mut written = vec![false; world.cell_count()];
    for slot in 0..E_MAX {
        for Emit { code, source, rule } in snapshot.slot_emits(world, chem, emitters, slot, split(key, slot as u32)) {
            let target = if code == SELF_CODE { Some(source) } else { shifted(world, source, OFFSETS[code]) };
            let free =
                |&cell: &usize| !written[cell] && (code == SELF_CODE || chem.empty[world.material[cell] as usize]);
            let Some(target) = target.filter(free) else { continue };
            written[target] = true;
            world.material[target] = chem.emit_product[rule] as u8;
            world.age[target] = 0;
            world.burn[target] = 0;
            let below = shifted(world, source, [0, -1, 0]);
            if let (Some(below), Some(moisture)) = (below, world.moisture.as_deref_mut()) {
                let drain = (chem.emit_consume_moisture_below[rule] * 255.0).round_ties_even() as i32;
                moisture[below] = (moisture[below] as i32 - drain).max(0) as u8;
            }
        }
    }
}

fn clamp_moisture(world: &mut World, chem: &Chem) {
    let Some(moisture) = world.moisture.as_deref_mut() else { return };
    let capacity = chem.water_capacity.map(|share| (share * 255.0).round_ties_even().clamp(0.0, 255.0) as u8);
    for (moisture, capacity) in moisture.iter_mut().zip(classify(world.material, &capacity)) {
        *moisture = (*moisture).min(capacity);
    }
}

pub fn run(world: &mut World, chem: &Chem, key: Key, _phase: u32) {
    store_light(world, chem);
    let emitters = advance_age(world, chem);
    if !emitters.is_empty() {
        apply_emits(world, chem, key, &emitters);
    }
    clamp_moisture(world, chem);
}
