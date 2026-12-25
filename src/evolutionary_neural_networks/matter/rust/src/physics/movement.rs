//! Move pass: gravity and flow by exchange inside 2x2x2 blocks, as `matter_physics/physics/move/`.
//!
//! Corner `i` of a block has the inner offsets `(dx, dy, dz)` in its bits, high to low. The mirror reverses the inner
//! x and z axes, which sends corner `i` to `i ^ 5`. Every cell moves at most once per call, so a block's result is a
//! set of separate swaps and can be written while later rules read the registers.

use crate::bf16::to_f32;
use crate::chem::{effective_density, warm_density, Chem, GAS, LIQUID, POWDER, SOLID};
use crate::grid::{any_set, block_offset, classify, World};
use crate::rng::{split, uniform, Key};

/// How many cells away a liquid can find a drop.
const DROP_REACH: usize = 8;
/// The weight of a solid and of the space outside the grid.
const BLOCKED: u8 = 255;
/// Directions that `downhill` allows.
const ALONG_X: u8 = 1;
const ALONG_Z: u8 = 2;
const VERTICAL: [(usize, usize); 4] = [(2, 0), (3, 1), (6, 4), (7, 5)];
const SIDEWAYS: [(usize, usize); 8] = [(0, 4), (1, 5), (2, 6), (3, 7), (0, 1), (2, 3), (4, 5), (6, 7)];

pub fn run(world: &mut World, chem: &Chem, key: Key, phase: u32) {
    exchange(world, chem, key, phase, false, None);
}

/// The two random streams of a call. The draw of a block depends on its index alone, so settled blocks draw nothing.
struct Draws<'a> {
    mirror: Key,
    sideways: Key,
    blocks: usize,
    /// One entry per cell: the directions in which a liquid may leave it.
    downhill: &'a [u8],
}

/// The flat cell index of each corner, and whether the block's pairs along x, y and z stay inside the grid.
struct Place {
    block: usize,
    cells: [usize; 8],
    inside: [bool; 3],
}

/// Which blocks of one row of blocks along z hold two or more movable materials. A block with one movable material
/// can change only by the rise of a warm gas.
struct Mixed {
    /// The smallest and the largest movable material over the four cells at one z. The first entry repeats at the end
    /// for the wrapped pair.
    low: Vec<u8>,
    high: Vec<u8>,
    blocks: Vec<bool>,
}

impl Mixed {
    fn new(nz: usize) -> Self {
        Self { low: vec![0; nz + 1], high: vec![0; nz + 1], blocks: vec![false; nz / 2] }
    }

    /// Fill `blocks` for the blocks over `rows`. `solid` holds 255 for a solid cell.
    fn read(&mut self, material: &[u8], solid: &[u8], rows: [usize; 4], offset: usize) {
        let nz = 2 * self.blocks.len();
        let (low, high) = (&mut self.low[..nz], &mut self.high[..nz]);
        low.fill(255);
        high.fill(0);
        for row in rows {
            let cells = material[row..row + nz].iter().zip(&solid[row..row + nz]);
            for ((low, high), (&id, &solid)) in low.iter_mut().zip(&mut *high).zip(cells) {
                *low = (*low).min(id | solid);
                *high = (*high).max(id & !solid);
            }
        }
        (self.low[nz], self.high[nz]) = (self.low[0], self.high[0]);
        let line = offset..offset + nz;
        let pairs = self.low[line.clone()].as_chunks::<2>().0.iter().zip(self.high[line].as_chunks::<2>().0);
        for (mixed, (low, high)) in self.blocks.iter_mut().zip(pairs) {
            *mixed = high[0].max(high[1]) > low[0].min(low[1]);
        }
    }

    /// Write 1 to `out` for each cell along z whose block is not mixed.
    fn fill_single(&self, offset: usize, out: &mut [u8]) {
        let last = out.len() - 1;
        let (wrapped, line) = out[..].split_at_mut(offset);
        for (cells, &mixed) in line.chunks_mut(2).zip(&self.blocks) {
            cells.fill(!mixed as u8);
        }
        wrapped.fill(!self.blocks[last / 2] as u8);
    }
}

/// Swap two rows of values where `$swaps` is 1. The exclusive or keeps the loop free of branches, so it vectorizes.
macro_rules! swap_where {
    ($values:expr, $kind:ty, [$first:ident, $second:ident], $swaps:ident) => {
        let (head, tail) = $values.split_at_mut($second);
        let rows = head[$first..$first + $swaps.len()].iter_mut().zip(&mut tail[..$swaps.len()]);
        for ((a, b), &swap) in rows.zip(&*$swaps) {
            let change = (*a ^ *b) * swap as $kind;
            *a ^= change;
            *b ^= change;
        }
    };
}

/// Swap the pairs of one gas in the rows `below` and `above` where the lower cell is lighter and `open` is 1.
/// `gas_density` holds NaN for other matter, so no comparison with it succeeds.
fn rise(
    world: &mut World,
    gas_density: &[f32; 256],
    [below, above]: [usize; 2],
    open: &mut [u8],
    density: &mut [Vec<f32>; 2],
) {
    let nz = open.len();
    for (density, row) in density.iter_mut().zip([below, above]) {
        let cells = world.material[row..row + nz].iter().zip(&world.temp[row..row + nz]);
        for (density, (&id, &temp)) in density.iter_mut().zip(cells) {
            *density = warm_density(gas_density[id as usize], to_f32(temp));
        }
    }
    let ids = world.material[below..below + nz].iter().zip(&world.material[above..above + nz]);
    let [lower, upper] = density;
    for ((open, (id, id_above)), (lower, upper)) in open.iter_mut().zip(ids).zip(lower.iter().zip(upper)) {
        *open &= (id == id_above) as u8 & (lower < upper) as u8;
    }
    if !any_set(open) {
        return;
    }
    swap_where!(world.temp, u16, [below, above], open);
    swap_where!(world.charge, i8, [below, above], open);
    swap_where!(world.burn, u8, [below, above], open);
    swap_where!(world.age, u8, [below, above], open);
    if let Some(moisture) = world.moisture.as_deref_mut() {
        swap_where!(moisture, u8, [below, above], open);
    }
}

/// Return the directions in which a liquid may leave each cell, toward its partners in the blocks at `[ox, _, oz]`.
///
/// A direction is set when that partner is the first cell of a shortest level path to a drop: every cell on the path,
/// and the cell below its end, is lighter than the liquid. A liquid that can fall straight down gets no direction.
fn downhill(world: &World, chem: &Chem, [ox, _, oz]: [usize; 3]) -> Vec<u8> {
    let (nx, ny, nz) = (world.nx, world.ny, world.nz);
    let ranks: [u8; 256] = std::array::from_fn(|id| match chem.state[id] {
        GAS => 0,
        SOLID => BLOCKED,
        _ => (1 + chem.density[..chem.n].iter().filter(|&&other| chem.density[id] > other).count()) as u8,
    });
    let liquid = chem.state.map(|state| (state == LIQUID) as u8);
    let toward_next: Vec<u8> = (0..nz).map(|z| if z % 2 == oz { 255 } else { 0 }).collect();
    let mut bits = vec![0; world.cell_count()];
    let (mut weight, mut barrier) = (vec![0; nx * nz], vec![BLOCKED; nx * nz]);
    // One blocked cell around the layer.
    let width = nz + 2;
    let mut entry = vec![BLOCKED; (nx + 2) * width];
    for y in 0..ny {
        let is_wet = |x: usize| {
            let row = world.at(x, y, 0);
            world.material[row..row + nz].iter().fold(0, |any, &id| any | liquid[id as usize]) != 0
        };
        if !(0..nx).any(is_wet) {
            continue;
        }
        let rows = weight.chunks_exact_mut(nz).zip(barrier.chunks_exact_mut(nz));
        for (x, (weight, barrier)) in rows.enumerate() {
            let row = world.at(x, y, 0);
            weight.iter_mut().zip(&world.material[row..]).for_each(|(weight, &id)| *weight = ranks[id as usize]);
            if y > 0 {
                let below = &world.material[row - nz..row];
                barrier.iter_mut().zip(below).for_each(|(barrier, &id)| *barrier = ranks[id as usize]);
            }
        }
        for _ in 0..DROP_REACH {
            for (x, (weight, barrier)) in weight.chunks_exact(nz).zip(barrier.chunks_exact(nz)).enumerate() {
                let entry = &mut entry[(x + 1) * width + 1..][..nz];
                for ((entry, &weight), &barrier) in entry.iter_mut().zip(weight).zip(barrier) {
                    *entry = weight.max(barrier);
                }
            }
            let mut changed = 0;
            for (x, (weight, barrier)) in weight.chunks_exact(nz).zip(barrier.chunks_exact_mut(nz)).enumerate() {
                let around = |x: usize, z: usize| &entry[x * width + z..][..nz];
                let (right, left, front, back) = (around(x + 2, 1), around(x, 1), around(x + 1, 2), around(x + 1, 0));
                let partner = if x % 2 == ox { right } else { left };
                let bits = &mut bits[world.at(x, y, 0)..][..nz];
                let (weight, barrier, toward_next) = (&weight[..nz], &mut barrier[..nz], &toward_next[..nz]);
                for z in 0..nz {
                    let partner_z = front[z] & toward_next[z] | back[z] & !toward_next[z];
                    let found = ((partner[z] < weight[z]) as u8 * ALONG_X) | ((partner_z < weight[z]) as u8 * ALONG_Z);
                    bits[z] |= found * (barrier[z] >= weight[z]) as u8;
                    let lowest = barrier[z].min(right[z]).min(left[z]).min(front[z]).min(back[z]);
                    changed |= barrier[z] ^ lowest;
                    barrier[z] = lowest;
                }
            }
            if changed == 0 {
                break;
            }
        }
    }
    bits
}

/// Swap cells inside the blocks of `phase`. `powders_only` keeps the swaps that involve a powder and drops the
/// sideways rule. Callers pass `blocked` only with `powders_only`: a cell with it set never
/// moves, and the slice has one entry per cell.
pub fn exchange(world: &mut World, chem: &Chem, key: Key, phase: u32, powders_only: bool, blocked: Option<&[bool]>) {
    let [ox, oy, oz] = block_offset(phase);
    let (nx, ny, nz) = (world.nx, world.ny, world.nz);
    let downhill = if powders_only { Vec::new() } else { downhill(world, chem, [ox, oy, oz]) };
    let draws =
        Draws { mirror: split(key, 0), sideways: split(key, 1), blocks: world.cell_count() / 8, downhill: &downhill };
    // Every cell belongs to one block, so a swap never changes the class of a cell that is read later.
    let solid = classify(world.material, &chem.state.map(|state| if state == SOLID { 255 } else { 0 }));
    let mut gas_density = [f32::NAN; 256];
    for (id, density) in gas_density.iter_mut().enumerate().filter(|&(id, _)| chem.state[id] == GAS) {
        *density = chem.density[id];
    }
    let mut mixed = Mixed::new(nz);
    let mut open = vec![0; nz];
    let mut density = [vec![0.0; nz], vec![0.0; nz]];
    for bx in 0..nx / 2 {
        for by in 0..ny / 2 {
            let (x, y) = (2 * bx + ox, 2 * by + oy);
            let (x1, y1) = ((x + 1) % nx, (y + 1) % ny);
            let rows = [world.at(x, y, 0), world.at(x, y1, 0), world.at(x1, y, 0), world.at(x1, y1, 0)];
            mixed.read(world.material, &solid, rows, oz);
            if !powders_only && y + 1 < ny {
                for pair in [[rows[0], rows[1]], [rows[2], rows[3]]] {
                    mixed.fill_single(oz, &mut open);
                    rise(world, &gas_density, pair, &mut open, &mut density);
                }
            }
            for (bz, _) in mixed.blocks.iter().enumerate().filter(|(_, &mixed)| mixed) {
                let z = 2 * bz + oz;
                let z1 = if z + 1 == nz { 0 } else { z + 1 };
                let place = Place {
                    block: (bx * (ny / 2) + by) * (nz / 2) + bz,
                    cells: std::array::from_fn(|i| rows[i >> 1] + if i & 1 == 0 { z } else { z1 }),
                    inside: [x + 1 < nx, y + 1 < ny, z + 1 < nz],
                };
                settle_block(world, chem, &draws, place, powders_only, blocked);
            }
        }
    }
}

/// The registers of one block after the mirror. The rules read them, and swaps go to the world.
struct Block<'a, 'b> {
    world: &'a mut World<'b>,
    cells: [usize; 8],
    material: [u8; 8],
    state: [u8; 8],
    density: [f32; 8],
    moved: [bool; 8],
    inside: [bool; 3],
}

impl Block<'_, '_> {
    #[inline]
    fn swap(&mut self, a: usize, b: usize) {
        self.moved[a] = true;
        self.moved[b] = true;
        self.world.swap_matter(self.cells[a], self.cells[b]);
    }

    /// A denser movable cell swaps with the cell below it. `gases` selects the pairs of two gases or the other pairs.
    fn fall(&mut self, powders_only: bool, gases: bool) {
        for (upper, lower) in VERTICAL {
            let (above, below) = (self.state[upper], self.state[lower]);
            let powders = (above == POWDER) as u8 + (below == POWDER) as u8;
            if above != SOLID
                && below != SOLID
                && powders != 2
                && (above == GAS && below == GAS) == gases
                && (powders == 1 || !powders_only)
                && self.density[lower] < self.density[upper]
                && !self.moved[upper]
                && !self.moved[lower]
            {
                self.swap(upper, lower);
            }
        }
    }

    /// A cell of the state `slider`, powder or liquid, that cannot fall slides down to a lighter fluid beside or across the block.
    ///
    /// The registers of the target stay as they are: `fall` has swapped every source above a lighter fluid, so a later
    /// source above this target is held up with either density.
    fn slide(&mut self, slider: u8) {
        let [inside_x, _, inside_z] = self.inside;
        for upper in [2, 3, 6, 7] {
            let below = upper ^ 2;
            let can_fall = self.state[below] != SOLID && self.density[below] < self.density[upper];
            if self.state[upper] != slider || can_fall || self.moved[upper] {
                continue;
            }
            for (target, inside) in [(below ^ 4, inside_x), (below ^ 1, inside_z), (below ^ 5, inside_x && inside_z)] {
                let fluid = self.state[target] == GAS || self.state[target] == LIQUID;
                if inside && fluid && self.density[target] < self.density[upper] && !self.moved[target] {
                    self.swap(upper, target);
                    break;
                }
            }
        }
    }

    /// A liquid spreads into a lighter cell on its way to a drop, or a gas into a gas of another material, by the chance
    /// of the source. `mover` selects the liquids or the gases.
    fn spread(&mut self, chem: &Chem, draws: &Draws, block: usize, mover: u8) {
        for (a, b) in SIDEWAYS {
            let (inside, way) = if a ^ b == 4 { (self.inside[0], ALONG_X) } else { (self.inside[2], ALONG_Z) };
            if !inside || self.moved[a] || self.moved[b] || self.state[a] == SOLID || self.state[b] == SOLID {
                continue;
            }
            let spreads = |source: usize, target: usize| {
                let may_go = if mover == GAS {
                    self.state[target] == GAS && self.material[a] != self.material[b]
                } else {
                    self.density[target] < self.density[source] && draws.downhill[self.cells[source]] & way != 0
                };
                self.state[source] == mover
                    && may_go
                    && uniform(draws.sideways, source * draws.blocks + block)
                        < chem.spread_chance[self.material[source] as usize]
            };
            if spreads(a, b) || spreads(b, a) {
                self.swap(a, b);
            }
        }
    }
}

fn settle_block(
    world: &mut World,
    chem: &Chem,
    draws: &Draws,
    place: Place,
    powders_only: bool,
    blocked: Option<&[bool]>,
) {
    let flip = if uniform(draws.mirror, place.block) < 0.5 { 5 } else { 0 };
    let cells: [usize; 8] = std::array::from_fn(|i| place.cells[i ^ flip]);
    let material: [u8; 8] = cells.map(|cell| world.material[cell]);
    let mut block = Block {
        state: material.map(|id| chem.state[id as usize]),
        density: std::array::from_fn(|i| effective_density(chem, material[i], to_f32(world.temp[cells[i]]))),
        moved: blocked.map_or([false; 8], |blocked| cells.map(|cell| blocked[cell])),
        inside: place.inside,
        world,
        cells,
        material,
    };
    let has_depth = block.inside[1];
    if has_depth {
        block.fall(powders_only, false);
    }
    if !powders_only {
        if has_depth {
            block.slide(LIQUID);
        }
        block.spread(chem, draws, place.block, LIQUID);
        if has_depth {
            block.fall(false, true);
        }
    }
    if has_depth {
        block.slide(POWDER);
    }
    if !powders_only {
        block.spread(chem, draws, place.block, GAS);
    }
}
