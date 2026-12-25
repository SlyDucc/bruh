//! Support pass: unsupported solids break or fall, as `physics/support.py`.
//!
//! A set of cells is one bit per cell, in 64-bit words along z, so one operation moves support for 64 columns.
//! Support distance counts the sideways and hanging steps from bearing ground. Upward steps cost nothing. No span
//! between 3 and 1000 exists, so three steps decide every cell.

use crate::bf16::to_f32;
use crate::chem::{effective_density, Chem, GAS, LIQUID, POWDER, SOLID};
use crate::grid::World;
use crate::rng::Key;

const UNSUPPORTED_FALL: i32 = 0;
const UNSUPPORTED_BREAK: i32 = 1;
const MAX_STEPS: i32 = 3;
/// The distance of a cell that no support reaches, and the span that always holds.
const UNREACHED: i32 = 1000;

/// The bit layout: row `(x, y)` takes `width` words at `(x * ny + y) * width`.
#[derive(Clone, Copy)]
struct Layout {
    nx: usize,
    ny: usize,
    nz: usize,
    width: usize,
}

impl Layout {
    fn row(&self, x: usize, y: usize) -> usize {
        (x * self.ny + y) * self.width
    }

    fn words(&self) -> usize {
        self.nx * self.ny * self.width
    }

    /// The bits of word `w` that are cells between the two z walls.
    fn between_walls(&self, w: usize) -> u64 {
        let start = w * 64;
        let below = |end: usize| if end >= start + 64 { !0 } else { (1u64 << end.saturating_sub(start)) - 1 };
        below(self.nz - 1) & if w == 0 { !1 } else { !0 }
    }
}

pub fn run(world: &mut World, chem: &Chem, _key: Key, _phase: u32) {
    let grid = Layout { nx: world.nx, ny: world.ny, nz: world.nz, width: world.nz.div_ceil(64) };
    let [solid, powder] = pack_states(world, chem, grid);
    let mut reached = powder;
    ground_shell(grid, &solid, &mut reached);
    flood_up(grid, &solid, &mut reached);
    let mut open = unreached_interior(grid, &solid, &reached);
    let mut falls = Vec::new();
    for distance in 1..=MAX_STEPS + 1 {
        if open.iter().all(|&word| word == 0) {
            break;
        }
        // A cell still open here lies at `distance` or farther, so shorter spans fail now.
        release(world, chem, grid, &mut open, &mut falls, if distance > MAX_STEPS { UNREACHED } else { distance });
        if distance <= MAX_STEPS {
            step_sideways_and_down(grid, &solid, &mut reached);
            flood_up(grid, &solid, &mut reached);
            open.iter_mut().zip(&reached).for_each(|(open, reached)| *open &= !reached);
        }
    }
    if !falls.is_empty() {
        drop_runs(world, chem, grid, &falls);
    }
}

/// Return the solid cells and the powder cells as bits.
fn pack_states(world: &World, chem: &Chem, grid: Layout) -> [Vec<u64>; 2] {
    let is = |state| chem.state.map(|own| (own == state) as u64);
    let (is_solid, is_powder) = (is(SOLID), is(POWDER));
    let mut solid = vec![0; grid.words()];
    let mut powder = vec![0; grid.words()];
    let rows = world.material.chunks_exact(grid.nz);
    let words = solid.chunks_exact_mut(grid.width).zip(powder.chunks_exact_mut(grid.width));
    for (row, (solid, powder)) in rows.zip(words) {
        for (start, cells) in row.chunks(8).enumerate() {
            let (word, shift) = (start / 8, start % 8 * 8);
            let one_material = cells.iter().fold(true, |same, &id| same & (id == cells[0]));
            if one_material {
                let run = (1u64 << cells.len()) - 1;
                solid[word] |= (run * is_solid[cells[0] as usize]) << shift;
                powder[word] |= (run * is_powder[cells[0] as usize]) << shift;
                continue;
            }
            for (z, &id) in cells.iter().enumerate() {
                solid[word] |= is_solid[id as usize] << (shift + z);
                powder[word] |= is_powder[id as usize] << (shift + z);
            }
        }
    }
    [solid, powder]
}

/// Solids in the floor and in the four side walls bear load. The roof does not.
fn ground_shell(grid: Layout, solid: &[u64], reached: &mut [u64]) {
    for x in 0..grid.nx {
        for y in 0..grid.ny {
            let whole_row = x == 0 || x == grid.nx - 1 || y == 0;
            for w in 0..grid.width {
                let i = grid.row(x, y) + w;
                reached[i] |= solid[i] & if whole_row { !0 } else { !grid.between_walls(w) };
            }
        }
    }
}

/// Carry support up through solids at no cost.
fn flood_up(grid: Layout, solid: &[u64], reached: &mut [u64]) {
    for (solid, reached) in solid.chunks_exact(grid.ny * grid.width).zip(reached.chunks_exact_mut(grid.ny * grid.width))
    {
        for i in grid.width..reached.len() {
            reached[i] |= reached[i - grid.width] & solid[i];
        }
    }
}

/// Carry support one step sideways or down, from solid to solid.
fn step_sideways_and_down(grid: Layout, solid: &[u64], reached: &mut [u64]) {
    let source: Vec<u64> = reached.iter().zip(solid).map(|(reached, solid)| reached & solid).collect();
    let plane = grid.ny * grid.width;
    for x in 0..grid.nx {
        for y in 0..grid.ny {
            for w in 0..grid.width {
                let i = grid.row(x, y) + w;
                let mut offer = source[i] << 1 | source[i] >> 1;
                if w > 0 {
                    offer |= source[i - 1] >> 63;
                }
                if w + 1 < grid.width {
                    offer |= source[i + 1] << 63;
                }
                if x > 0 {
                    offer |= source[i - plane];
                }
                if x + 1 < grid.nx {
                    offer |= source[i + plane];
                }
                if y + 1 < grid.ny {
                    offer |= source[i + grid.width];
                }
                reached[i] |= offer & solid[i];
            }
        }
    }
}

fn unreached_interior(grid: Layout, solid: &[u64], reached: &[u64]) -> Vec<u64> {
    let mut open = vec![0; grid.words()];
    for x in 1..grid.nx - 1 {
        for y in 1..grid.ny - 1 {
            for w in 0..grid.width {
                let i = grid.row(x, y) + w;
                open[i] = solid[i] & !reached[i] & grid.between_walls(w);
            }
        }
    }
    open
}

/// Take the cells with a span below `distance` out of `open`: break them now, or add them to `falls`.
fn release(world: &mut World, chem: &Chem, grid: Layout, open: &mut [u64], falls: &mut Vec<u64>, distance: i32) {
    for (i, word) in open.iter_mut().enumerate() {
        let start = i / grid.width * grid.nz + i % grid.width * 64;
        for z in set_bits(*word) {
            let cell = start + z;
            let id = world.material[cell] as usize;
            if chem.span[id] >= distance {
                continue;
            }
            *word &= !(1 << z);
            if chem.unsupported[id] == UNSUPPORTED_BREAK && chem.break_into[id] >= 0 {
                world.material[cell] = chem.break_into[id] as u8;
                world.age[cell] = 0;
                world.burn[cell] = 0;
                if let Some(moisture) = world.moisture.as_deref_mut() {
                    moisture[cell] = 0;
                }
            } else if chem.unsupported[id] == UNSUPPORTED_FALL {
                falls.resize(grid.words(), 0);
                falls[i] |= 1 << z;
            }
        }
    }
}

/// Drop each vertical run of falling cells by one cell when a lighter fluid lies below it.
///
/// The displaced fluid goes to the top of the run. Runs of one column never overlap, so their order does not matter.
fn drop_runs(world: &mut World, chem: &Chem, grid: Layout, falls: &[u64]) {
    let density = |world: &World, cell| effective_density(chem, world.material[cell], to_f32(world.temp[cell]));
    for x in 1..grid.nx - 1 {
        for y in 2..grid.ny - 1 {
            for w in 0..grid.width {
                let i = grid.row(x, y) + w;
                for z in set_bits(falls[i] & !falls[i - grid.width]) {
                    let bottom = world.at(x, y, w * 64 + z);
                    let below = bottom - grid.nz;
                    let state = chem.state[world.material[below] as usize];
                    if !(state == GAS || state == LIQUID) || density(world, below) >= density(world, bottom) {
                        continue;
                    }
                    let height = (y..grid.ny).take_while(|&y| falls[grid.row(x, y) + w] >> z & 1 == 1).count();
                    for step in 0..height {
                        world.swap_matter(below + step * grid.nz, bottom + step * grid.nz);
                    }
                }
            }
        }
    }
}

/// Iterate over the positions of the set bits, lowest first.
fn set_bits(mut word: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let bit = word.trailing_zeros() as usize;
        word &= word.wrapping_sub(1);
        (bit < 64).then_some(bit)
    })
}
