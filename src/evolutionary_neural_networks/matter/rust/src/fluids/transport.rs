//! Whole-parcel moves along closed loops of faces whose waiting volume reached one cell.

use crate::fluids::parcels::gather;
use crate::grid::{interior_rows, strides, World};
use crate::rng::{uniform, Key};

/// Priority of a spilling face that is ready, above every bulk face.
const SPILL: f32 = 2.0;

/// Move the parcels, each at most one cell, and add the moved cells to `reserved`. `reserved` holds the shell.
pub fn run(world: &mut World, spill: &[Vec<bool>; 3], reserved: &mut [bool], key: Key) {
    let targets = ready_moves(world, spill, reserved, key);
    let moves = closed_loops(&targets, world.cell_count());
    for &(_, target) in &moves {
        reserved[target] = true;
    }
    gather(world, &moves);
}

/// List `(cell, neighbor)` for each cell with a ready outward face: the strongest one, with a draw for ties.
fn ready_moves(world: &World, spill: &[Vec<bool>; 3], reserved: &[bool], key: Key) -> Vec<(usize, usize)> {
    let shape = world.shape();
    let steps = strides(shape);
    let cells = world.cell_count();
    let waiting = &world.flow.as_ref().expect("transport needs flow fields").displacement;
    let mut beside_ready = vec![false; cells];
    for (axis, step) in steps.into_iter().enumerate() {
        for face in (0..cells - step).filter(|face| waiting[axis * cells + face].abs() >= 1.0) {
            beside_ready[face] = true;
            beside_ready[face + step] = true;
        }
    }
    let mut out = Vec::new();
    interior_rows(shape, |start| {
        for cell in start..start + shape[2] - 2 {
            if !beside_ready[cell] || reserved[cell] {
                continue;
            }
            // Directions follow the draw array of the JAX pass: per axis, first backward, then forward.
            let mut best = (0.0, 0.0, cell);
            let mut consider = |direction: usize, face: usize, sign: f32, neighbor: usize| {
                let axis = direction / 2;
                let volume = waiting[axis * cells + face];
                // A spill exchanges the gas across the same face, so both ends get the same priority.
                let pair = spill[axis][face] && volume.abs() >= 1.0;
                let score = if pair { SPILL } else { sign * volume };
                if score < 1.0 || score < best.0 || reserved[neighbor] {
                    return;
                }
                let draw = uniform(key, direction * cells + cell);
                if score > best.0 || draw > best.1 {
                    best = (score, draw, neighbor);
                }
            };
            for (axis, step) in steps.into_iter().enumerate() {
                consider(2 * axis, cell - step, -1.0, cell - step);
                consider(2 * axis + 1, cell, 1.0, cell + step);
            }
            if best.2 != cell {
                out.push((cell, best.2));
            }
        }
    });
    out
}

/// Keep the moves on closed loops. A chain that only feeds a loop would overwrite the parcel that enters it.
fn closed_loops(moves: &[(usize, usize)], cells: usize) -> Vec<(usize, usize)> {
    const NONE: u32 = u32::MAX;
    let mut move_of = vec![NONE; if moves.is_empty() { 0 } else { cells }];
    for (index, &(cell, _)) in moves.iter().enumerate() {
        move_of[cell] = index as u32;
    }
    let mut seen_by = vec![NONE; moves.len()];
    let mut out = Vec::new();
    for start in 0..moves.len() {
        let mut at = start as u32;
        while at != NONE && seen_by[at as usize] == NONE {
            seen_by[at as usize] = start as u32;
            at = move_of[moves[at as usize].1];
        }
        if at == NONE || seen_by[at as usize] != start as u32 {
            continue;
        }
        let first = at;
        loop {
            let (cell, target) = moves[at as usize];
            out.push((cell, target));
            at = move_of[target];
            if at == first {
                break;
            }
        }
    }
    out
}
