//! One tick of pressure, buoyancy, whole-parcel transport and gas diffusion (`matter_physics/fluids/flow.py`).

use crate::bf16::to_f32;
use crate::chem::{Chem, GAS, LIQUID};
use crate::fluids::parcels::{density_at, fluid_density, GRAVITY_M_S2, REST_M_S};
use crate::fluids::pressure::{faces, project, Faces};
use crate::fluids::{diffusion, transport};
use crate::grid::{interior_rows, shell_mask, strides, World};
use crate::physics::movement;
use crate::rng::{split, Key};

const NO_FLOW: &str = "the face solver needs a world with flow fields";

/// The powders fall by the block rules, then the fluids move through the faces.
pub fn run(world: &mut World, chem: &Chem, key: Key, phase: u32) {
    let shape = world.shape();
    let shell = shell_mask(shape);
    let rho = fluid_density(world, chem);
    let head = interface_head(world, chem, &rho);
    let predicted = predict(world, chem, &rho);
    let flow = world.flow.as_mut().expect(NO_FLOW);
    let mut velocity = project(chem, shape, &rho, head, predicted, flow.pressure_pa);
    for speed in velocity.iter_mut().flatten() {
        *speed = if speed.abs() < REST_M_S { 0.0 } else { *speed };
    }
    let spill = spill(world, chem, &rho, &mut velocity);
    store_motion(world, chem, &velocity);

    let old_material = world.material.to_vec();
    let old_temp = world.temp.to_vec();
    movement::exchange(world, chem, split(key, 0), phase, true, Some(&shell));
    let mut reserved: Vec<bool> =
        (0..world.cell_count()).map(|cell| shell[cell] || world.material[cell] != old_material[cell]).collect();
    counterflow(world, chem, &mut reserved);
    transport::run(world, &spill, &mut reserved, split(key, 1));
    let before_mixing = world.material.to_vec();
    diffusion::run(world, chem, split(key, 2), &reserved);

    let changed: Vec<bool> = (0..world.cell_count())
        .map(|cell| (reserved[cell] && !shell[cell]) || world.material[cell] != before_mixing[cell])
        .collect();
    let reload: Vec<bool> = (0..world.cell_count())
        .map(|cell| world.material[cell] != old_material[cell] || to_f32(world.temp[cell]) != to_f32(old_temp[cell]))
        .collect();
    refresh(world, chem, &changed, &reload);
}

/// Stop the faces of `changed` cells and rebuild the pressure below `reload` cells.
pub fn refresh(world: &mut World, chem: &Chem, changed: &[bool], reload: &[bool]) {
    let shape = world.shape();
    let steps = strides(shape);
    let cells = world.cell_count();
    let flow = world.flow.as_mut().expect(NO_FLOW);
    for cell in (0..cells).filter(|&cell| changed[cell]) {
        let position = [cell / steps[0], cell / steps[1] % shape[1], cell % shape[2]];
        for axis in 0..3 {
            // The JAX solver finds the lower neighbor by a roll, so the first cell also resets the last face.
            let lower = if position[axis] == 0 { cell + (shape[axis] - 1) * steps[axis] } else { cell - steps[axis] };
            for face in [axis * cells + cell, axis * cells + lower] {
                flow.velocity_m_s[face] = 0.0;
                flow.displacement[face] = 0.0;
            }
        }
        let [x, y, z] = position;
        for lower in [y.wrapping_sub(1), y].into_iter().filter(|&lower| lower < shape[1] - 1) {
            let face = (x * (shape[1] - 1) + lower) * shape[2] + z;
            flow.exchange_m_s[face] = 0.0;
            flow.exchange_displacement[face] = 0.0;
        }
    }
    if reload.contains(&true) {
        load_columns(world, chem, reload);
    }
}

/// Integrate the fluid weight down each column, and store it below each edit inside the same fluid run.
fn load_columns(world: &mut World, chem: &Chem, edited: &[bool]) {
    let [nx, ny, nz] = world.shape();
    let head_per_density = GRAVITY_M_S2 * chem.cell_size_m;
    for x in 0..nx {
        for z in 0..nz {
            let column = x * ny * nz + z;
            let Some(lowest) = (0..ny).find(|y| edited[column + y * nz]) else { continue };
            let inside = x > 0 && x < nx - 1 && z > 0 && z < nz - 1;
            let (mut load, mut dirty, mut above) = (0.0, false, 0.0);
            for y in (0..ny).rev() {
                let cell = column + y * nz;
                let shell = !inside || y == 0 || y == ny - 1;
                let rho = if shell { 0.0 } else { density_at(world, chem, cell) };
                let weight = rho * head_per_density;
                let ceiling = above == 0.0 && chem.state[world.material[cell] as usize] == GAS;
                // Gas pockets under different ceilings get equal pressure at equal height.
                let reference = if ceiling { weight * (ny as f32 - 2.0 - y as f32) } else { 0.0 };
                load = if weight > 0.0 { load + weight + reference } else { 0.0 };
                dirty = edited[cell] || (weight > 0.0 && dirty);
                if dirty {
                    world.flow.as_mut().expect(NO_FLOW).pressure_pa[cell] = load - 0.5 * weight;
                }
                if !dirty && y < lowest {
                    break;
                }
                above = rho;
            }
        }
    }
}

/// Pressure in Pa that a level surface between a gas and a liquid holds back: the head of half a cell.
fn interface_head(world: &World, chem: &Chem, rho: &[f32]) -> Faces {
    let shape = world.shape();
    let half_cell = (0.5 * 9.81_f64) as f32 * chem.cell_size_m;
    let mut out = faces(rho.len());
    for (axis, stride) in strides(shape).into_iter().enumerate() {
        interior_rows(shape, |start| {
            for cell in start..start + shape[2] - 2 {
                let state = |cell: usize| chem.state[world.material[cell] as usize];
                let surface = match (state(cell), state(cell + stride)) {
                    (LIQUID, GAS) => true,
                    (GAS, LIQUID) => axis != 1,
                    _ => false,
                };
                if surface {
                    out[axis][cell] = half_cell * (rho[cell] - rho[cell + stride]).abs();
                }
            }
        });
    }
    out
}

/// Smooth the face speeds by viscosity, slow them near walls, and add gravity.
fn predict(world: &World, chem: &Chem, rho: &[f32]) -> Faces {
    let shape = world.shape();
    let steps = strides(shape);
    let velocity: Vec<&[f32]> = world.flow.as_ref().expect(NO_FLOW).velocity_m_s.chunks(rho.len()).collect();
    let area = chem.cell_size_m * chem.cell_size_m;
    let spread: Vec<f32> = (0..rho.len())
        .map(|cell| {
            let viscosity = chem.viscosity[world.material[cell] as usize];
            viscosity / (if rho[cell] > 0.0 { rho[cell] } else { 1.0 }) * chem.tick_s / area
        })
        .collect();
    let solid: Vec<f32> = rho.iter().map(|&rho| if rho == 0.0 { 1.0 } else { 0.0 }).collect();
    let around =
        |grid: &[f32], cell: usize| steps.iter().fold(0.0, |sum, &step| sum + grid[cell + step] + grid[cell - step]);
    let mut out = faces(rho.len());
    interior_rows(shape, |start| {
        for cell in start..start + shape[2] - 2 {
            if rho[cell] == 0.0 {
                continue;
            }
            let drag = chem.tick_s * (0.25 + 0.5 * around(&solid, cell));
            for axis in 0..3 {
                let shear = 0.5 * (spread[cell] + spread[cell + steps[axis]]);
                let speed = velocity[axis][cell] + shear * around(velocity[axis], cell);
                out[axis][cell] = speed / (1.0 + 6.0 * shear + drag);
            }
            out[1][cell] += -GRAVITY_M_S2 * chem.tick_s;
        }
    });
    out
}

/// Turn the drop at a free edge into sideways speed before the vertical fall. Return the faces that spill.
fn spill(world: &World, chem: &Chem, rho: &[f32], velocity: &mut Faces) -> [Vec<bool>; 3] {
    let shape = world.shape();
    let steps = strides(shape);
    let old = world.flow.as_ref().expect(NO_FLOW);
    let area = chem.cell_size_m * chem.cell_size_m;
    let state = |cell: usize| chem.state[world.material[cell] as usize];
    let over_gas = |cell: usize| state(cell - steps[1]) == GAS;
    let edge = |cell: usize| state(cell) == LIQUID && !over_gas(cell);
    let opening = |cell: usize| state(cell) == GAS && over_gas(cell);
    let mut out: [Vec<bool>; 3] = std::array::from_fn(|_| vec![false; rho.len()]);
    for axis in [0, 2] {
        interior_rows(shape, |start| {
            for cell in start..start + shape[2] - 2 {
                let next = cell + steps[axis];
                if state(cell) == state(next) {
                    continue;
                }
                let forward = edge(cell) && opening(next);
                let backward = opening(cell) && edge(next);
                if !forward && !backward {
                    continue;
                }
                let viscosity = |cell: usize| chem.viscosity[world.material[cell] as usize];
                let mass = rho[cell].max(rho[next]).max(1e-12);
                let drag = (viscosity(cell) + viscosity(next)) / mass / area;
                let drive = (0.5 * 9.81_f64) as f32 * (rho[cell] - rho[next]) / mass;
                let start_speed = old.velocity_m_s[axis * rho.len() + cell];
                let speed = (start_speed + chem.tick_s * drive) / (1.0 + chem.tick_s * drag);
                velocity[axis][cell] = speed;
                out[axis][cell] = (forward && speed > 0.0) || (backward && speed < 0.0);
            }
        });
    }
    out
}

/// Store the velocity and add it to the volume that waits at each face. Faces of the shell stay at rest.
fn store_motion(world: &mut World, chem: &Chem, velocity: &Faces) {
    let shape = world.shape();
    let cells = world.cell_count();
    let flow = world.flow.as_mut().expect(NO_FLOW);
    for (axis, velocity) in velocity.iter().enumerate() {
        let speeds = &mut flow.velocity_m_s[axis * cells..][..cells];
        let waiting = &mut flow.displacement[axis * cells..][..cells];
        speeds.fill(0.0);
        let mut moved = vec![0.0; cells];
        let last = [shape[0] - 2, shape[1] - 2, shape[2] - 2];
        for x in 1..shape[0] - 1 {
            for y in 1..shape[1] - 1 {
                for z in 1..shape[2] - 1 {
                    let cell = (x * shape[1] + y) * shape[2] + z;
                    let speed = velocity[cell];
                    if speed != 0.0 && [x, y, z][axis] < last[axis] {
                        speeds[cell] = speed;
                        let step = (speed * chem.tick_s / chem.cell_size_m).clamp(-1.0, 1.0);
                        moved[cell] = (waiting[cell] + step).clamp(-1.0, 1.0);
                    }
                }
            }
        }
        waiting.copy_from_slice(&moved);
    }
}

/// Exchange heavy fluid above light fluid, which also works in a sealed column with zero net flux.
fn counterflow(world: &mut World, chem: &Chem, reserved: &mut [bool]) {
    let [nx, ny, nz] = world.shape();
    let area = chem.cell_size_m * chem.cell_size_m;
    let rho = fluid_density(world, chem);
    let mut accepted = Vec::new();
    for x in 0..nx {
        for z in 0..nz {
            let mut taken = false;
            for y in 0..ny - 1 {
                let below = (x * ny + y) * nz + z;
                let above = below + nz;
                let face = (x * (ny - 1) + y) * nz + z;
                let (lower, upper) = (rho[below], rho[above]);
                let unstable = !reserved[below] && !reserved[above] && lower > 0.0 && upper > lower;
                let viscosity = |cell: usize| chem.viscosity[world.material[cell] as usize];
                let drag = (viscosity(below) + viscosity(above)) / upper / area;
                let flow = world.flow.as_mut().expect(NO_FLOW);
                if !unstable {
                    flow.exchange_m_s[face] = 0.0;
                    flow.exchange_displacement[face] = 0.0;
                    taken = false;
                    continue;
                }
                let acceleration = GRAVITY_M_S2 * (lower - upper) / upper;
                let speed = (flow.exchange_m_s[face] + chem.tick_s * acceleration) / (1.0 + chem.tick_s * drag);
                let waiting = flow.exchange_displacement[face] + (speed * chem.tick_s / chem.cell_size_m).max(-1.0);
                flow.exchange_m_s[face] = speed;
                flow.exchange_displacement[face] = waiting.max(-1.0);
                // The lower face wins when two transfers need the same parcel.
                taken = waiting <= -1.0 && !taken;
                if taken {
                    accepted.push(below);
                }
            }
        }
    }
    for below in accepted {
        world.swap_matter(below, below + nz);
        reserved[below] = true;
        reserved[below + nz] = true;
    }
}
