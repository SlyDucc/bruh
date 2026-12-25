//! Project face velocities so that each fluid cell keeps its volume (`matter_physics/fluids/pressure.py`).
//!
//! Faces that touch the shell or a solid stay closed, so every loop covers only the cells inside the shell.

use crate::chem::Chem;
use crate::grid::{interior_rows, strides};

const ITERATIONS: usize = 16;

/// One value per face; the axis selects the grid.
pub type Faces = [Vec<f32>; 3];

pub fn faces(cells: usize) -> Faces {
    std::array::from_fn(|_| vec![0.0; cells])
}

/// The velocity change per Pa of pressure drop, 0 at a closed face, from the mean density of the two cells.
fn mobility(chem: &Chem, shape: [usize; 3], rho: &[f32]) -> Faces {
    let mut inner = vec![0.0; rho.len()];
    interior_rows(shape, |start| {
        let row = start..start + shape[2] - 2;
        inner[row.clone()].copy_from_slice(&rho[row]);
    });
    let mut out = faces(rho.len());
    for (out, stride) in out.iter_mut().zip(strides(shape)) {
        for ((out, &own), &next) in out.iter_mut().zip(&inner).zip(&inner[stride..]) {
            let density = 0.5 * (own + next);
            *out = if own > 0.0 && next > 0.0 { 1.0 / (chem.cell_size_m * density) } else { 0.0 };
        }
    }
    out
}

struct Solver {
    shape: [usize; 3],
    predicted: Faces,
    response: Faces,
    /// Speed that the interface head absorbs at each face.
    interface: Faces,
}

impl Solver {
    /// Write the velocity under `pressure`. `FUSED` rounds once per multiply-add, as JAX does
    /// in its 16-step loop at XLA optimization level 0. Higher levels round some steps in another way.
    fn correct<const FUSED: bool>(&self, pressure: &[f32], velocity: &mut Faces) {
        let len = self.shape[2] - 2;
        for (axis, stride) in strides(self.shape).into_iter().enumerate() {
            interior_rows(self.shape, |start| {
                let row = start..start + len;
                let own = &pressure[row.clone()];
                let next = &pressure[start + stride..][..len];
                let predicted = &self.predicted[axis][row.clone()];
                let response = &self.response[axis][row.clone()];
                let interface = &self.interface[axis][row.clone()];
                let out = &mut velocity[axis][row];
                for i in 0..len {
                    let drop = own[i] - next[i];
                    let speed =
                        if FUSED { response[i].mul_add(drop, predicted[i]) } else { predicted[i] + response[i] * drop };
                    // A whole parcel crosses the interface with its own density. The half-cell average alone
                    // would exchange the higher side of an odd-volume pipe forever.
                    let rest = speed.abs() - interface[i];
                    out[i] = if rest > 0.0 { rest.copysign(speed) } else { 0.0 };
                }
            });
        }
    }
}

/// Correct `predicted` in place and update `pressure` for the next tick.
///
/// `head` is the pressure in Pa that a level liquid surface holds back at each face.
pub fn project(
    chem: &Chem,
    shape: [usize; 3],
    rho: &[f32],
    head: Faces,
    mut predicted: Faces,
    pressure: &mut [f32],
) -> Faces {
    let cells = pressure.len();
    let steps = strides(shape);
    let mobility = mobility(chem, shape, rho);
    let mut weight = vec![0.0; cells];
    interior_rows(shape, |start| {
        for cell in start..start + shape[2] - 2 {
            let total = (0..3).fold(0.0, |sum, axis| sum + (mobility[axis][cell] + mobility[axis][cell - steps[axis]]));
            if total > 0.0 {
                weight[cell] = (2.0 / 3.0) / (total * chem.tick_s);
            }
        }
    });
    for (pressure, &weight) in pressure.iter_mut().zip(&weight) {
        if weight == 0.0 {
            *pressure = 0.0;
        }
    }
    for (predicted, mobility) in predicted.iter_mut().zip(&mobility) {
        for (predicted, &mobility) in predicted.iter_mut().zip(mobility) {
            *predicted = if mobility > 0.0 { *predicted } else { 0.0 };
        }
    }
    let mut response = mobility;
    response.iter_mut().flatten().for_each(|value| *value *= chem.tick_s);
    let mut interface = head;
    for (interface, &response) in interface.iter_mut().flatten().zip(response.iter().flatten()) {
        *interface *= response;
    }
    let solver = Solver { shape, predicted, response, interface };
    let mut velocity = faces(cells);
    let mut rounding = vec![0.0; cells];
    for _ in 0..ITERATIONS {
        solver.correct::<true>(pressure, &mut velocity);
        interior_rows(shape, |start| relax_row(start, shape, &velocity, &weight, pressure, &mut rounding));
    }
    solver.correct::<false>(pressure, &mut velocity);
    velocity
}

/// Take one damped Jacobi step for a row. The damping stops the alternating error on a checkerboard, and the
/// carried rounding error lets late corrections add up at high pressure.
#[inline]
fn relax_row(
    start: usize,
    shape: [usize; 3],
    velocity: &Faces,
    weight: &[f32],
    pressure: &mut [f32],
    rounding: &mut [f32],
) {
    let len = shape[2] - 2;
    let steps = strides(shape);
    let out: [&[f32]; 3] = std::array::from_fn(|axis| &velocity[axis][start..][..len]);
    let into: [&[f32]; 3] = std::array::from_fn(|axis| &velocity[axis][start - steps[axis]..][..len]);
    let weight = &weight[start..][..len];
    let pressure = &mut pressure[start..][..len];
    let rounding = &mut rounding[start..][..len];
    for i in 0..len {
        let imbalance = (into[0][i] - out[0][i]) + (into[1][i] - out[1][i]) + (into[2][i] - out[2][i]);
        let increment = weight[i] * imbalance - rounding[i];
        let updated = pressure[i] + increment;
        rounding[i] = (updated - pressure[i]) - increment;
        pressure[i] = updated;
    }
}
