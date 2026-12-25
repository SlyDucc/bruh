//! The material world on the CPU: physics, senses and actions, called from `matter/native.py` through a C interface.

pub mod agents;
pub mod bf16;
pub mod biology;
pub mod chem;
pub mod chemistry;
pub mod ffi;
pub mod fluids;
pub mod grid;
pub mod physics;
mod pool;
pub mod rng;

pub mod signals;
pub mod stencil;
pub mod step;
pub mod turn;
mod xla;
