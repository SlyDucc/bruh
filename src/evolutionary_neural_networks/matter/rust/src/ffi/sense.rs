use std::ffi::c_void;
use std::sync::OnceLock;

use crate::agents::sight::{sense, Optics, Rays, Scene, SightLines};
use crate::pool::share_worlds;
use crate::xla::{handle, CallFrame};

/// The line-of-sight tables, which are the same for every call.
static LINES: OnceLock<SightLines> = OnceLock::new();

/// Fill the view of every body. `native_sight` in `agents/native_sight.py` lists the arrays.
///
/// # Safety
///
/// Only XLA may call this.
#[no_mangle]
pub unsafe extern "C" fn matter_sense(frame: *mut CallFrame) -> *mut c_void {
    handle(frame, |mut call| {
        let (spatial, aim) = (call.output::<f32>(3)?, call.output::<f32>(2)?);
        let material = call.input::<u8>(3)?;
        let [temp, light, odor, sound] =
            [call.input::<u16>(3)?, call.input::<u16>(3)?, call.input::<u16>(3)?, call.input::<u16>(3)?];
        let (moisture, features) = (call.input::<u8>(3)?, call.input::<f32>(2)?);
        let (position, facing, alive) = (call.input::<i32>(2)?, call.input::<i32>(1)?, call.input::<u8>(1)?);
        let (transparent, empty) = (call.input::<u8>(1)?.shared()?, call.input::<u8>(1)?.shared()?);
        let (temp_table, tanh_table) = (call.input::<f32>(1)?.shared()?, call.input::<f32>(1)?.shared()?);
        let (interior, edges, vertices) = (call.input::<i32>(1)?, call.input::<i32>(1)?, call.input::<i32>(1)?);
        let (interior, edges, vertices) = (interior.shared()?, edges.shared()?, vertices.shared()?);
        let (offsets, proximity) = (call.input::<i32>(4)?.shared()?, call.input::<f32>(1)?.shared()?);
        let optics = Optics {
            lines: LINES.get_or_init(|| SightLines::new(interior, edges, vertices)),
            rays: (!proximity.is_empty()).then_some(Rays { offsets, proximity }),
            transparent,
            empty,
            temp: temp_table,
            tanh: tanh_table,
        };
        share_worlds(spatial.worlds(), |index| {
            let scene = Scene {
                shape: material.core(),
                material: material.world(&spatial, index),
                temp: temp.world(&spatial, index),
                light: light.world(&spatial, index),
                odor: odor.world(&spatial, index),
                sound: sound.world(&spatial, index),
                moisture: Some(moisture.world(&spatial, index)).filter(|world| !world.is_empty()),
                features: features.world(&spatial, index),
                position: position.world(&spatial, index),
                facing: facing.world(&spatial, index),
                alive: alive.world(&spatial, index),
            };
            // SAFETY: `share_worlds` gives each world one time.
            unsafe { sense(&scene, &optics, spatial.world_mut(index), aim.world_mut(index)) };
        });
        Ok(())
    })
}
