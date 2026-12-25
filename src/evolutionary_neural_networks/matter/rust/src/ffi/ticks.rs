use std::ffi::c_void;

use super::{take_chem, Fields, Plan};
use crate::pool::share_worlds;
use crate::step::run_ticks;
use crate::xla::{handle, CallFrame};

/// Run physics ticks. `run_native_ticks` in `native.py` lists the arrays.
///
/// # Safety
///
/// Only XLA may call this.
#[no_mangle]
pub unsafe extern "C" fn matter_run_ticks(frame: *mut CallFrame) -> *mut c_void {
    handle(frame, |mut call| {
        let fields = Fields::take(&mut call)?;
        fields.check_grid()?;
        let chem = take_chem(&mut call)?;
        let plan = Plan::take(&mut call)?;
        let keys = call.input::<u32>(1)?;
        share_worlds(fields.batch().worlds(), |index| {
            let key = keys.world(fields.batch(), index);
            // SAFETY: `share_worlds` gives each world one time.
            run_ticks(&mut unsafe { fields.world(index) }, &chem, [key[0], key[1]], &plan.schedule(&fields, index));
        });
        Ok(())
    })
}
