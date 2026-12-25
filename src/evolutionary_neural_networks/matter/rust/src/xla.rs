//! The part of XLA's C interface for custom calls that the handlers in `ffi.rs` need.
//!
//! The layouts are those of `xla/ffi/api/c_api.h`, version 0. XLA keeps an old version working for at least 12 months.

use std::ffi::{c_char, c_int, c_void, CString};
use std::marker::PhantomData;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::null_mut;
use std::slice::{from_raw_parts, from_raw_parts_mut};

const VERSION: (c_int, c_int) = (0, 1);
const METADATA: c_int = 1;
const EXECUTE: c_int = 3;
const INVALID_ARGUMENT: c_int = 3;

#[repr(C)]
struct Extension {
    size: usize,
    kind: c_int,
    next: *mut Extension,
}

#[repr(C)]
struct Version {
    size: usize,
    extension: *mut Extension,
    major: c_int,
    minor: c_int,
}

#[repr(C)]
struct Metadata {
    size: usize,
    version: Version,
}

#[repr(C)]
struct MetadataExtension {
    base: Extension,
    metadata: *mut Metadata,
}

#[repr(C)]
struct ErrorArgs {
    size: usize,
    extension: *mut Extension,
    message: *const c_char,
    code: c_int,
}

#[repr(C)]
struct Api {
    size: usize,
    extension: *mut Extension,
    version: Version,
    internal: *const c_void,
    create_error: unsafe extern "C" fn(*mut ErrorArgs) -> *mut c_void,
}

#[repr(C)]
struct Buffer {
    size: usize,
    extension: *mut Extension,
    dtype: c_int,
    data: *mut c_void,
    rank: i64,
    dims: *const i64,
}

#[repr(C)]
struct Buffers {
    size: usize,
    extension: *mut Extension,
    count: i64,
    kinds: *const c_int,
    items: *const *const Buffer,
}

/// The start of `XLA_FFI_CallFrame`. XLA owns it, so the fields after the results are left out.
#[repr(C)]
pub struct CallFrame {
    size: usize,
    extension: *mut Extension,
    api: *const Api,
    context: *mut c_void,
    stage: c_int,
    inputs: Buffers,
    outputs: Buffers,
}

/// A type that can hold the elements of an XLA array.
pub trait Element: Copy {
    /// The `XLA_FFI_DataType` codes with this memory layout.
    const CODES: &'static [c_int];
}

impl Element for u8 {
    const CODES: &'static [c_int] = &[6, 1];
}
impl Element for i8 {
    const CODES: &'static [c_int] = &[2];
}
/// The bits of a bfloat16.
impl Element for u16 {
    const CODES: &'static [c_int] = &[16];
}
impl Element for i32 {
    const CODES: &'static [c_int] = &[4];
}
impl Element for u32 {
    const CODES: &'static [c_int] = &[8];
}
impl Element for f32 {
    const CODES: &'static [c_int] = &[11];
}

/// A C-ordered array: batch axes, then the core axes of one world. A batch axis has size 1 where all worlds share
/// the values.
#[derive(Clone, Copy)]
pub struct Array<'a, T> {
    data: *mut T,
    batch: &'a [i64],
    core: &'a [i64],
    elements: PhantomData<&'a T>,
}

// SAFETY: a thread reaches elements only through `world`, which is safe for `Sync` elements, and `world_mut`, whose
// caller must take each world one time.
unsafe impl<T: Sync> Sync for Array<'_, T> {}

impl<'a, T: Element> Array<'a, T> {
    /// SAFETY: `buffer` must describe an array that lives for `'a`.
    unsafe fn new(buffer: &'a Buffer, core_rank: usize) -> Result<Self, String> {
        if !T::CODES.contains(&buffer.dtype) {
            return Err(format!("an array has data type {}, not one of {:?}", buffer.dtype, T::CODES));
        }
        let dims = if buffer.rank == 0 { &[] } else { from_raw_parts(buffer.dims, buffer.rank as usize) };
        let Some(batch_rank) = dims.len().checked_sub(core_rank) else {
            return Err(format!("an array has shape {dims:?}, which is less than {core_rank} axes"));
        };
        let (batch, core) = dims.split_at(batch_rank);
        Ok(Self { data: buffer.data.cast(), batch, core, elements: PhantomData })
    }

    /// The sizes of the core axes.
    pub fn core<const N: usize>(&self) -> [usize; N] {
        std::array::from_fn(|axis| self.core[axis] as usize)
    }

    pub fn worlds(&self) -> usize {
        self.batch.iter().product::<i64>() as usize
    }

    fn len(&self) -> usize {
        self.core.iter().product::<i64>() as usize
    }

    /// The position in this array of world `index` of a batch with the shape `batch`.
    fn position(&self, batch: &[i64], index: usize) -> usize {
        let (mut rest, mut stride, mut position) = (index, 1, 0);
        for (&size, &own) in batch.iter().zip(self.batch).rev() {
            if own != 1 {
                position += rest % size as usize * stride;
            }
            rest /= size as usize;
            stride *= own as usize;
        }
        position
    }

    /// The values of world `index` of the batch that `output` holds.
    pub fn world<U>(&self, output: &Array<U>, index: usize) -> &'a [T] {
        let len = self.len();
        if len == 0 {
            return &[];
        }
        // SAFETY: `Call::input` checked that the batch axes fit, so the position is inside the array.
        unsafe { from_raw_parts(self.data.add(self.position(output.batch, index) * len), len) }
    }

    /// The values that all worlds share.
    pub fn shared(&self) -> Result<&'a [T], String> {
        if self.worlds() != 1 {
            return Err("all worlds of a batch need the same chemistry and schedule".into());
        }
        Ok(self.world(self, 0))
    }

    /// SAFETY: this must be an output, and no other slice of world `index` may be alive.
    pub unsafe fn world_mut(&self, index: usize) -> &'a mut [T] {
        let len = self.len();
        if len == 0 {
            return &mut [];
        }
        from_raw_parts_mut(self.data.add(index * len), len)
    }
}

/// The arrays of one call, read in order.
pub struct Call<'a> {
    inputs: std::slice::Iter<'a, *const Buffer>,
    outputs: std::slice::Iter<'a, *const Buffer>,
    batch: &'a [i64],
}

impl<'a> Call<'a> {
    /// Take the next output array. Take all outputs before the inputs.
    pub fn output<T: Element>(&mut self, core_rank: usize) -> Result<Array<'a, T>, String> {
        let buffer = self.outputs.next().ok_or("the call has too few outputs")?;
        // SAFETY: XLA keeps the arrays of a call alive until the handler returns.
        let array = unsafe { Array::new(&**buffer, core_rank)? };
        self.batch = array.batch;
        Ok(array)
    }

    /// Take the next input array.
    pub fn input<T: Element>(&mut self, core_rank: usize) -> Result<Array<'a, T>, String> {
        let buffer = self.inputs.next().ok_or("the call has too few inputs")?;
        // SAFETY: as in `output`.
        let array: Array<T> = unsafe { Array::new(&**buffer, core_rank)? };
        let fits = array.batch.iter().zip(self.batch).all(|(&own, &size)| own == 1 || own == size);
        if array.batch.len() != self.batch.len() || !fits {
            return Err(format!("an input has batch axes {:?}, but the output has {:?}", array.batch, self.batch));
        }
        Ok(array)
    }
}

/// Answer one XLA call with `work`. Return null, or an XLA error when `work` fails or panics.
///
/// # Safety
///
/// `frame` must be the call frame that XLA passes to a handler.
pub unsafe fn handle(frame: *mut CallFrame, work: impl FnOnce(Call) -> Result<(), String>) -> *mut c_void {
    let frame = &*frame;
    if !frame.extension.is_null() && (*frame.extension).kind == METADATA {
        let metadata = &mut *(*frame.extension.cast::<MetadataExtension>()).metadata;
        (metadata.version.major, metadata.version.minor) = VERSION;
        return null_mut();
    }
    if frame.stage != EXECUTE {
        return null_mut();
    }
    let list = |buffers: &Buffers| match buffers.count {
        0 => [].iter(),
        count => from_raw_parts(buffers.items, count as usize).iter(),
    };
    let call = Call { inputs: list(&frame.inputs), outputs: list(&frame.outputs), batch: &[] };
    let outcome = catch_unwind(AssertUnwindSafe(|| work(call)));
    let Err(message) = outcome.unwrap_or_else(|_| Err("a world panicked".into())) else { return null_mut() };
    let message = CString::new(format!("Rust physics: {message}")).unwrap_or_default();
    let mut args = ErrorArgs {
        size: size_of::<ErrorArgs>(),
        extension: null_mut(),
        message: message.as_ptr(),
        code: INVALID_ARGUMENT,
    };
    ((*frame.api).create_error)(&mut args)
}
