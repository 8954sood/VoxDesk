use crate::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::{ArrayView2, ArrayViewMut2};
use std::{panic::{catch_unwind, AssertUnwindSafe}, ptr};

pub struct Filter {
    // This pristine state is never processed. Both instances are private to one stream.
    initial: DfTract,
    active: DfTract,
}

#[no_mangle]
pub unsafe extern "C" fn vox_df3_create_stream(data: *const u8, len: usize, delay: usize, advance: usize) -> *mut Filter {
    catch_unwind(|| {
        if data.is_null() || len == 0 || len > 40_000_000 || !matches!(delay, 480 | 1440)
            || advance > 288 || (advance != 0 && delay != 480) {
            return ptr::null_mut();
        }
        // DfParams owns the decoded networks. No borrow crosses the C call.
        let Ok(weights) = DfParams::from_bytes(std::slice::from_raw_parts(data, len)) else {
            return ptr::null_mut();
        };
        let params = RuntimeParams::default().with_thresholds(-15., 35., 35.);
        let Ok(mut initial) = DfTract::new(weights, &params) else {
            return ptr::null_mut();
        };
        if initial.sr != 48000 || initial.hop_size != 480 ||
            initial.fft_size - initial.hop_size + initial.lookahead * initial.hop_size != delay {
            return ptr::null_mut();
        }
        if advance != 0 {
            if initial.fft_size != 2 * initial.hop_size {
                return ptr::null_mut();
            }
            for channel in &mut initial.df_states {
                channel.synthesis_advance = advance;
            }
        }
        Box::into_raw(Box::new(Filter { active: initial.clone(), initial }))
    }).unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn vox_df3_reset(state: &mut Filter) -> bool {
    catch_unwind(AssertUnwindSafe(|| state.active = state.initial.clone())).is_ok()
}

#[no_mangle]
pub unsafe extern "C" fn vox_df3_frame(state: &mut Filter, input: *const f32, output: *mut f32) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        let x = ArrayView2::from_shape_ptr((1, 480), input);
        let y = ArrayViewMut2::from_shape_ptr((1, 480), output);
        state.active.process(x, y).is_ok()
    })).unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn vox_df3_free(state: *mut Filter) {
    drop(Box::from_raw(state));
}
