//! `iree_status_t` is a tagged pointer (`iree/base/status.h`): a bare status
//! code with no message/payload is directly representable as
//! `(code & IREE_STATUS_CODE_MASK)` cast to the pointer type -- no
//! allocation needed, and the header explicitly documents this as valid
//! ("it's legal to construct an iree_status_t from an iree_status_code_t
//! directly"). `iree_status_from_code`/`iree_ok_status` are C macros
//! (can't cross FFI), so this reimplements the same bit trick directly
//! rather than calling `iree_make_status` (variadic, wants a va_list).

use crate::bindings::{iree_status_code_e_IREE_STATUS_UNIMPLEMENTED, iree_status_t};

const IREE_STATUS_CODE_MASK: usize = 0x1F;

pub fn from_code(code: u32) -> iree_status_t {
    ((code as usize) & IREE_STATUS_CODE_MASK) as iree_status_t
}

pub fn ok() -> iree_status_t {
    std::ptr::null_mut()
}

pub fn unimplemented() -> iree_status_t {
    from_code(iree_status_code_e_IREE_STATUS_UNIMPLEMENTED)
}

/// The code of `status`, without consuming it -- `iree_status_code`, a C
/// macro, reads the same low bits.
pub fn code(status: iree_status_t) -> u32 {
    ((status as usize) & IREE_STATUS_CODE_MASK) as u32
}

/// `status` as text -- code, message and annotations -- without consuming it.
///
/// # Safety
///
/// `status` must be a live status: a bare code, or one IREE allocated and has
/// not freed.
pub unsafe fn describe(status: iree_status_t) -> String {
    let mut buffer = vec![0u8; 4096];
    let mut length: crate::bindings::iree_host_size_t = 0;
    let written = unsafe {
        crate::bindings::iree_status_format(
            status,
            buffer.len(),
            buffer.as_mut_ptr() as *mut std::os::raw::c_char,
            &mut length,
        )
    };
    if !written {
        return format!("status code {}", code(status));
    }
    buffer.truncate(length.min(buffer.len()));
    String::from_utf8_lossy(&buffer).into_owned()
}

/// The status a panic caught at an FFI boundary is reported as.
///
/// A scratch BO the dispatch path could not create panics with
/// [`iree_rocket_hal::rocket::device::BO_CREATE_FAILED`]: the IOVA window is
/// full, which is an exhausted resource like a failed `allocate_buffer`.
/// Anything else is a bug in this driver.
pub fn from_panic(payload: &(dyn std::any::Any + Send)) -> iree_status_t {
    let message = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("");
    if message.starts_with(iree_rocket_hal::rocket::device::BO_CREATE_FAILED) {
        from_code(crate::bindings::iree_status_code_e_IREE_STATUS_RESOURCE_EXHAUSTED)
    } else {
        from_code(crate::bindings::iree_status_code_e_IREE_STATUS_INTERNAL)
    }
}

/// Runs `body`, turning a panic into a status instead of letting it reach
/// an `extern "C"` frame, where it aborts the process. The panic message
/// has already gone to stderr through the default hook.
pub fn catch(body: impl FnOnce() -> iree_status_t) -> iree_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(status) => status,
        Err(payload) => from_panic(payload.as_ref()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bo_creation_panic_is_resource_exhausted() {
        let st = catch(|| {
            panic!(
                "{}: ENOSPC (4096 bytes)",
                iree_rocket_hal::rocket::device::BO_CREATE_FAILED
            )
        });
        assert_eq!(
            code(st),
            crate::bindings::iree_status_code_e_IREE_STATUS_RESOURCE_EXHAUSTED
        );
    }

    #[test]
    fn any_other_panic_is_internal() {
        let st = catch(|| panic!("index out of bounds"));
        assert_eq!(
            code(st),
            crate::bindings::iree_status_code_e_IREE_STATUS_INTERNAL
        );
        assert_eq!(code(catch(ok)), 0);
    }
}
