//! Synchronous RAM-mode PLE load. No caller pointers survive the call.
use std::ffi::{CStr, c_char};
use std::panic::catch_unwind;
use std::path::Path;
use std::{ptr, slice};
use tarnik_hostio::{ModelFile, PLE_TENSOR};

/// Return null on success, otherwise a static diagnostic. Discard the
/// destination on error since a failed read can leave a partial table.
///
/// # Safety
/// `path` is a NUL-terminated filename. `dst` points to one exclusively
/// writable allocation of at least `dst_len` initialized bytes disjoint from `path`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_load_ple_ram(
    path: *const c_char,
    data_off: u64,
    rows: u64,
    ggml_type: u32,
    dst: *mut u8,
    dst_len: usize,
) -> *const c_char {
    let result = catch_unwind(|| -> Result<(), &'static CStr> {
        if path.is_null() || dst.is_null() || dst_len == 0 || dst_len > isize::MAX as usize {
            return Err(c"Invalid PLE RAM destination or path");
        }
        // SAFETY: The caller keeps the filename alive for this synchronous call.
        let filename = unsafe { CStr::from_ptr(path) };
        #[cfg(unix)]
        let path = {
            use std::os::unix::ffi::OsStrExt;
            Path::new(std::ffi::OsStr::from_bytes(filename.to_bytes()))
        };
        #[cfg(not(unix))]
        let path = Path::new(
            filename
                .to_str()
                .map_err(|_| c"Invalid PLE filename encoding")?,
        );
        let mut model =
            ModelFile::open_ple(path).map_err(|_| c"Cannot open or validate PLE GGUF")?;
        let tensor = model.tensor(PLE_TENSOR).ok_or(c"Missing PLE tensor")?;
        if tensor.offset != data_off
            || tensor.shape != [rows, 128]
            || tensor.dtype != ggml_type
            || tensor.nbytes != Some(dst_len as u64)
        {
            return Err(c"PLE descriptor differs from the allocated table");
        }
        // SAFETY: The caller owns an initialized, exclusive host allocation.
        // The descriptor and destination lengths match and fit a Rust slice.
        let bytes = unsafe { slice::from_raw_parts_mut(dst, dst_len) };
        model
            .read_tensor_at(PLE_TENSOR, 0, bytes)
            .map_err(|_| c"Short PLE read or I/O error")?;
        Ok(())
    });
    match result {
        Ok(Ok(())) => ptr::null(),
        Ok(Err(msg)) => msg.as_ptr(),
        Err(_) => c"PLE RAM reader panicked".as_ptr(),
    }
}
