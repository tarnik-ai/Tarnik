//! Synchronous RAM-mode PLE load. No caller pointers survive the call.
use crate::rows::tarnik_read_model_rows;
use std::ffi::{CStr, OsStr, c_char};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::panic::catch_unwind;
use tarnik_hostio::{ModelFile, PLE_TENSOR};

/// Return null on success, otherwise a static diagnostic. Discard the
/// destination on error since a failed read can leave a partial table.
///
/// # Safety
/// `path` is a NUL-terminated filename. `dst` points to one exclusively
/// writable allocation of at least `dst_len` bytes disjoint from `path`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_load_ple_ram(
    path: *const c_char,
    data_off: u64,
    rows: u64,
    ggml_type: u32,
    dst: *mut u8,
    dst_len: usize,
) -> *const c_char {
    let result = catch_unwind(|| -> Result<*const c_char, &'static CStr> {
        if path.is_null() || dst.is_null() || dst_len == 0 || dst_len > isize::MAX as usize {
            return Err(c"Invalid PLE RAM destination or path");
        }
        // SAFETY: The caller keeps the filename alive for this synchronous call.
        let filename = unsafe { CStr::from_ptr(path) };
        let model = ModelFile::open_ple(OsStr::from_bytes(filename.to_bytes()))
            .map_err(|_| c"Cannot open or validate PLE GGUF")?;
        let tensor = model.tensor(PLE_TENSOR).ok_or(c"Missing PLE tensor")?;
        if tensor.offset != data_off
            || tensor.shape != [rows, 128]
            || tensor.dtype != ggml_type
            || tensor.nbytes != Some(dst_len as u64)
        {
            return Err(c"PLE descriptor differs from the allocated table");
        }
        let fd = model
            .shard_file(tensor.shard)
            .ok_or(c"Missing PLE file")?
            .as_raw_fd();
        // SAFETY: The file lives through the call and its extent matches the
        // exclusive destination. The kernel can fill uninitialized pinned memory.
        Ok(unsafe {
            tarnik_read_model_rows(fd, data_off, dst.cast(), dst_len, dst_len, dst_len, 1)
        })
    });
    match result {
        Ok(Ok(error)) => error,
        Ok(Err(msg)) => msg.as_ptr(),
        Err(_) => c"PLE RAM reader panicked".as_ptr(),
    }
}
