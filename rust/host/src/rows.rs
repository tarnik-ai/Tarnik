//! Synchronous, position-independent reads into native host memory on Linux.
use std::ffi::{c_char, c_int, c_void};
use std::{io, ptr};

/// Scatter tightly packed file rows directly into equally spaced host slots.
/// Return null on success. Discard the destination on error after a partial read.
///
/// # Safety
/// Borrow an open file descriptor and one exclusively writable allocation of
/// at least dst_len bytes. The allocation need not be initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_read_model_rows(
    fd: c_int,
    offset: u64,
    dst: *mut c_void,
    dst_len: usize,
    width: usize,
    stride: usize,
    rows: usize,
) -> *const c_char {
    if fd < 0
        || dst.is_null()
        || dst_len > isize::MAX as usize
        || rows == 0
        || width == 0
        || stride < width
        || dst_len < width
        || rows - 1 > (dst_len - width) / stride
        || offset > i64::MAX as u64 - (width * rows) as u64
    {
        return c"Invalid model read extent".as_ptr();
    }
    // A Qwen4 expert bank has 256 rows. A single row also covers ordinary
    // tensors, raw slices and the entire RAM PLE table.
    let mut vec = [libc::iovec {
        iov_base: ptr::null_mut(),
        iov_len: 0,
    }; 256];
    let dst = dst.cast::<u8>();
    let mut done = 0;
    while done < width * rows {
        let first = done / width;
        let mut skip = done % width;
        let n = (rows - first).min(vec.len());
        for (i, part) in vec[..n].iter_mut().enumerate() {
            // SAFETY: The checked last row fits dst_len. There is no overlap.
            part.iov_base = unsafe { dst.add((first + i) * stride + skip) }.cast();
            part.iov_len = width - skip;
            skip = 0;
        }
        // SAFETY: The fd and all host pointers live until this synchronous
        // call returns. Retry short transfers, including Linux's per-call cap.
        let got =
            unsafe { libc::preadv64(fd, vec.as_ptr(), n as c_int, (offset + done as u64) as i64) };
        if got < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
            continue;
        }
        if got <= 0 {
            return c"Short model read or I/O error".as_ptr();
        }
        done += got as usize;
    }
    ptr::null()
}
