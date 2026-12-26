//! Synchronous, position-independent reads into native host memory on Linux.
use std::ffi::{c_char, c_int, c_void};
use std::{io, ptr, slice};

/// Sort unique PLE blocks and replace each request ID by its arena slot.
///
/// # Safety
/// Null, unaligned and overlapping ranges are rejected before access. Otherwise
/// provide exclusive access to two initialized arrays of `len` u32 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_ple_block_slots(
    requests: *mut u32,
    blocks: *mut u32,
    len: usize,
) -> usize {
    if len == 0
        || len > u32::MAX as usize
        || len > isize::MAX as usize / size_of::<u32>()
        || requests.is_null()
        || blocks.is_null()
        || !requests.is_aligned()
        || !blocks.is_aligned()
        || requests.addr().abs_diff(blocks.addr()) < len * size_of::<u32>()
    {
        return 0;
    }
    // SAFETY: the caller provides the storage. Both checked ranges are disjoint.
    let (requests, blocks) = unsafe {
        (
            slice::from_raw_parts_mut(requests, len),
            slice::from_raw_parts_mut(blocks, len),
        )
    };
    for (i, slot) in blocks.iter_mut().enumerate() {
        *slot = i as u32;
    }
    blocks.sort_unstable_by_key(|&i| requests[i as usize]);
    // Each request index occurs once. Compact block IDs only over consumed indices.
    let mut count = 0;
    for i in 0..len {
        let slot = &mut requests[blocks[i] as usize];
        if count == 0 || blocks[count - 1] != *slot {
            blocks[count] = *slot;
            count += 1;
        }
        *slot = (count - 1) as u32;
    }
    count
}

/// Read a contiguous extent. Preserve early EOF and errno for the PLE workers.
///
/// # Safety
/// Borrow an open descriptor and len exclusively writable bytes for this call.
/// A direct-I/O caller supplies the file's required alignment.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_pread_exact(
    fd: c_int,
    offset: u64,
    dst: *mut c_void,
    len: usize,
) -> c_int {
    if dst.is_null()
        || len > isize::MAX as usize
        || (dst as usize).checked_add(len).is_none()
        || offset > i64::MAX as u64 - len as u64
    {
        return libc::EINVAL;
    }
    let mut done = 0;
    while done < len {
        // SAFETY: each retry stays within the same exclusive allocation.
        let got = unsafe {
            libc::pread64(
                fd,
                dst.byte_add(done),
                len - done,
                (offset + done as u64) as i64,
            )
        };
        if got < 0 {
            let code = io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EIO);
            if code == libc::EINTR {
                continue;
            }
            return code;
        }
        if got == 0 {
            return -1;
        }
        done += got as usize;
    }
    0
}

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
    // Contiguous tensors use the same read loop as direct PLE blocks.
    if rows == 1 || stride == width {
        // SAFETY: the extent checks above cover the contiguous payload.
        return if unsafe { tarnik_pread_exact(fd, offset, dst, width * rows) } == 0 {
            ptr::null()
        } else {
            c"Short model read or I/O error".as_ptr()
        };
    }
    // A Qwen4 expert bank has 256 rows.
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
