//! Linux Q4B upload. Only the payload is borrowed by the native copy.
use std::ffi::{CStr, OsStr, c_char, c_void};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::panic::catch_unwind;
use std::ptr;
use tarnik_hostio::ModelFile;

#[repr(C)]
pub struct Entry {
    name: *const c_char,
    len: usize,
    relative: usize,
}

type Upload = unsafe extern "C" fn(
    ctx: *mut c_void,
    data: *const u8,
    bytes: usize,
    entries: *const Entry,
    count: u32,
) -> *const c_char;

/// Map the validated file and invoke the synchronous native transfer once.
/// Return null or a static diagnostic. The caller owns the device allocation.
///
/// # Safety
/// Supply a NUL-terminated path to an immutable regular file. The callback must
/// not throw, retain pointers, or return before it has finished reading them.
/// It may only return null or a static NUL-terminated diagnostic.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_upload_q4b(
    path: *const c_char,
    ctx: *mut c_void,
    upload: Option<Upload>,
) -> *const c_char {
    let result = catch_unwind(|| -> Result<*const c_char, &'static CStr> {
        let upload = upload.ok_or(c"Missing Q4B upload function")?;
        if path.is_null() || ctx.is_null() {
            return Err(c"Invalid Q4B path or destination");
        }
        // SAFETY: The filename lives for the entire call.
        let path = unsafe { CStr::from_ptr(path) };
        let model = ModelFile::open(OsStr::from_bytes(path.to_bytes()))
            .map_err(|_| c"Cannot open or validate Q4B tensor table")?;
        let (file, range) = model.q4b_data().ok_or(c"Expected a Q4B v1 file")?;
        if range.end > isize::MAX as u64 {
            return Err(c"Q4B file exceeds addressable memory");
        }
        let entries: Vec<_> = model
            .tensors()
            .map(|(name, tensor)| Entry {
                name: name.as_ptr().cast(),
                len: name.len(),
                relative: (tensor.offset - range.start) as usize,
            })
            .collect();
        let size = range.end as usize;
        let start = range.start as usize;
        // SAFETY: Map the same fd as the parser. The nonempty range and all
        // relative offsets fit size. The only borrower completes synchronously.
        unsafe {
            let base = libc::mmap(
                ptr::null_mut(),
                size,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            );
            if base == libc::MAP_FAILED {
                return Err(c"Cannot map Q4B");
            }
            libc::madvise(base, size, libc::MADV_SEQUENTIAL);
            let error = upload(
                ctx,
                base.cast::<u8>().add(start),
                size - start,
                entries.as_ptr(),
                entries.len() as u32,
            );
            if libc::munmap(base, size) != 0 {
                return Err(c"Cannot unmap Q4B");
            }
            Ok(error)
        }
    });
    match result {
        Ok(Ok(error)) => error,
        Ok(Err(msg)) => msg.as_ptr(),
        Err(_) => c"Q4B upload panicked".as_ptr(),
    }
}
