//! Synchronous PLE row resolution and RAM loads. No caller pointers survive the call.
use crate::rows::tarnik_read_model_rows;
use std::ffi::{CStr, OsStr, c_char, c_void};
use std::mem::MaybeUninit;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::panic::catch_unwind;
use tarnik_hostio::{FP8_SHARD_BYTES, Fp8Shard, ModelFile, PLE_TENSOR, fp8_ple, ple_rows};

/// # Safety
/// Borrow n tokens, optional n tree pairs and the IQ pack's validated head
/// ranges. Output is an exclusive, disjoint allocation of n * 16 row IDs.
/// On false the caller must discard any rows already written.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_ple_resolve_rows(
    tokens: *const i64,
    n: usize,
    prev: *const [i64; 2],
    tree: *const [i8; 2],
    mult: *const [i64; 3],
    offsets: *const [i64; 16],
    sizes: *const [i64; 16],
    out: *mut [MaybeUninit<i64>; 16],
) -> bool {
    if n == 0 {
        return true;
    }
    let arrays = [
        tokens,
        prev.cast(),
        mult.cast(),
        offsets.cast(),
        sizes.cast(),
        out.cast(),
    ];
    if n > isize::MAX as usize / size_of::<[i64; 16]>()
        || (!tree.is_null() && n > 8)
        || arrays.iter().any(|p| p.is_null() || !p.is_aligned())
    {
        return false;
    }
    // SAFETY: IQ validates metadata at load. The caller borrows the inputs
    // synchronously and provides separate space for every token's 16 heads.
    let (tokens, out, prev, mult, offsets, sizes) = unsafe {
        (
            std::slice::from_raw_parts(tokens, n),
            std::slice::from_raw_parts_mut(out, n),
            *prev,
            &*mult,
            &*offsets,
            &*sizes,
        )
    };
    let mut history = prev;
    for (b, (&token, rows)) in tokens.iter().zip(out).enumerate() {
        if !tree.is_null() {
            // SAFETY: each tree node supplies its own pair of predecessor indices.
            let pair = unsafe { *tree.add(b) };
            for (slot, index) in history.iter_mut().zip(pair) {
                *slot = match index {
                    -2 => prev[0],
                    -1 => prev[1],
                    i if (i as usize) < n => tokens[i as usize],
                    _ => return false,
                };
            }
        }
        for (dst, row) in rows
            .iter_mut()
            .zip(ple_rows(token, history, mult, offsets, sizes))
        {
            dst.write(row);
        }
        history = [history[1], token];
    }
    true
}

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

// Match the native parallel reader. Each scoped task owns disjoint slots and
// uses positional reads, even when several slots share a physical file.
fn fill_fp8(shards: &[Fp8Shard], dst: &mut [MaybeUninit<u8>]) -> bool {
    let width = FP8_SHARD_BYTES as usize;
    let per_thread = shards.len().div_ceil(16);
    std::thread::scope(|scope| {
        let mut tasks = Vec::new();
        for (group, out) in shards
            .chunks(per_thread)
            .zip(dst.chunks_mut(per_thread * width))
        {
            tasks.push(scope.spawn(move || {
                group
                    .iter()
                    .zip(out.chunks_exact_mut(width))
                    .all(|(shard, buf)| {
                        // SAFETY: The validated descriptor stays open through the
                        // join. This worker exclusively owns the complete shard.
                        unsafe {
                            tarnik_read_model_rows(
                                shard.file.as_raw_fd(),
                                shard.offset,
                                buf.as_mut_ptr().cast(),
                                width,
                                width,
                                width,
                                1,
                            )
                            .is_null()
                        }
                    })
            }));
        }
        tasks.into_iter().all(|task| task.join().unwrap_or(false))
    })
}

type Allocate = unsafe extern "C" fn(*mut c_void, usize) -> *mut u8;

/// Validate the 128 logical shards, then fill the caller's host allocation.
/// Returns null on success and a static diagnostic on failure.
///
/// # Safety
/// Supply a NUL-terminated directory path and live context. The callback
/// must not throw. It returns null or exclusive memory of the requested
/// size, valid through this call. Discard its contents on any error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_load_fp8_ple(
    dir: *const c_char,
    ctx: *mut c_void,
    allocate: Option<Allocate>,
) -> *const c_char {
    let result = catch_unwind(|| -> Result<(), &'static CStr> {
        if dir.is_null() || ctx.is_null() {
            return Err(c"Invalid FP8 PLE directory or context");
        }
        let allocate = allocate.ok_or(c"Missing FP8 PLE allocator")?;
        // SAFETY: The caller keeps the path and context live.
        let path = unsafe { CStr::from_ptr(dir) };
        let shards = fp8_ple(OsStr::from_bytes(path.to_bytes()))
            .map_err(|_| c"Invalid FP8 PLE shards, check --validate-models")?;
        let bytes = (shards.len() as u64 * FP8_SHARD_BYTES)
            .try_into()
            .ok()
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(c"FP8 PLE table exceeds addressable memory")?;
        // SAFETY: The allocator lends exactly this much exclusive storage.
        let ptr = unsafe { allocate(ctx, bytes) };
        if ptr.is_null() {
            return Err(c"FP8 PLE allocation failed");
        }
        // SAFETY: This does not read the uninitialized bytes. All tasks
        // join before the storage goes back to the caller.
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<u8>>(), bytes) };
        if !fill_fp8(&shards, dst) {
            return Err(c"Short FP8 PLE read or I/O error");
        }
        Ok(())
    });
    match result {
        Ok(Ok(())) => std::ptr::null(),
        Ok(Err(msg)) => msg.as_ptr(),
        Err(_) => c"FP8 PLE reader panicked".as_ptr(),
    }
}
