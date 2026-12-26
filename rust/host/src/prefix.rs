//! Match exact checkpoint blocks and check the GEN_D* protocol CRC.
use std::{mem::size_of, slice};

/// Validate the protocol CRC32 over the first `prefix` little-endian i64 IDs.
///
/// # Safety
/// The caller owns `previous`. For a nonempty, in-bounds prefix it must
/// point to that many readable, aligned i64s for the duration of this call.
/// A null pointer is accepted for an empty prefix. Nothing is retained.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_host_prefix_matches(
    previous: *const i64,
    previous_len: usize,
    prefix: usize,
    expected: u32,
) -> bool {
    if prefix > previous_len || previous_len > isize::MAX as usize / size_of::<i64>() {
        return false;
    }
    if prefix == 0 {
        return expected == 0;
    }
    if previous.is_null() {
        return false;
    }
    #[cfg(target_endian = "little")]
    {
        // SAFETY: the checked prefix fits one readable allocation by contract.
        let bytes = unsafe { slice::from_raw_parts(previous.cast(), prefix * size_of::<i64>()) };
        crc32fast::hash(bytes) == expected
    }
    #[cfg(target_endian = "big")]
    {
        // SAFETY: same borrow, converted to the protocol byte order per ID.
        let ids = unsafe { slice::from_raw_parts(previous, prefix) };
        let mut crc = crc32fast::Hasher::new();
        for id in ids {
            crc.update(&id.to_le_bytes());
        }
        crc.finalize() == expected
    }
}

/// Count the matching IDs through the last complete native checkpoint block.
///
/// # Safety
/// Both pointers must remain readable for `limit` aligned i64 IDs for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_checkpoint_limit(
    saved: *const i64,
    next: *const i64,
    limit: usize,
) -> usize {
    if limit < 64
        || limit > isize::MAX as usize / size_of::<i64>()
        || saved.is_null()
        || next.is_null()
        || !saved.is_aligned()
        || !next.is_aligned()
    {
        return 0;
    }
    // SAFETY: the caller supplies both arrays with the same checked extent.
    let (a, b) = unsafe {
        (
            slice::from_raw_parts(saved, limit),
            slice::from_raw_parts(next, limit),
        )
    };
    a.as_chunks::<64>()
        .0
        .iter()
        .zip(b.as_chunks::<64>().0)
        .take_while(|(x, y)| x == y)
        .count()
        * 64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_block_boundaries() {
        let saved = [5; 512];
        for count in [0, 63, 64, 65, 127, 128, 257, 512] {
            for pos in 0..=512 {
                let mut next = saved;
                if pos < 512 {
                    next[pos] = 0;
                }
                // SAFETY: count is at most the length of both arrays.
                let limit =
                    unsafe { tarnik_checkpoint_limit(saved.as_ptr(), next.as_ptr(), count) };
                assert_eq!(limit, count.min(pos) / 64 * 64);
            }
        }
    }

    #[test]
    fn checks_only_the_borrowed_prefix() {
        let ids = [7, 8, 7, 42];
        let check = |n, crc| {
            // SAFETY: the allocation covers the reported length.
            unsafe { tarnik_host_prefix_matches(ids.as_ptr(), ids.len(), n, crc) }
        };
        assert!(check(3, 0xeb0f6b01));
        assert!(!check(3, 0));
        assert!(!check(5, 0));
        assert!(!check(usize::MAX, 0));
        // SAFETY: empty or out-of-bounds prefixes are never dereferenced.
        unsafe {
            assert!(tarnik_host_prefix_matches(std::ptr::null(), 0, 0, 0));
            assert!(!tarnik_host_prefix_matches(std::ptr::null(), 0, 0, 1));
            assert!(!tarnik_host_prefix_matches(std::ptr::null(), 0, 1, 0));
            assert!(!tarnik_host_prefix_matches(
                std::ptr::null(),
                usize::MAX,
                usize::MAX,
                0
            ));
        }
    }
}
