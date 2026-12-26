//! Check the native GEN_D* prefix without copying prompt storage.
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

#[cfg(test)]
mod tests {
    use super::*;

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
