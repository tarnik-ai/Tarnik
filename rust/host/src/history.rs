//! Per-request penalty history for native top-k sampling.
use std::{mem::MaybeUninit, slice};

const EMITTED: u64 = 2; // TARNIK_EMITTED in tarnik_host.h

/// Only the generated suffix contributes to presence and frequency penalties.
/// Repetition uses the whole prompt, including previously generated tokens.
///
/// # Safety
/// The caller lends n IDs and disjoint tables of ceil(vocab / 32) zeroed
/// history words and vocab counts. Keep them together for the request. An EMITTED bit
/// guarantees the corresponding count is initialized. Counts may be null to
/// disable counting. Discard the history on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_update_history(
    ids: *const i64,
    n: usize,
    suffix: usize,
    repetition: bool,
    history: *mut u64,
    counts: *mut u32,
    vocab: usize,
) -> bool {
    if suffix > n || n > isize::MAX as usize / 8 || vocab > isize::MAX as usize / 4 {
        return false;
    }
    if n == 0 {
        return true;
    }
    if ids.is_null()
        || !ids.is_aligned()
        || history.is_null()
        || !history.is_aligned()
        || !counts.is_aligned()
    {
        return false;
    }
    // SAFETY: length and alignment checked above, storage lent by the caller.
    let ids = unsafe { slice::from_raw_parts(ids, n) };
    let tags = unsafe { slice::from_raw_parts_mut(history, vocab.div_ceil(32)) };
    if repetition {
        let prefix = if counts.is_null() { n } else { n - suffix };
        for &id in &ids[..prefix] {
            if id as u64 >= vocab as u64 {
                return false;
            }
            tags[id as usize / 32] |= 1 << (2 * (id % 32));
        }
    }
    if !counts.is_null() {
        let counts = unsafe { slice::from_raw_parts_mut(counts.cast::<MaybeUninit<u32>>(), vocab) };
        for &id in &ids[n - suffix..] {
            if id as u64 >= vocab as u64 {
                return false;
            }
            let tag = &mut tags[id as usize / 32];
            let mask = EMITTED << (2 * (id % 32));
            let count = &mut counts[id as usize];
            let old = if *tag & mask != 0 {
                // SAFETY: the tag is set only after writing the first count.
                unsafe { count.assume_init() }
            } else {
                0
            };
            let Some(next) = old.checked_add(1) else {
                return false;
            };
            count.write(next);
            *tag |= mask;
        }
    }
    true
}

#[test]
fn only_emitted_ids_read_or_initialize_counts() {
    let mut tags = [0];
    let mut counts = [u32::MAX; 4];
    let mut append = |ids: &[i64], suffix| unsafe {
        tarnik_update_history(
            ids.as_ptr(),
            ids.len(),
            suffix,
            true,
            tags.as_mut_ptr(),
            counts.as_mut_ptr(),
            4,
        )
    };
    assert!(append(&[0, 3, 0, 3, 3], 3));
    assert!(append(&[1], 1));
    assert!(!append(&[], 1));
    assert!(!append(&[4], 1));
    assert!(!append(&[-1], 0));
    assert_eq!(tags, [0b11_00_10_11]);
    assert_eq!(counts, [1, 1, u32::MAX, 2]);
}
