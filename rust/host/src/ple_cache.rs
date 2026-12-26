//! FIFO metadata for a single Linux direct reader. Row bytes stay in C++.
use std::collections::{HashMap, hash_map::Entry};
use std::hash::{BuildHasherDefault, Hasher};
use std::{ptr, slice};

// Only used for u32 PLE row IDs. Mix the high product bits into the bucket
// index so that power-of-two strides do not all land in the same bucket.
#[derive(Default)]
struct RowHash(u64);

impl Hasher for RowHash {
    fn write_u32(&mut self, row: u32) {
        self.0 = u64::from(row);
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 << 8) | u64::from(b);
        }
    }
    fn finish(&self) -> u64 {
        self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(32)
    }
}

pub struct PleCache {
    index: HashMap<u32, u32, BuildHasherDefault<RowHash>>,
    keys: Vec<u32>,
    next: usize,
}

#[unsafe(no_mangle)]
pub extern "C" fn tarnik_ple_cache_new(cap: usize) -> *mut PleCache {
    if cap == 0 || cap > 524_288 {
        return ptr::null_mut();
    }
    let mut index = HashMap::default();
    let mut keys = Vec::new();
    // A vacant entry is added just before retiring the previous occupant.
    if index.try_reserve(cap + 1).is_err() || keys.try_reserve_exact(cap).is_err() {
        return ptr::null_mut();
    }
    keys.resize(cap, u32::MAX);
    Box::into_raw(Box::new(PleCache {
        index,
        keys,
        next: 0,
    }))
}

/// # Safety
/// Pass null or the live result of tarnik_ple_cache_new exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_ple_cache_free(cache: *mut PleCache) {
    if !cache.is_null() {
        // SAFETY: the reader gives up its unique ownership.
        unsafe { drop(Box::from_raw(cache)) };
    }
}

/// # Safety
/// Exclusive live cache, n immutable row IDs and n disjoint writable slots.
/// Commit only the unchanged, validated probe after successful assembly.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_ple_cache_slots(
    cache: *mut PleCache,
    rows: *const i64,
    slots: *mut u32,
    n: usize,
    commit: bool,
) -> bool {
    if cache.is_null()
        || !cache.is_aligned()
        || rows.is_null()
        || slots.is_null()
        || !rows.is_aligned()
        || !slots.is_aligned()
        || n > isize::MAX as usize / size_of::<i64>()
    {
        return false;
    }
    // SAFETY: the caller owns these disjoint ranges for this call only.
    let (c, rs, out) = unsafe {
        (
            &mut *cache,
            slice::from_raw_parts(rows, n),
            slice::from_raw_parts_mut(slots, n),
        )
    };
    if !commit {
        // C++ checks each ID against rows_total before using the result.
        for (&row, slot) in rs.iter().zip(out) {
            *slot = u32::try_from(row)
                .ok()
                .and_then(|r| c.index.get(&r))
                .copied()
                .unwrap_or(u32::MAX);
        }
        return true;
    }
    if rs.iter().any(|&r| r as u64 >= u64::from(u32::MAX)) {
        return false;
    }
    for (&row, slot) in rs.iter().zip(out) {
        if *slot != u32::MAX {
            // A frozen hit stays a hit even if an earlier miss evicted it.
            *slot = u32::MAX;
            continue;
        }
        let row = row as u32;
        if let Entry::Vacant(e) = c.index.entry(row) {
            *slot = c.next as u32;
            e.insert(*slot);
            let old = std::mem::replace(&mut c.keys[c.next], row);
            if old != u32::MAX {
                c.index.remove(&old);
            }
            c.next += 1;
            if c.next == c.keys.len() {
                c.next = 0;
            }
        }
    }
    true
}
