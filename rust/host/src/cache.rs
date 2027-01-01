//! Worker-owned text state. Dropping the handle on cancellation releases both caches.
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::slice;

#[derive(Default)]
struct Cache {
    tokens: Vec<i64>,
    positions: HashMap<u64, [u32; 4]>,
    snapshots: VecDeque<Snapshot>,
}

struct Snapshot {
    ids: Vec<i64>,
    data: Vec<u8>,
}

impl Snapshot {
    fn cost(&self) -> usize {
        self.data.len() + self.ids.len() * size_of::<i64>()
    }
}

#[repr(C)]
#[derive(Debug, PartialEq)]
struct Match {
    pos: i32,
    length: i32,
}

// Use the same four-entry buckets as the native lookup, including on collisions.
fn key(a: i64, b: i64, c: i64, d: i64) -> u64 {
    (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (c as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ (d as u64).wrapping_mul(0x517c_c1b7_2722_0a95)
}

impl Cache {
    fn push(&mut self, token: i64) {
        let n = self.tokens.len();
        let t = &self.tokens;
        if n >= 3 {
            let ring = self
                .positions
                .entry(key(t[n - 3], t[n - 2], t[n - 1], token))
                .or_default();
            ring.rotate_right(1);
            ring[0] = n as u32;
        }
        self.tokens.push(token);
    }

    fn index(&mut self, prompt: &[i64]) {
        if !prompt.starts_with(&self.tokens) {
            self.tokens.clear();
            self.positions.clear();
        }
        let tail = &prompt[self.tokens.len()..];
        self.tokens.reserve(tail.len());
        self.positions.reserve(tail.len().min(262144));
        for &token in tail {
            self.push(token);
        }
    }

    fn lookup(&self, anchor: i64, window: i32, threshold: i32) -> Match {
        let mut best = Match { pos: -1, length: 0 };
        let t = &self.tokens;
        let n = t.len();
        if n < 3 {
            return best;
        }
        let Some(ring) = self
            .positions
            .get(&key(t[n - 3], t[n - 2], t[n - 1], anchor))
        else {
            return best;
        };
        // IQ pads short matches. Blackwell needs seven following positions.
        let iq = window > 0;
        let mut best_available = 0;
        for &p in ring {
            let i = p as usize;
            let available = n - i;
            if i < 3
                || available < (if iq { 4 } else { 8 })
                || t[i] != anchor
                || t[i - 3..i] != t[n - 3..]
            {
                continue;
            }
            let mut length = 4;
            while length < 16 && length <= i && t[i - length] == t[n - length] {
                length += 1;
            }
            let length = length as i32;
            if length > best.length
                || (iq
                    && length == best.length
                    && available > best_available
                    && best_available < window as usize)
            {
                best = Match {
                    pos: i as i32,
                    length,
                };
                best_available = available;
                if !iq && threshold >= 4 && length >= threshold {
                    break;
                }
            }
        }
        best
    }

    fn swap(
        &mut self,
        next: &[i64],
        saved: &[i64],
        bytes: usize,
        slots: usize,
        budget: usize,
        mut transfer: impl FnMut(&mut [u8], usize, bool),
    ) -> usize {
        let queue = &mut self.snapshots;
        // Oldest wins ties. A full match still needs one token left to prefill.
        let mut depth = 0;
        let mut hit = None;
        for (i, item) in queue.iter().enumerate() {
            if item.ids.len() > depth && item.ids.len() < next.len() && next.starts_with(&item.ids)
            {
                depth = item.ids.len();
                hit = Some(i);
            }
        }
        let incoming = hit.and_then(|i| queue.remove(i));
        // Count the incoming entry until the last asynchronous copy has completed.
        let free = budget.saturating_sub(incoming.as_ref().map_or(0, Snapshot::cost));
        let cost = bytes.saturating_add(size_of_val(saved));
        if !saved.is_empty() && bytes != 0 && slots != 0 && cost <= free {
            let mut used: usize = queue.iter().map(Snapshot::cost).sum();
            while queue.len() >= slots || used > free - cost {
                let Some(oldest) = queue.pop_front() else {
                    break;
                };
                used -= oldest.cost();
            }
            let mut data = Vec::new();
            let mut ids = Vec::new();
            if queue.try_reserve(1).is_ok()
                && ids.try_reserve_exact(saved.len()).is_ok()
                && data.try_reserve_exact(bytes).is_ok()
            {
                ids.extend_from_slice(saved);
                data.resize(bytes, 0);
                transfer(&mut data, saved.len(), false);
                queue.push_back(Snapshot { ids, data });
            } else {
                eprintln!("[kv-swap] allocation failed, skipped capture");
            }
        }
        if let Some(mut item) = incoming {
            transfer(&mut item.data, depth, true);
        }
        depth
    }
}

#[unsafe(no_mangle)]
extern "C" fn tarnik_cache_new() -> *mut Cache {
    Box::into_raw(Box::default())
}

/// # Safety
/// Release a live exclusive handle exactly once.
#[unsafe(no_mangle)]
unsafe extern "C" fn tarnik_cache_free(cache: *mut Cache) {
    if !cache.is_null() {
        // SAFETY: the owning worker relinquishes the handle.
        unsafe { drop(Box::from_raw(cache)) };
    }
}

/// # Safety
/// Exclusive live cache and a disjoint prompt of n readable IDs.
#[unsafe(no_mangle)]
unsafe extern "C" fn tarnik_index_prompt(cache: &mut Cache, ids: *const i64, n: usize) {
    // SAFETY: native histories are contiguous arrays with at most 1M tokens.
    let ids = if n == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ids, n) }
    };
    cache.index(ids);
}

#[unsafe(no_mangle)]
extern "C" fn tarnik_index_push(cache: &mut Cache, id: i64) {
    cache.push(id);
}

#[unsafe(no_mangle)]
extern "C" fn tarnik_suffix(cache: &Cache, anchor: i64, window: i32, threshold: i32) -> Match {
    cache.lookup(anchor, window, threshold)
}

type Transfer = unsafe extern "C" fn(*mut c_void, *mut u8, usize, usize, bool);

/// # Safety
/// The two borrowed token arrays must be readable throughout this call. The
/// transfer must finish all DMA before returning, never unwind or re-enter.
#[unsafe(no_mangle)]
unsafe extern "C" fn tarnik_swap(
    cache: &mut Cache,
    next: *const i64,
    count: usize,
    saved: *const i64,
    n: usize,
    bytes: usize,
    slots: usize,
    budget: usize,
    ctx: *mut c_void,
    transfer: Transfer,
) -> usize {
    if count == 0
        || count > 1_048_576
        || n > 1_048_576
        || slots > 32
        || next.is_null()
        || (n > 0 && saved.is_null())
    {
        return 0;
    }
    // SAFETY: input vectors are stable. Capture and restore only touch payloads.
    let next = unsafe { slice::from_raw_parts(next, count) };
    let saved = if n == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(saved, n) }
    };
    cache.swap(
        next,
        saved,
        bytes,
        slots,
        budget,
        |data, tokens, restore| {
            // SAFETY: transfer borrows an exclusive allocation until stream sync.
            unsafe { transfer(ctx, data.as_mut_ptr(), data.len(), tokens, restore) };
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_uses_committed_tail_and_drops_diverged_history() {
        let mut cache = Cache::default();
        cache.index(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2]);
        cache.push(3);
        assert_eq!(cache.lookup(4, 8, 0), Match { pos: 3, length: 4 });
        assert_eq!(cache.lookup(4, 0, 12).pos, 3);
        cache.index(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3]);
        assert_eq!(cache.lookup(4, 0, 12).pos, -1);
        assert_eq!(cache.lookup(4, 8, 0).pos, 3);
        cache.index(&[1, 2, 3]);
        assert_eq!(cache.lookup(4, 8, 0).pos, -1);
    }

    #[test]
    fn swap_reserves_incoming_bytes_and_restores_longest_strict_prefix() {
        let mut cache = Cache::default();
        let mut copies = Vec::new();
        let mut copy = |data: &mut [u8], n, restore| {
            if !restore {
                data.fill(n as u8);
            }
            assert_eq!(data, [n as u8; 8]);
            copies.push((n, restore));
        };
        assert_eq!(cache.swap(&[9], &[1], 8, 2, 40, &mut copy), 0);
        assert_eq!(cache.swap(&[1], &[1, 2], 8, 2, 40, &mut copy), 0);
        assert_eq!(cache.swap(&[1, 2, 3], &[9, 8], 8, 2, 40, &mut copy), 2);
        assert_eq!(cache.swap(&[1, 4], &[], 0, 2, 40, &mut copy), 1);
        assert_eq!(copies, [(1, false), (2, false), (2, true), (1, true)]);
        assert!(cache.snapshots.is_empty());
    }
}
