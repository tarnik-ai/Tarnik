//! Single IQ cache adjustment. C++ owns the slots, transfers and event lifetime.
use std::slice;

const LAYERS: usize = 40;
const TOTAL: usize = LAYERS * 256;
const MAX: usize = 192;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Rank {
    score: f32,
    id: i32,
}
type Order = extern "C" fn(*mut Rank, usize, usize, bool);

#[repr(C)]
pub struct Bucket {
    bytes: usize,
    slots: *const i32,
    count: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Swap {
    expert: i32,
    slot: i32,
}

#[repr(C)]
pub struct Plan {
    lookups: i64,
    hits: i64,
    candidates: i32,
    swaps: i32,
    entries: [Swap; MAX],
}

const INVALID: Plan = Plan {
    lookups: 0,
    hits: 0,
    candidates: 0,
    swaps: -1,
    entries: [Swap { expert: 0, slot: 0 }; MAX],
};

/// Borrow a bounded input that cannot alias the EMA output.
unsafe fn input<T>(p: *const T, n: usize, ema: &[f32; TOTAL]) -> Option<&[T]> {
    let start = ema.as_ptr() as usize;
    let addr = p as usize;
    if p.is_null()
        || !p.is_aligned()
        || n == 0
        || n > TOTAL
        || (addr.checked_add(n * size_of::<T>())? > start && addr < start + size_of_val(ema))
    {
        return None;
    }
    // SAFETY: the caller supplies initialized storage of the declared length.
    Some(unsafe { slice::from_raw_parts(p, n) })
}

/// Return swaps to enqueue in order. Only commit scores after a valid plan.
///
/// # Safety
/// Each pointer must cover its declared number of live, initialized elements
/// for this synchronous call. EMA is exclusive. The native callback permutes
/// only the supplied ranks, selecting the requested prefix, and cannot unwind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_adapt_iq_cache(
    hits: *const i32,
    ema: *mut f32,
    slots: *const i32,
    bytes: *const usize,
    total: usize,
    owners: *const i32,
    nslots: usize,
    buckets: *const Bucket,
    nbuckets: usize,
    limit: i32,
    decay: f32,
    prefill: bool,
    order: Option<Order>,
) -> Plan {
    let Some(order) = order else {
        return INVALID;
    };
    if total != TOTAL
        || nbuckets > LAYERS
        || !(0..=MAX as i32).contains(&limit)
        || !(0.0..=1.0).contains(&decay)
        || ema.is_null()
        || !ema.is_aligned()
        || (ema as usize)
            .checked_add(size_of::<[f32; TOTAL]>())
            .is_none()
    {
        return INVALID;
    }
    // SAFETY: the caller supplies live arrays. Keep EMA read-only until all
    // other inputs (including bucket slot lists) have been checked.
    let prev = unsafe { &*ema.cast::<[f32; TOTAL]>() };
    let (Some(hits), Some(slots), Some(bytes), Some(owners), Some(buckets)) = (unsafe {
        (
            input(hits, total, prev),
            input(slots, total, prev),
            input(bytes, total, prev),
            input(owners, nslots, prev),
            input(buckets, nbuckets, prev),
        )
    }) else {
        return INVALID;
    };

    let scale = if prefill {
        4. / (*hits.iter().max().unwrap()).max(1) as f32
    } else {
        1.
    };
    let floor = if prefill { 0.5 } else { 0. };
    let margin = if prefill { 0.25 } else { 0.45 };
    let mut plan = Plan {
        swaps: 0,
        ..INVALID
    };
    let mut scores = [0.; TOTAL];
    // Separate the branch-free score and validation pass from ranking.
    let mut valid = true;
    let mut resident = 0;
    let mut active = false;
    for id in 0..TOTAL {
        let h = hits[id];
        let score = prev[id] * decay + h as f32 * scale;
        valid &= (h >= 0)
            & (0.0..=f32::MAX).contains(&score)
            & (1..=usize::MAX - 255).contains(&bytes[id]);
        scores[id] = score;
        resident += usize::from(slots[id] >= 0);
        active |= h > 0;
    }
    if !valid || resident != nslots {
        return INVALID;
    }
    // Candidates are nonresidents, victims are residents. They fit together.
    let mut ranks = Vec::new();
    if active {
        if ranks.try_reserve_exact(TOTAL).is_err() {
            return INVALID;
        }
        for id in 0..TOTAL {
            let h = hits[id];
            if h == 0 {
                continue;
            }
            if !prefill {
                plan.lookups += i64::from(h);
                if slots[id] >= 0 {
                    plan.hits += i64::from(h);
                }
            }
            if slots[id] < 0 && scores[id] >= floor {
                ranks.push(Rank {
                    score: scores[id],
                    id: id as i32,
                });
            }
        }
    }
    plan.candidates = ranks.len() as i32;
    let top = ranks.len().min(2 * limit as usize);
    if top > 0 {
        order(ranks.as_mut_ptr(), ranks.len(), top, true);
        ranks.truncate(top);
    }

    // Unique capacities, ascending slots and the inverse ownership check
    // ensure that each victim appears exactly once across all buckets.
    let mut ranges = [(0, 0); LAYERS];
    let mut remaining = nslots;
    for (i, b) in buckets.iter().enumerate() {
        if b.count > remaining || buckets[..i].iter().any(|other| other.bytes == b.bytes) {
            return INVALID;
        }
        remaining -= b.count;
        // SAFETY: as for the other input arrays above.
        let Some(ids) = (unsafe { input(b.slots, b.count, prev) }) else {
            return INVALID;
        };
        let start = ranks.len();
        let mut last = -1;
        for &slot in ids {
            let Some(&owner) = owners.get(slot as usize) else {
                return INVALID;
            };
            let id = owner as usize;
            if slot <= last || slots.get(id) != Some(&slot) || (bytes[id] + 255) & !255 != b.bytes {
                return INVALID;
            }
            last = slot;
            if top > 0 {
                ranks.push(Rank {
                    score: scores[id],
                    id: slot,
                });
            }
        }
        if top > 0 {
            let keep = b.count.min(limit as usize);
            order(ranks[start..].as_mut_ptr(), b.count, keep, false);
            ranges[i] = (start, start + keep);
            ranks.truncate(start + keep);
        }
    }
    if remaining != 0 {
        return INVALID;
    }

    for c in &ranks[..top] {
        if plan.swaps == limit {
            break;
        }
        let need = (bytes[c.id as usize] + 255) & !255;
        let Some(i) = buckets.iter().position(|b| b.bytes == need) else {
            continue;
        };
        let (cur, end) = &mut ranges[i];
        if cur == end || c.score < ranks[*cur].score + margin {
            continue;
        }
        plan.entries[plan.swaps as usize] = Swap {
            expert: c.id,
            slot: ranks[*cur].id,
        };
        *cur += 1;
        plan.swaps += 1;
    }
    // SAFETY: EMA is exclusive, and all input borrows have ended.
    unsafe { ema.copy_from_nonoverlapping(scores.as_ptr(), TOTAL) };
    plan
}
