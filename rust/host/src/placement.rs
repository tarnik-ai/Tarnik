//! Initial IQ expert residency after the native engine reserves staging space.
use std::cmp::Reverse;

const LAYERS: usize = 40;
const EXPERTS: usize = 256;
const TOTAL: usize = LAYERS * EXPERTS;
const _: () = assert!(TOTAL <= u16::MAX as usize);

#[repr(C)]
#[derive(Default)]
pub struct TarnikExpertPlacement {
    pub vram_bytes: usize,
    pub uva_bytes: usize,
    pub vram_experts: i32,
}

/// A missing Q4EP histogram selects round-robin order. A valid all-zero
/// histogram instead preserves the original layer-major order.
///
/// # Safety
/// The caller provides live, initialized arrays for this call. Each layer has
/// one 256-byte-aligned size, each expert one optional count and one exclusive
/// output byte. No pointers are retained.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tarnik_place_iq_experts(
    aligned: *const usize,
    layers: usize,
    counts: *const u32,
    resident: *mut u8,
    total: usize,
    budget: usize,
) -> TarnikExpertPlacement {
    let invalid = TarnikExpertPlacement {
        vram_experts: -1,
        ..Default::default()
    };
    let start = resident as usize;
    let Some(end) = start.checked_add(TOTAL) else {
        return invalid;
    };
    let disjoint = |addr: usize, size: usize| {
        addr.checked_add(size)
            .is_some_and(|last| last <= start || addr >= end)
    };
    if layers != LAYERS
        || total != TOTAL
        || resident.is_null()
        || aligned.is_null()
        || !aligned.is_aligned()
        || !disjoint(aligned as usize, size_of::<[usize; LAYERS]>())
        || (!counts.is_null()
            && (!counts.is_aligned() || !disjoint(counts as usize, size_of::<[u32; TOTAL]>())))
    {
        return invalid;
    }

    // SAFETY: fixed lengths and disjoint output checked above. The caller
    // guarantees valid storage for these synchronous borrows.
    let sizes = unsafe { &*aligned.cast::<[usize; LAYERS]>() };
    let flags = unsafe { &mut *resident.cast::<[u8; TOTAL]>() };
    let mut plan = TarnikExpertPlacement::default();
    for &size in sizes {
        if size == 0 || size % 256 != 0 || size > (usize::MAX - plan.uva_bytes) / EXPERTS {
            return invalid;
        }
        plan.uva_bytes += size * EXPERTS;
    }
    if budget >= plan.uva_bytes {
        flags.fill(1);
        plan.vram_experts = TOTAL as i32;
        plan.vram_bytes = plan.uva_bytes;
        plan.uva_bytes = 0;
        return plan;
    }

    let mut assign = |idx: usize| {
        let size = sizes[idx / EXPERTS];
        let fits = size <= budget - plan.vram_bytes;
        flags[idx] = u8::from(fits);
        if fits {
            plan.vram_bytes += size;
            plan.uva_bytes -= size;
            plan.vram_experts += 1;
        }
    };
    if counts.is_null() {
        for expert in 0..EXPERTS {
            for layer in 0..LAYERS {
                assign(layer * EXPERTS + expert);
            }
        }
    } else {
        // SAFETY: the optional aligned, disjoint counts cover all experts.
        let counts = unsafe { &*counts.cast::<[u32; TOTAL]>() };
        let mut order = Vec::new();
        if order.try_reserve_exact(TOTAL).is_err() {
            return invalid;
        }
        order.extend(0..TOTAL as u16);
        // The original stable sort breaks ties by ascending layer-major ID.
        order.sort_unstable_by_key(|&id| (Reverse(counts[usize::from(id)]), id));
        for id in order {
            assign(usize::from(id));
        }
    }
    plan
}
