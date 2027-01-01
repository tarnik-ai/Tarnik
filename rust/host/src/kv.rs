//! QSA cache planning for the IQ and NVFP4 engines. Sizes are per K per layer. K8V4 halves the V data allocation.

const IQ: u32 = 0;
const NVFP4: u32 = 1;
const INVALID: i32 = 1;
const INVALID_RESIDENT: i32 = 2;
const REQUIRES_INT8: i32 = 3;
const GIB: u64 = 1 << 30;

#[repr(C)]
#[derive(Debug, Default)]
pub struct TarnikKvPlan {
    pub status: i32,
    pub mode: i32,
    pub groups: i32,
    pub resident_tokens: i32,
    pub data_bytes: u64,
    pub scale_bytes: u64,
}

/// Both auto mode and an omitted --kv-resident are represented by -1.
/// A zero resident count explicitly disables IQ streaming, including at 64K.
#[unsafe(no_mangle)]
pub extern "C" fn tarnik_kv_plan(
    backend: u32,
    max_seq: i32,
    requested_mode: i32,
    resident: i32,
    effective_vram: u64,
) -> TarnikKvPlan {
    let reject = |status, mode| TarnikKvPlan {
        status,
        mode,
        ..Default::default()
    };
    if !matches!(backend, IQ | NVFP4)
        || max_seq <= 0
        || !(-1..=3).contains(&requested_mode)
        || (requested_mode == 3 && backend != IQ)
        // The original NVFP4 indexer computes (max_seq + 4 - 1) / 4 as int.
        || (backend == NVFP4 && (resident != -1 || max_seq.checked_add(4).is_none()))
    {
        return reject(INVALID, 0);
    }

    let mode = if requested_mode >= 0 {
        requested_mode
    } else if backend == NVFP4 || effective_vram >= 20 * GIB {
        match max_seq {
            ..=65536 => 0,
            65537..=524544 => 1,
            _ => 2,
        }
    } else if (effective_vram >= 10 * GIB && max_seq <= 131072)
        || (effective_vram >= 7 * GIB && max_seq <= 32768)
    {
        1
    } else {
        2
    };

    let resident_tokens = match resident {
        -1 if backend == IQ && mode == 1 && max_seq >= 65536 => 65536,
        -1 => 0,
        n if n < 0 || n > max_seq || n % 4 != 0 => return reject(INVALID_RESIDENT, mode),
        n if n > 0 && mode != 1 => return reject(REQUIRES_INT8, mode),
        n => n,
    };
    let groups = max_seq / 4 + i32::from(max_seq % 4 != 0);
    // Resident fills read whole four-token pages, even for the final group.
    let tokens = if resident_tokens > 0 {
        groups as u64 * 4
    } else {
        max_seq as u64
    };
    let (data, scales) = match mode {
        0 => (1024, 0),                    // BF16
        1 if backend == NVFP4 => (512, 8), // FP8, two float scales
        1 | 3 => (512, 32),                // INT8 keys, sixteen half scales
        _ => (256, 32),                    // INT4
    };
    // tokens <= 2^31. Products fit u64, but the allocator accepts size_t.
    let data_bytes = tokens * data;
    let scale_bytes = tokens * scales;
    let largest = if resident_tokens > 0 {
        2 * (data_bytes + scale_bytes)
    } else {
        data_bytes
    };
    if largest > usize::MAX as u64 {
        return reject(INVALID, mode);
    }
    TarnikKvPlan {
        status: 0,
        mode,
        groups,
        resident_tokens,
        data_bytes,
        scale_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_uses_effective_memory_only_for_iq() {
        for (gib, limit, at, above) in [
            (7, 32768, 1, 2),
            (10, 131072, 1, 2),
            (20, 65536, 0, 1),
            (20, 524544, 1, 2),
        ] {
            let mode = |n, bytes| tarnik_kv_plan(IQ, n, -1, -1, bytes).mode;
            assert_eq!(mode(limit, gib * GIB), at);
            assert_eq!(mode(limit + 1, gib * GIB), above);
            assert_ne!(mode(limit, gib * GIB - 1), at);
        }
        let fp = tarnik_kv_plan(NVFP4, 65537, -1, -1, 0);
        assert_eq!((fp.status, fp.mode, fp.resident_tokens), (0, 1, 0));
        assert_eq!((fp.data_bytes, fp.scale_bytes), (65537 * 512, 65537 * 8));
    }

    #[test]
    fn resident_pools_pad_only_the_last_page() {
        let auto = tarnik_kv_plan(IQ, 65537, -1, -1, 12 * GIB);
        assert_eq!(
            (auto.status, auto.groups, auto.resident_tokens),
            (0, 16385, 65536)
        );
        assert_eq!(
            (auto.data_bytes, auto.scale_bytes),
            (65540 * 512, 65540 * 32)
        );
        let native = tarnik_kv_plan(IQ, 65537, -1, 0, 12 * GIB);
        assert_eq!(native.resident_tokens, 0);
        assert_eq!(
            (native.data_bytes, native.scale_bytes),
            (65537 * 512, 65537 * 32)
        );
    }

    #[test]
    fn rejects_invalid_or_incompatible_requests() {
        let plan = tarnik_kv_plan(IQ, 65536, 3, -1, 0);
        assert_eq!(
            (
                plan.status,
                plan.resident_tokens,
                plan.data_bytes,
                plan.scale_bytes
            ),
            (0, 0, 65536 * 512, 65536 * 32)
        );
        assert_eq!(tarnik_kv_plan(IQ, 4, 3, 4, 0).status, REQUIRES_INT8);
        assert_eq!(tarnik_kv_plan(NVFP4, 4, 3, -1, 0).status, INVALID);
        assert_eq!(tarnik_kv_plan(IQ, 4, 1, 3, 0).status, INVALID_RESIDENT);
        assert_eq!(tarnik_kv_plan(IQ, 4, -1, 4, 0).status, REQUIRES_INT8);
        assert_eq!(tarnik_kv_plan(NVFP4, 4, 1, 0, 0).status, INVALID);
        assert_eq!(
            tarnik_kv_plan(NVFP4, i32::MAX - 3, 1, -1, 0).status,
            INVALID
        );
    }
}
