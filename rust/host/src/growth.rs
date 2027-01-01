//! Stable virtual addresses for INT8 KV. CUDA registration runs on the engine thread.
use std::{ffi::c_void, ptr};

type Pin = unsafe extern "C" fn(*mut c_void, usize) -> bool;

#[derive(Default)]
struct Growth {
    limit: usize,
    pinned: usize,
    failed: bool,
    pools: Vec<(*mut u8, usize)>,
    registrations: Vec<*mut c_void>,
}

impl Growth {
    fn map(&mut self, stride: usize) -> *mut c_void {
        if self.pinned != 0 || !matches!(stride, 32 | 512) || self.pools.try_reserve(1).is_err() {
            return ptr::null_mut();
        }
        // SAFETY: private anonymous mapping. No fixed address or borrowed fd.
        let p = unsafe {
            libc::mmap(
                ptr::null_mut(),
                self.limit * stride,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return ptr::null_mut();
        }
        self.pools.push((p.cast(), stride));
        p
    }

    fn grow(&mut self, end: usize, pin: Pin) -> bool {
        if self.failed
            || end <= self.pinned
            || end > self.limit
            || (end != self.limit && !end.is_multiple_of(4096))
            || self.pools.is_empty()
            || self.registrations.try_reserve(self.pools.len()).is_err()
        {
            return false;
        }
        let mark = self.registrations.len();
        for &(base, stride) in &self.pools {
            let p = base.wrapping_add(self.pinned * stride).cast();
            // SAFETY: each new extent lies within its pool, after all live registrations.
            if !unsafe { pin(p, (end - self.pinned) * stride) } {
                while self.registrations.len() > mark {
                    let old = self.registrations[self.registrations.len() - 1];
                    // SAFETY: release only successful registrations made by this transaction.
                    if !unsafe { pin(old, 0) } {
                        // Keep the live mapping until teardown and forbid overlapping retries.
                        self.failed = true;
                        break;
                    }
                    self.registrations.pop();
                }
                return false;
            }
            self.registrations.push(p);
        }
        self.pinned = end;
        true
    }

    fn release(&mut self, pin: Pin) {
        for p in self.registrations.drain(..).rev() {
            // SAFETY: device synchronization completed before the owner called free.
            if !unsafe { pin(p, 0) } {
                return;
            } // Never unmap a possibly registered pool.
        }
        for (base, stride) in self.pools.drain(..) {
            // SAFETY: every CUDA registration is gone. No live users remain.
            unsafe { libc::munmap(base.cast(), self.limit * stride) };
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn tarnik_growth_new(limit: usize) -> *mut Growth {
    if limit == 0 || limit > isize::MAX as usize / 512 {
        return ptr::null_mut();
    }
    Box::into_raw(Box::new(Growth {
        limit,
        ..Default::default()
    }))
}

#[unsafe(no_mangle)]
extern "C" fn tarnik_growth_map(growth: &mut Growth, stride: usize) -> *mut c_void {
    growth.map(stride)
}

/// # Safety
/// All prior DMA is complete. The synchronous callback releases on zero length
/// and leaves no registration on a failed pin. It must not unwind or re-enter.
#[unsafe(no_mangle)]
unsafe extern "C" fn tarnik_growth_pin(growth: &mut Growth, end: usize, pin: Pin) -> bool {
    growth.grow(end, pin)
}

/// # Safety
/// Pass a live exclusive handle exactly once after device synchronization.
#[unsafe(no_mangle)]
unsafe extern "C" fn tarnik_growth_free(growth: *mut Growth, pin: Pin) {
    if !growth.is_null() {
        // SAFETY: the caller relinquishes all mapped addresses as well as the handle.
        unsafe { Box::from_raw(growth) }.release(pin);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    static ACTIVE: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn fake(_: *mut c_void, len: usize) -> bool {
        if len == 0 {
            ACTIVE.fetch_sub(1, SeqCst);
        } else if ACTIVE.load(SeqCst) == 3 {
            return false;
        } else {
            ACTIVE.fetch_add(1, SeqCst);
        }
        true
    }

    #[test]
    fn partial_registration_failure_preserves_committed_pools() {
        let mut g = Growth {
            limit: 8192,
            ..Default::default()
        };
        assert!(!g.map(512).is_null() && !g.map(32).is_null());
        assert!(!g.grow(1, fake));
        assert!(g.grow(4096, fake));
        assert!(!g.grow(8192, fake));
        assert_eq!((g.pinned, ACTIVE.load(SeqCst)), (4096, 2));
        assert!(g.map(32).is_null());
        g.release(fake);
        assert_eq!(ACTIVE.load(SeqCst), 0);
    }
}
