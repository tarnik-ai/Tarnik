#pragma once
// Tarnik Community. Each side owns its allocations. Borrowed pointers are synchronous.
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { TARNIK_KV_IQ = 0, TARNIK_KV_NVFP4 = 1 };
enum {
    TARNIK_KV_OK = 0,
    TARNIK_KV_INVALID = 1,
    TARNIK_KV_INVALID_RESIDENT = 2,
    TARNIK_KV_REQUIRES_INT8 = 3
};

// Bytes per key per layer. Mode 3 uses half data_bytes for V, with the same scales.
// Resident pools include a full last page.
typedef struct TarnikKvPlan {
    int32_t status, mode, groups, resident_tokens;
    uint64_t data_bytes, scale_bytes;
} TarnikKvPlan;

// -1 selects auto mode or omits --kv-resident. Zero disables IQ streaming.
TarnikKvPlan tarnik_kv_plan(uint32_t backend, int32_t max_seq, int32_t requested_mode,
                            int32_t resident, uint64_t effective_vram_bytes);

typedef struct TarnikExpertPlacement {
    size_t vram_bytes, uva_bytes;
    int32_t vram_experts;
} TarnikExpertPlacement;

// IQ: 40 sizes rounded up to 256 bytes and 40 x 256 layer-major counts or NULL.
// The exclusive output has total initialized bytes. A negative vram_experts
// signals an error and leaves the output unchanged.
TarnikExpertPlacement tarnik_place_iq_experts(const size_t* aligned, size_t layers,
    const uint32_t* counts, uint8_t* resident, size_t total, size_t budget);

#ifdef __linux__
// The worker owns stdin for this call. All request fields expire on return
// from dispatch. A null request passes an image line or clears pending images
// (zero bytes). Dispatch must not throw. Return <0 to terminate the worker.
enum { TARNIK_DONE = 0, TARNIK_REJECTED = 1, TARNIK_CANCELLED = 2 };
typedef struct TarnikGeneration {
    const int64_t *prompt, *stops;
    size_t length, stop_count, suffix, offset;
    uint64_t request_id, seed;
    int32_t mode, max_new, top_k;
    float temp, top_p, presence, frequency, repetition, min_p;
    bool sampled, resume, default_stops;
} TarnikGeneration;
typedef int (*TarnikDispatch)(void*, const TarnikGeneration*, const char*, size_t);
int tarnik_serve(void* context, TarnikDispatch dispatch, int32_t max_seq, int32_t vocab,
                 bool draft, bool sampling, bool tagged, bool iq);

// Exclusive Linux KV mappings. Pin returns false without leaving a live
// registration. Zero bytes releases a registered extent. Synchronize the
// device before growing or freeing the pools. All mapped addresses expire on free.
typedef struct TarnikGrowth TarnikGrowth;
typedef bool (*TarnikPin)(void*, size_t bytes);
TarnikGrowth* tarnik_growth_new(size_t limit);
void* tarnik_growth_map(TarnikGrowth*, size_t stride);
bool tarnik_growth_pin(TarnikGrowth*, size_t end, TarnikPin);
void tarnik_growth_free(TarnikGrowth*, TarnikPin);

// One exclusive cache per worker. Index only committed history before the
// anchor token. A positive lookup window selects IQ, zero selects Blackwell.
typedef struct TarnikCache TarnikCache;
typedef struct TarnikMatch { int32_t pos, length; } TarnikMatch;
TarnikCache* tarnik_cache_new(void);
void tarnik_cache_free(TarnikCache*);
void tarnik_index_prompt(TarnikCache*, const int64_t* ids, size_t n);
void tarnik_index_push(TarnikCache*, int64_t id);
TarnikMatch tarnik_suffix(const TarnikCache*, int64_t anchor, int32_t window, int32_t threshold);

// Snapshot storage belongs to Rust. Transfer must complete all copies before
// returning. The caller keeps both token arrays live and immutable throughout.
typedef void (*TarnikTransfer)(void*, uint8_t* data, size_t bytes, size_t tokens, bool restore);
size_t tarnik_swap(TarnikCache*, const int64_t* next, size_t count, const int64_t* saved,
                   size_t n, size_t bytes, size_t slots, size_t budget, void* ctx, TarnikTransfer);

// IQ cache policy. Each bucket borrows its ascending slot IDs. The callback
// permutes n entries to order the first keep using the native STL tie order.
enum { TARNIK_CACHE_MAX_SWAPS = 192 };
typedef struct TarnikCacheRank { float first; int32_t second; } TarnikCacheRank;
typedef void (*TarnikCacheOrder)(TarnikCacheRank*, size_t n, size_t keep, bool descending);
typedef struct TarnikCacheBucket {
    size_t bytes;
    const int32_t* slots;
    size_t count;
} TarnikCacheBucket;
typedef struct TarnikCacheSwap { int32_t expert, slot; } TarnikCacheSwap;
typedef struct TarnikCachePlan {
    int64_t lookups, hits;
    int32_t candidates, swaps;
    TarnikCacheSwap entries[TARNIK_CACHE_MAX_SWAPS];
} TarnikCachePlan;

// hits, ema, slots and bytes cover total experts. Only ema is writable.
// A negative swap count reports an error and leaves ema unchanged.
TarnikCachePlan tarnik_adapt_iq_cache(const int32_t* hits, float* ema, const int32_t* slots,
    const size_t* bytes, size_t total, const int32_t* owners, size_t nslots,
    const TarnikCacheBucket* buckets, size_t nbuckets, int32_t limit,
    float decay, bool prefill, TarnikCacheOrder order);

// Synchronous host-only load into dst_len exclusively writable bytes.
// Returns NULL on success or a static error string. Discard dst on error.
const char* tarnik_load_ple_ram(const char* path, uint64_t data_off,
                               uint64_t rows, uint32_t ggml_type,
                               uint8_t* dst, size_t dst_len);

// Validate all FP8 shards before requesting one exclusive host allocation.
// Return NULL from allocate on failure. The caller owns the buffer even on
// a subsequent read error. No borrowed memory survives the synchronous call.
typedef uint8_t* (*TarnikPleAllocate)(void* ctx, size_t bytes);
const char* tarnik_load_fp8_ple(const char* dir, void* ctx, TarnikPleAllocate allocate);

// Linux IQ. Borrow n tokens, optional n tree pairs (at most 8) and the
// validated pack constants. Write n * 16 rows. Discard rows on failure.
bool tarnik_ple_resolve_rows(const int64_t* tokens, size_t n, const int64_t prev[2],
    const int8_t (*tree)[2], const int64_t mult[3], const int64_t offs[16],
    const int64_t sizes[16], int64_t* rows);

// One exclusive FIFO index per reader. C++ retains all row data.
typedef struct TarnikPleCache TarnikPleCache;
TarnikPleCache* tarnik_ple_cache_new(size_t capacity);
void tarnik_ple_cache_free(TarnikPleCache*);
// Disjoint arrays of n IDs and slots. Probe returns hit slots or UINT32_MAX.
// After validating and assembling the same batch, commit returns write slots
// in row order or UINT32_MAX to skip. Never commit a failed read.
bool tarnik_ple_cache_slots(TarnikPleCache*, const int64_t* rows, uint32_t* slots,
                            size_t n, bool commit);

// Two disjoint arrays of len uint32_t. Replace request IDs by their slots in
// the sorted unique blocks. Return the block count, zero on empty or invalid input.
size_t tarnik_ple_block_slots(uint32_t* requests, uint32_t* blocks, size_t len);

// Synchronous pread into len exclusive bytes. Return 0 on success, -1 on
// early EOF, or a positive errno on error. The caller owns fd and dst.
int tarnik_pread_exact(int fd, uint64_t offset, void* dst, size_t len);

// Scatter rows of width bytes into a writable buffer. Both fd and dst are
// borrowed synchronously. On error discard the partially written buffer.
const char* tarnik_read_model_rows(int fd, uint64_t offset, void* dst, size_t dst_len,
                                   size_t width, size_t stride, size_t rows);

// A name is len bytes, without a NUL. Offsets are relative to data.
typedef struct TarnikQ4BEntry {
    const char* name;
    size_t len, relative;
} TarnikQ4BEntry;

// Immutable file. Consume all borrowed data synchronously, without throwing.
// The callback and loader return NULL on success or a static diagnostic.
typedef const char* (*TarnikQ4BUpload)(void* ctx, const uint8_t* data, size_t bytes,
                                       const TarnikQ4BEntry* entries, uint32_t count);
const char* tarnik_upload_q4b(const char* path, void* ctx, TarnikQ4BUpload upload);
#endif

// Longest matching whole 64-token checkpoint. Each array covers limit IDs.
size_t tarnik_checkpoint_limit(const int64_t* saved, const int64_t* next, size_t limit);

// Borrow only for this call. CRC32 covers the first prefix IDs as little-endian i64s.
bool tarnik_host_prefix_matches(const int64_t* ids, size_t count, size_t prefix, uint32_t crc);

// Append n IDs. Only the last suffix tokens contribute to counts. Each of
// ceil(vocab/32) zeroed history words holds 32 two-bit tags, low bits first.
// Supply vocab counts or NULL to disable counting. Read counts only when the
// TARNIK_EMITTED bit is set. Arrays must not overlap. Discard on failure.
enum { TARNIK_EMITTED = 2 };
bool tarnik_update_history(const int64_t* ids, size_t n, size_t suffix, bool repetition,
                           uint64_t* history, uint32_t* counts, size_t vocab);

#ifdef __cplusplus
}
#endif
