//! The C++ and CUDA implementations have the same synchronous host-slice ABI.
use std::io;
use tarnik_exlr8::{Codebook, PackedProjection, Projection};

unsafe extern "C" {
    fn tarnik_exlr8_project(
        codes: *const u8,
        bytes: usize,
        stride: usize,
        input: *const f32,
        suh: *const f32,
        rows: usize,
        svh: *const f32,
        output: *mut f32,
        cols: usize,
        book: u32,
        twice_k: u32,
        down: u32,
    ) -> i32;
}

pub fn project(p: &PackedProjection, input: &[f32], output: &mut [f32]) -> io::Result<()> {
    if p.input_scale.len() != input.len() || p.output_scale.len() != output.len() {
        return Err(io::Error::other("native projection scale length mismatch"));
    }
    let book = match p.encoding.codebook() {
        Codebook::Mul1F16 => 0,
        Codebook::Pmul1xF16 => 1,
    };
    // SAFETY: lengths are from live slices, scale lengths match, and output
    // is exclusively borrowed. The bridge retains no borrowed host pointers.
    let rc = unsafe {
        tarnik_exlr8_project(
            p.codes.as_ptr(),
            p.codes.len(),
            p.unit_stride,
            input.as_ptr(),
            p.input_scale.as_ptr(),
            input.len(),
            p.output_scale.as_ptr(),
            output.as_mut_ptr(),
            output.len(),
            book,
            p.encoding.twice_k().into(),
            u32::from(p.projection == Projection::Down),
        )
    };
    match rc {
        0 => Ok(()),
        -1 => Err(io::Error::other("invalid native projection")),
        _ => Err(io::Error::other(format!("CUDA projection error {rc}"))),
    }
}
