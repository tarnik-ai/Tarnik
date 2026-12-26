use crate::invalid;
use std::io::Result;

/// Byte-sum codebooks that keep the scaled integer in f32 without E4M3 rounding.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Codebook {
    Mul1F16,
    Pmul1xF16,
}

impl Codebook {
    pub fn name(self) -> &'static str {
        match self {
            Self::Mul1F16 => "mul1-f16",
            Self::Pmul1xF16 => "pmul1x-f16",
        }
    }

    pub(crate) fn multipliers(self) -> &'static [u32] {
        match self {
            Self::Mul1F16 => &[0x83DC_D12D],
            Self::Pmul1xF16 => &[0x1375_5EC1, 0xF8D9_B559],
        }
    }

    fn integers(self, state: u32) -> [i16; 2] {
        // Sum adjacent bytes in two independent 16-bit lanes. Even after
        // combining products each sum is at most 1020, so no carry crosses lanes.
        let pairs = |factor| {
            let x = state.wrapping_mul(factor);
            (x & 0x00ff_00ff) + ((x >> 8) & 0x00ff_00ff)
        };
        let factors = self.multipliers();
        let a = pairs(factors[0]);
        match self {
            Self::Mul1F16 => [a as i16 + (a >> 16) as i16 - 510, 0],
            Self::Pmul1xF16 => {
                let sums = a + pairs(factors[1]).rotate_left(16);
                [sums as i16 - 510, (sums >> 16) as i16 - 510]
            }
        }
    }
}

/// A width K in half-bit units and the codebook selected by the tensor name.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Encoding {
    book: Codebook,
    twice_k: u8,
}

impl Encoding {
    pub fn new(book: Codebook, twice_k: u8) -> Result<Self> {
        if !(1..=12).contains(&twice_k) || (book == Codebook::Mul1F16 && twice_k % 2 != 0) {
            return Err(invalid("unsupported width for EXLR8 codebook"));
        }
        Ok(Self { book, twice_k })
    }

    pub fn codebook(self) -> Codebook {
        self.book
    }

    pub fn twice_k(self) -> u8 {
        self.twice_k
    }

    pub fn tag(self) -> String {
        let half = if self.twice_k % 2 == 0 { "" } else { "p5" };
        format!("k{}{half}", self.twice_k / 2)
    }

    pub fn tile_bytes(self) -> usize {
        usize::from(self.twice_k) * 16
    }

    /// Decode one tile into row-major (input, output) order, before rotation and scales.
    pub fn decode_tile(self, raw: &[u8]) -> Result<[f32; 256]> {
        if raw.len() != self.tile_bytes() {
            return Err(invalid("wrong EXLR8 tile byte count"));
        }
        // The stream-to-matrix permutation is identical at every width.
        const POSITION: [u8; 256] = {
            let mut map = [0; 256];
            let mut j = 0;
            while j < 256 {
                let row = ((j >> 2) & 6) + (j & 1) + ((j & 2) << 2);
                let col = (j >> 5) + ((j & 4) << 1);
                map[j] = (16 * row + col) as u8;
                j += 1;
            }
            map
        };
        const C: f32 = 887.0 / 131_072.0; // IEEE binary16 0x1EEE
        let (step, mask, stride) = match self.book {
            Codebook::Mul1F16 => (self.twice_k / 2, 0xffff, 1),
            Codebook::Pmul1xF16 => (self.twice_k, 0xfffff, 2),
        };
        // A little-endian u32 read MSB first is a pair of swapped LE u16 words.
        // Seed with the last word for the windows that straddle the ring boundary.
        let words = raw.as_chunks::<4>().0;
        let word = |b| u64::from(u32::from_le_bytes(b));
        let mut window = word(words[words.len() - 1]);
        let mut end = step;
        let mut j = 0usize;
        // Scatter the bit windows first so codebook arithmetic runs on
        // contiguous states, independently of the variable bit width.
        let mut states = [0u32; 256];
        for &bytes in words {
            window = (window << 32) | word(bytes);
            while end <= 32 {
                let state = (window >> (32 - end)) as u32 & mask;
                let idx = usize::from(POSITION[j]);
                states[idx] = state;
                j += stride;
                end += step;
            }
            end -= 32;
        }
        debug_assert_eq!(j, 256);
        if self.book == Codebook::Mul1F16 {
            return Ok(states.map(|v| f32::from(self.book.integers(v)[0]) * C));
        }
        // Each paired state starts on an even row and produces the same
        // column in both rows. The odd row of states is unused.
        let mut tile = [0.; 256];
        for pair in 0..8 {
            for col in 0..16 {
                let i = 32 * pair + col;
                let [a, b] = self.book.integers(states[i]);
                tile[i] = f32::from(a) * C;
                tile[i + 16] = f32::from(b) * C;
            }
        }
        Ok(tile)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn published_integer_tables() {
        for (book, states, count, expected) in [
            (
                Codebook::Mul1F16,
                1 << 16,
                1,
                "85abd370a7531193db8b9df21a70a0a4dd870464ea74d7f33fff5db3213b929b",
            ),
            (
                Codebook::Pmul1xF16,
                1 << 20,
                2,
                "1371509153e88d27e56616f2aadff81a2c3e3c5043f8fd1829606198cc9cd9a8",
            ),
        ] {
            let mut hash = Sha256::new();
            for state in 0..states {
                for n in &book.integers(state)[..count] {
                    hash.update(n.to_le_bytes());
                }
            }
            assert_eq!(format!("{:x}", hash.finalize()), expected);
        }
    }

    #[test]
    fn published_tile_prefixes_and_independent_vectors() {
        use Codebook::*;
        for (book, twice_k, expected) in [
            (Mul1F16, 12, "8194763e86479b2e"),
            (Pmul1xF16, 11, "77a36b43b71e4c6b"),
            (Pmul1xF16, 12, "aebf5b38d2a71e33"),
            // Full hashes from a separate cyclic-bitstring reference.
            (
                Mul1F16,
                2,
                "defd5744b424fff21f1fcefb73fa6596231a76965c841ea9ecf3f3ddabfee4d4",
            ),
            (
                Mul1F16,
                10,
                "a3f054857baf1909dbfd142912efcd712127cd9ed9ce9858a4ec250c3cfbc3a7",
            ),
            (
                Pmul1xF16,
                1,
                "9bcc36aa66b6d643d5e1a7f35ff0382c38e0862adc4ffceadbe989ae04a131c0",
            ),
            (
                Pmul1xF16,
                8,
                "001b72fd5bd4d03f0cf5a60759eef1cacaeceec53debfb965cc4caca695d0bcf",
            ),
            (
                Pmul1xF16,
                9,
                "07773e1f5adc34333a9be5c8ab6ec59444a7ab35d7dbb73a705d92628e1df960",
            ),
            (
                Pmul1xF16,
                3,
                "a862b45e094dd242e8b70f654e9138ba76e7cbc1271edc17df63ba376032553c",
            ),
            (
                Pmul1xF16,
                4,
                "51391889ffcb15c4acc71ccf8e74c9e848951608d102db1be92d55516af73081",
            ),
            (
                Pmul1xF16,
                6,
                "bc70706771c005f1e9b2528e6cfa4263b842d0c363d0f4566b1e7bed058da0a1",
            ),
        ] {
            let e = Encoding::new(book, twice_k).unwrap();
            let bytes: Vec<_> = (0..e.tile_bytes()).map(|i| (37 * i + 11) as u8).collect();
            let mut hash = Sha256::new();
            for value in e.decode_tile(&bytes).unwrap() {
                hash.update(value.to_le_bytes());
            }
            assert!(format!("{:x}", hash.finalize()).starts_with(expected));
        }
    }

    #[test]
    fn all_half_bit_widths_and_lengths() {
        for k in 0..=13 {
            for book in [Codebook::Mul1F16, Codebook::Pmul1xF16] {
                let e = Encoding::new(book, k);
                let valid = (1..=12).contains(&k) && (book == Codebook::Pmul1xF16 || k % 2 == 0);
                assert_eq!(e.is_ok(), valid);
                if let Ok(e) = e {
                    let n = e.tile_bytes();
                    let fill = vec![0; n + 1];
                    assert!(e.decode_tile(&fill).is_err());
                    assert!(e.decode_tile(&fill[..n - 1]).is_err());
                    assert_eq!(
                        e.decode_tile(&fill[..n]).unwrap(),
                        [-510. * 887. / 131072.; 256]
                    );
                }
            }
        }
    }
}
