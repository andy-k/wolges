// Copyright (C) 2020-2026 Andy Kurnia.

const LANES: usize = 8;
const BLOCK: usize = LANES * std::mem::size_of::<u64>();
const K: u64 = 3467;

pub struct Digest {
    lanes: [u64; LANES],
    pending: [u8; BLOCK],
    num_pending: usize,
    len: u64,
}

impl Default for Digest {
    fn default() -> Self {
        Self {
            lanes: [0; LANES],
            pending: [0; BLOCK],
            num_pending: 0,
            len: 0,
        }
    }
}

impl Digest {
    #[inline(always)]
    fn take(&mut self, block: &[u8; BLOCK]) {
        for (lane, word) in self.lanes.iter_mut().zip(block.as_chunks::<8>().0) {
            *lane = (*lane ^ u64::from_le_bytes(*word)).wrapping_mul(K);
        }
    }

    pub fn write(&mut self, mut bytes: &[u8]) {
        self.len += bytes.len() as u64;
        if self.num_pending != 0 {
            let n = (BLOCK - self.num_pending).min(bytes.len());
            self.pending[self.num_pending..self.num_pending + n].copy_from_slice(&bytes[..n]);
            self.num_pending += n;
            bytes = &bytes[n..];
            if self.num_pending < BLOCK {
                return;
            }
            let block = self.pending;
            self.take(&block);
            self.num_pending = 0;
        }
        let (blocks, tail) = bytes.as_chunks::<BLOCK>();
        for block in blocks {
            self.take(block);
        }
        self.pending[..tail.len()].copy_from_slice(tail);
        self.num_pending = tail.len();
    }

    pub fn finish(&self) -> u64 {
        let mut last = [0u8; BLOCK];
        last[..self.num_pending].copy_from_slice(&self.pending[..self.num_pending]);
        let mut lanes = self.lanes;
        for (lane, word) in lanes.iter_mut().zip(last.as_chunks::<8>().0) {
            *lane = (*lane ^ u64::from_le_bytes(*word)).wrapping_mul(K);
        }
        lanes
            .iter()
            .fold(self.len, |h, &lane| (h ^ lane).wrapping_mul(K))
    }

    pub fn of(bytes: &[u8]) -> u64 {
        let mut digest = Self::default();
        digest.write(bytes);
        digest.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_digest_as_the_whole() {
        let bytes = (0..1000u32)
            .map(|i| (i * 7 + i / 3) as u8)
            .collect::<Vec<_>>();
        let whole = Digest::of(&bytes);
        for cut in [0, 1, 7, 63, 64, 65, 500, 999, 1000] {
            let mut digest = Digest::default();
            digest.write(&bytes[..cut]);
            for piece in bytes[cut..].chunks(13) {
                digest.write(piece);
            }
            assert_eq!(digest.finish(), whole);
        }
    }

    #[test]
    fn trailing_zeros_change_the_digest() {
        assert_ne!(Digest::of(b"ab"), Digest::of(b"ab\0"));
        assert_ne!(Digest::of(&[]), Digest::of(&[0]));
        assert_ne!(Digest::of(&[0; 64]), Digest::of(&[0; 65]));
    }
}
