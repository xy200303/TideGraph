#[derive(Clone, Copy)]
pub(super) struct FastRng {
    pub(super) s0: u64,
    pub(super) s1: u64,
}

impl FastRng {
    pub(super) fn from_seed(seed: u64, stream: u64) -> Self {
        let mut sm = seed
            .wrapping_add(stream.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(0xD1B5_4A32_D192_ED03);
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut s0 = next_sm();
        let s1 = next_sm();
        if s0 == 0 && s1 == 0 {
            s0 = 1;
        }
        Self { s0, s1 }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let s0 = self.s0;
        let mut s1 = self.s1;
        let res = s0.wrapping_add(s1).rotate_left(17).wrapping_add(s0);
        s1 ^= s0;
        self.s0 = s0.rotate_left(49) ^ s1 ^ (s1 << 21);
        self.s1 = s1.rotate_left(28);
        res
    }

    #[inline]
    pub(super) fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    #[inline]
    pub(super) fn gen_index(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            ((self.next_u64() as u128 * upper as u128) >> 64) as usize
        }
    }

    #[inline]
    pub(super) fn next_exp1(&mut self) -> f64 {
        let u = self.next_f64().clamp(1e-15, 1.0 - 1e-15);
        -u.ln()
    }
}
