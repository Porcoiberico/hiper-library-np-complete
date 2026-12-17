/// Generador pseudoaleatorio determinista Xoshiro256** (rápido y reproducible).
#[derive(Clone, Debug)]
pub struct FastRng {
    state: [u64; 4],
}

impl FastRng {
    /// Inicializa el estado a partir de una semilla de 64 bits mediante SplitMix64.
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let mut next_splitmix = || -> u64 {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let state = [
            next_splitmix(),
            next_splitmix(),
            next_splitmix(),
            next_splitmix(),
        ];
        Self { state }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1]
            .wrapping_mul(5)
            .rotate_left(7)
            .wrapping_mul(9);

        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Entero uniforme en `0..upper` (devuelve `0` si `upper == 0`).
    #[inline]
    pub fn next_usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    /// Entero uniforme en `0..=max_inclusive`.
    #[inline]
    pub fn next_u64_inclusive(&mut self, max_inclusive: u64) -> u64 {
        if max_inclusive == u64::MAX {
            return self.next_u64();
        }
        self.next_u64() % (max_inclusive + 1)
    }

    /// Número real uniforme en `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}
