use std::collections::HashMap;

/// Mapa de bits compacto (1 bit por elemento sobre palabras `u64`).
#[derive(Clone, Debug)]
pub struct BitSet {
    words: Vec<u64>,
    len: usize,
}

impl BitSet {
    /// Inicializa todos los bits a `0`.
    pub fn new(len: usize) -> Self {
        Self {
            words: vec![0u64; len.div_ceil(64)],
            len,
        }
    }

    /// Inicializa todos los bits a `1`.
    pub fn new_all_ones(len: usize) -> Self {
        let mut words = vec![u64::MAX; len.div_ceil(64)];
        let rem = len & 63;
        if rem != 0 {
            if let Some(last) = words.last_mut() {
                *last = (1u64 << rem) - 1;
            }
        }
        Self { words, len }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        debug_assert!(idx < self.len);
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        debug_assert!(idx < self.len);
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub fn clear(&mut self, idx: usize) {
        debug_assert!(idx < self.len);
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.words.len() * std::mem::size_of::<u64>()
    }
}

/// Sumas prefijas acumuladas sobre un `BitSet` para consultas de rango y estimación MRV en O(1).
#[derive(Clone, Debug)]
pub struct PrefixCounts {
    prefix: Vec<u32>,
}

impl PrefixCounts {
    pub fn from_bitset(bs: &BitSet) -> Self {
        assert!(bs.len() <= u32::MAX as usize);
        let mut prefix = Vec::with_capacity(bs.words().len() + 1);
        prefix.push(0u32);
        let mut acc: u32 = 0;
        for &w in bs.words() {
            acc += w.count_ones();
            prefix.push(acc);
        }
        Self { prefix }
    }

    /// Cuenta bits a `1` en el intervalo `[0, end)`.
    #[inline]
    pub fn rank1(&self, bs: &BitSet, end: usize) -> usize {
        let end = end.min(bs.len());
        let full_words = end >> 6;
        let rem = end & 63;
        let mut total = self.prefix[full_words] as usize;
        if rem != 0 {
            let mask = (1u64 << rem) - 1;
            total += (bs.words()[full_words] & mask).count_ones() as usize;
        }
        total
    }

    /// Cuenta bits a `0` en `[0, end)`.
    #[inline]
    pub fn rank0(&self, bs: &BitSet, end: usize) -> usize {
        end.min(bs.len()) - self.rank1(bs, end)
    }

    /// Cuenta bits a `1` en `[start, end)`.
    #[inline]
    pub fn count_ones_in(&self, bs: &BitSet, start: usize, end: usize) -> usize {
        if end <= start {
            return 0;
        }
        self.rank1(bs, end) - self.rank1(bs, start)
    }

    /// Cuenta bits a `0` (posiciones libres) en `[start, end)`.
    #[inline]
    pub fn count_zeros_in(&self, bs: &BitSet, start: usize, end: usize) -> usize {
        if end <= start {
            return 0;
        }
        let s = start.min(bs.len());
        let e = end.min(bs.len());
        (e - s) - (self.rank1(bs, e) - self.rank1(bs, s))
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.prefix.len() * std::mem::size_of::<u32>()
    }
}

/// Índice Rank/Select O(1) de dos niveles para mapear un subespacio libre `0..L`
/// sin guardar un vector denso `Vec<u32>` de `L` elementos.
/// Los bits a `1` representan posiciones libres; los `0`, posiciones fijadas/ocupadas.
#[derive(Clone, Debug)]
pub struct FreeSelectIndex {
    free_bits: BitSet,
    word_prefix: Vec<u32>,
    samples: Vec<u32>,
    total_free: usize,
}

impl FreeSelectIndex {
    pub fn from_free_bitset(free_bits: BitSet) -> Self {
        assert!(free_bits.len() <= u32::MAX as usize);
        let num_words = free_bits.words().len();
        let mut word_prefix = Vec::with_capacity(num_words + 1);
        word_prefix.push(0u32);

        let mut total_free: usize = 0;
        let mut samples = Vec::with_capacity((free_bits.len() / 64) + 2);

        for (w, &word) in free_bits.words().iter().enumerate() {
            let c = word.count_ones() as usize;
            let next_total = total_free + c;
            while samples.len() * 64 < next_total {
                samples.push(w as u32);
            }
            total_free = next_total;
            word_prefix.push(total_free as u32);
        }
        // Centinela final para acotar siempre `samples[sample_idx + 1]`.
        samples.push(num_words.saturating_sub(1) as u32);

        Self {
            free_bits,
            word_prefix,
            samples,
            total_free,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.free_bits.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.free_bits.is_empty()
    }

    #[inline]
    pub fn total_free(&self) -> usize {
        self.total_free
    }

    #[inline]
    pub fn is_free(&self, idx: usize) -> bool {
        self.free_bits.get(idx)
    }

    /// Devuelve cuántos índices libres existen estrictamente antes de `idx` (en O(1)).
    #[inline]
    pub fn rank(&self, idx: usize) -> usize {
        let idx = idx.min(self.free_bits.len());
        let w = idx >> 6;
        let rem = idx & 63;
        let mut total = self.word_prefix[w] as usize;
        if rem != 0 {
            let mask = (1u64 << rem) - 1;
            total += (self.free_bits.words()[w] & mask).count_ones() as usize;
        }
        total
    }

    /// Devuelve el índice real (`0..len`) del `k`-ésimo elemento libre (`0 <= k < total_free`).
    #[inline]
    pub fn select(&self, k: usize) -> usize {
        debug_assert!(k < self.total_free);
        let sample_idx = k >> 6;
        let mut w = self.samples[sample_idx] as usize;
        let limit_w = self.samples[sample_idx + 1] as usize;

        if limit_w.saturating_sub(w) <= 8 {
            while (self.word_prefix[w + 1] as usize) <= k {
                w += 1;
            }
        } else {
            let mut lo = w;
            let mut hi = limit_w;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if (self.word_prefix[mid + 1] as usize) <= k {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            w = lo;
        }

        let mut m = self.free_bits.words()[w];
        let mut rem = k - (self.word_prefix[w] as usize);
        while rem > 0 {
            m &= m - 1;
            rem -= 1;
        }
        (w << 6) + (m.trailing_zeros() as usize)
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.free_bits.memory_bytes()
            + self.word_prefix.len() * std::mem::size_of::<u32>()
            + self.samples.len() * std::mem::size_of::<u32>()
    }
}

/// Contadores empaquetados en nibbles de 4 bits (2 por byte, rango 0..=14).
/// Los valores >= 15 desbordan de forma exacta a un `HashMap<u32, u16>`.
/// Ahorra un 75 % de RAM respecto a `Vec<i16>`.
#[derive(Clone, Debug)]
pub struct NibbleCounters {
    bytes: Vec<u8>,
    len: usize,
    overflow: HashMap<u32, u16>,
}

impl NibbleCounters {
    pub fn new(len: usize) -> Self {
        assert!(len <= u32::MAX as usize);
        Self {
            bytes: vec![0u8; len.div_ceil(2)],
            len,
            overflow: HashMap::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn raw_get(&self, idx: usize) -> u8 {
        let b = self.bytes[idx >> 1];
        if (idx & 1) == 0 {
            b & 0x0F
        } else {
            b >> 4
        }
    }

    #[inline]
    fn raw_set(&mut self, idx: usize, val: u8) {
        let byte = &mut self.bytes[idx >> 1];
        if (idx & 1) == 0 {
            *byte = (*byte & 0xF0) | (val & 0x0F);
        } else {
            *byte = (*byte & 0x0F) | ((val & 0x0F) << 4);
        }
    }

    #[inline]
    pub fn get(&self, idx: usize) -> u16 {
        debug_assert!(idx < self.len);
        let n = self.raw_get(idx);
        if n < 15 {
            n as u16
        } else {
            self.overflow.get(&(idx as u32)).copied().unwrap_or(15)
        }
    }

    /// Incrementa en 1 y devuelve el valor **anterior** (útil para calcular deltas exactos en O(1)).
    #[inline]
    pub fn inc(&mut self, idx: usize) -> u16 {
        debug_assert!(idx < self.len);
        let n = self.raw_get(idx);
        if n < 14 {
            self.raw_set(idx, n + 1);
            n as u16
        } else if n == 14 {
            self.raw_set(idx, 15);
            self.overflow.insert(idx as u32, 15);
            14
        } else {
            let entry = self.overflow.entry(idx as u32).or_insert(15);
            let old = *entry;
            *entry = old
                .checked_add(1)
                .expect("Desbordamiento de contador u16 en NibbleCounters");
            old
        }
    }

    /// Decrementa en 1 y devuelve el valor **anterior**.
    #[inline]
    pub fn dec(&mut self, idx: usize) -> u16 {
        debug_assert!(idx < self.len);
        let n = self.raw_get(idx);
        if n < 15 {
            debug_assert!(n > 0, "Decremento por debajo de 0 en NibbleCounters");
            self.raw_set(idx, n - 1);
            n as u16
        } else {
            let key = idx as u32;
            let old = *self
                .overflow
                .get(&key)
                .expect("Invariante rota en overflow de NibbleCounters");
            if old <= 15 {
                self.overflow.remove(&key);
                self.raw_set(idx, 14);
            } else {
                self.overflow.insert(key, old - 1);
            }
            old
        }
    }

    pub fn clear(&mut self) {
        self.bytes.fill(0);
        self.overflow.clear();
    }

    #[inline]
    pub fn overflow_len(&self) -> usize {
        self.overflow.len()
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.bytes.len() + self.overflow.capacity() * 16
    }
}

/// Vector compacto de penalizaciones GLS en punto fijo `u16` con escala `1/16` (paso `0.0625`).
#[derive(Clone, Debug)]
pub struct CompactGls {
    data: Vec<u16>,
}

impl CompactGls {
    pub const SCALE: f64 = 16.0;

    pub fn new(len: usize) -> Self {
        Self {
            data: vec![0u16; len],
        }
    }

    #[inline]
    pub fn get_raw(&self, idx: usize) -> u16 {
        self.data[idx]
    }

    #[inline]
    pub fn get(&self, idx: usize) -> f64 {
        (self.data[idx] as f64) / Self::SCALE
    }

    /// Suma `1.0` unidad (16 pasos de `0.0625`) con saturación.
    #[inline]
    pub fn add_unit(&mut self, idx: usize) {
        self.data[idx] = self.data[idx].saturating_add(16);
    }

    /// Suma `steps` unidades de `1/16` con saturación.
    #[inline]
    pub fn add_steps(&mut self, idx: usize, steps: u16) {
        self.data[idx] = self.data[idx].saturating_add(steps);
    }

    pub fn evaporate(&mut self, factor: f64) {
        for v in &mut self.data {
            if *v > 0 {
                *v = ((*v as f64) * factor).round().max(0.0) as u16;
            }
        }
    }

    pub fn clear(&mut self) {
        self.data.fill(0);
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<u16>()
    }
}
