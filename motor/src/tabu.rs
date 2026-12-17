use crate::rng::FastRng;

/// Tabla tabú O(1) mapeada por máscara de bits y marcas de iteración.
/// Al ser de tamaño fijo, no reserva memoria dentro del bucle crítico.
pub struct TabuMemory {
    expires_at: Vec<u64>,
    mask: usize,
    base_tenure: u64,
}

impl TabuMemory {
    /// La capacidad se redondea a potencia de 2; la tenencia escala con `log2(free_size)`.
    pub fn new(capacity_hint: usize, free_size: usize) -> Self {
        let cap = capacity_hint.max(64).next_power_of_two();
        let base_tenure = if free_size <= 2 {
            1
        } else {
            ((free_size as f64).log2().ceil() as u64).max(1)
        };
        Self {
            expires_at: vec![0; cap],
            mask: cap - 1,
            base_tenure,
        }
    }

    #[inline]
    fn slot(&self, key: u64) -> usize {
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h ^ (h >> 32)) as usize) & self.mask
    }

    #[inline]
    pub fn is_tabu(&self, key: u64, current_step: u64) -> bool {
        self.expires_at[self.slot(key)] > current_step
    }

    /// Bloquea `key` durante `base_tenure * factor` pasos más un jitter aleatorio.
    #[inline]
    pub fn forbid(&mut self, key: u64, current_step: u64, factor: f64, rng: &mut FastRng) {
        let scaled = ((self.base_tenure as f64) * factor).round().max(1.0) as u64;
        let jitter_range = (scaled / 4).max(1);
        let jitter = rng.next_u64_inclusive(jitter_range);
        let idx = self.slot(key);
        self.expires_at[idx] = current_step.saturating_add(scaled).saturating_add(jitter);
    }

    pub fn clear(&mut self) {
        self.expires_at.fill(0);
    }
}
