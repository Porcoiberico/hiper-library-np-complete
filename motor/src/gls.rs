use std::collections::HashMap;

/// Memoria dispersa de penalizaciones para Guided Local Search (GLS).
#[derive(Default)]
pub struct GlsMemory {
    penalties: HashMap<u64, f64>,
}

impl GlsMemory {
    pub fn new() -> Self {
        Self {
            penalties: HashMap::new(),
        }
    }

    #[inline]
    pub fn get(&self, feature: u64) -> f64 {
        self.penalties.get(&feature).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn add(&mut self, feature: u64, amount: f64) {
        let entry = self.penalties.entry(feature).or_insert(0.0);
        *entry += amount;
    }

    /// Multiplica todas las penalizaciones por `factor` (p. ej. `0.75`) y limpia las residuales.
    pub fn evaporate(&mut self, factor: f64) {
        self.penalties.retain(|_, val| {
            *val *= factor;
            *val > 1e-3
        });
    }

    pub fn clear(&mut self) {
        self.penalties.clear();
    }

    pub fn len(&self) -> usize {
        self.penalties.len()
    }

    pub fn is_empty(&self) -> bool {
        self.penalties.is_empty()
    }
}
