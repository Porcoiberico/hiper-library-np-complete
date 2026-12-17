use std::sync::atomic::{AtomicBool, Ordering};

use crate::gls::GlsMemory;
use crate::rng::FastRng;

/// Contrato genérico para cualquier problema de optimización / CSP.
/// Pensado para despacho estático (`<P: Problem>`), evitando `Box<dyn Problem>`.
pub trait Problem {
    /// Estado vivo de un hilo trabajador (solución + caches como contadores y tablas inversas).
    type State: Clone + Send;

    /// Representación pequeña y copiable de un movimiento (p. ej. índices de intercambio).
    type Move: Copy;

    /// Tamaño efectivo del subespacio libre (p. ej. `L = N - K`).
    fn free_size(&self) -> usize;

    /// Rigidez estructural en `[0.0, 1.0]` (p. ej. `K / N`).
    fn rigidity(&self) -> f64 {
        0.0
    }

    /// Construye el estado inicial de un hilo trabajador.
    fn init_state(&self, rng: &mut FastRng) -> Self::State;

    /// Variante cooperativa de `init_state` que aborta si `stop_flag` ya se activó.
    fn init_state_cancellable(
        &self,
        rng: &mut FastRng,
        stop_flag: &AtomicBool,
    ) -> Option<Self::State> {
        if stop_flag.load(Ordering::Relaxed) {
            return None;
        }
        Some(self.init_state(rng))
    }

    /// Coste actual exacto (`0` = óptimo / sin conflictos).
    fn cost(&self, state: &Self::State) -> i64;

    /// Variación exacta de coste (delta) en O(1) al aplicar `mov` (`< 0` mejora).
    fn eval_delta(&self, state: &Self::State, mov: Self::Move) -> i64;

    /// Aplica `mov` in-place actualizando también cualquier cache auxiliar de `state`.
    fn apply_move(&self, state: &mut Self::State, mov: Self::Move);

    /// Propone un único movimiento candidato (dirigido con prob. `directed_prob` o aleatorio).
    fn propose_move(
        &self,
        state: &Self::State,
        directed_prob: f64,
        rng: &mut FastRng,
    ) -> Option<Self::Move>;

    /// Clave opcional para marcar o consultar la tabla tabú O(1).
    #[inline]
    fn tabu_key(&self, _state: &Self::State, _mov: Self::Move) -> Option<u64> {
        None
    }

    /// Contribución de penalización GLS al evaluar `mov` (antes de multiplicar por `lambda_pen`).
    #[inline]
    fn gls_delta(&self, _state: &Self::State, _mov: Self::Move, _gls: &GlsMemory) -> f64 {
        0.0
    }

    /// Incrementa penalizaciones GLS sobre los rasgos conflictivos cuando hay estancamiento.
    #[inline]
    fn penalize_stagnation(&self, _state: &Self::State, _gls: &mut GlsMemory, _rng: &mut FastRng) {}

    /// Movimiento compuesto opcional (p. ej. ciclo 3-Swap / VNS).
    /// Debe devolver `Some(delta)` únicamente si ya modificó `state`.
    #[inline]
    fn try_compound_move(&self, _state: &mut Self::State, _rng: &mut FastRng) -> Option<i64> {
        None
    }

    /// Auditoría final independiente de la solución obtenida.
    fn verify(&self, state: &Self::State) -> bool {
        self.cost(state) == 0
    }
}

/// Extensión opcional para búsqueda poblacional memética (cruce, mutación y reinicios).
pub trait MemeticProblem: Problem {
    /// Representación compacta compartida en la población (p. ej. permutación `Vec<u32>`).
    type Genome: Clone + Send + Sync;

    /// Genera un genoma inicial (p. ej. Greedy Min-Conflicts O(N)).
    fn init_genome(&self, rng: &mut FastRng) -> Self::Genome;

    /// Variante cooperativa de `init_genome` que aborta si `stop_flag` ya se activó.
    fn init_genome_cancellable(
        &self,
        rng: &mut FastRng,
        stop_flag: &AtomicBool,
    ) -> Option<Self::Genome> {
        if stop_flag.load(Ordering::Relaxed) {
            return None;
        }
        Some(self.init_genome(rng))
    }

    /// Operador de cruce (p. ej. Cycle Crossover, CX) que respeta restricciones rígidas.
    fn crossover(
        &self,
        parent_a: &Self::Genome,
        parent_b: &Self::Genome,
        rng: &mut FastRng,
    ) -> Self::Genome;

    /// Mutación opcional aplicada antes de la reparación local.
    #[inline]
    fn mutate(&self, _genome: &mut Self::Genome, _rng: &mut FastRng) {}

    /// Construye el estado completo de trabajo (con caches O(1)) a partir de un genoma compacto.
    fn state_from_genome(&self, genome: &Self::Genome) -> Self::State;

    /// Variante cooperativa de `state_from_genome` que aborta si `stop_flag` ya se activó.
    fn state_from_genome_cancellable(
        &self,
        genome: &Self::Genome,
        stop_flag: &AtomicBool,
    ) -> Option<Self::State> {
        if stop_flag.load(Ordering::Relaxed) {
            return None;
        }
        Some(self.state_from_genome(genome))
    }

    /// Extrae el genoma compacto de un estado reparado para publicarlo en la población.
    fn genome_from_state(&self, state: &Self::State) -> Self::Genome;
}
