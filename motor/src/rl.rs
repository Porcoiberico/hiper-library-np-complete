use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;

use crate::rng::FastRng;

pub const NUM_STATES: usize = 27;
pub const NUM_ACTIONS: usize = 5;

/// Codifica `(coste, estancamiento, rigidez)` en un índice discreto `0..27`.
#[inline]
pub fn encode_state(cost: i64, stagnation_steps: u64, rigidity: f64) -> usize {
    let cost_bin = if cost > 20 {
        2
    } else if cost >= 6 {
        1
    } else {
        0
    };
    let stag_bin = if stagnation_steps > 45 {
        2
    } else if stagnation_steps >= 13 {
        1
    } else {
        0
    };
    let rig_bin = if rigidity > 0.88 {
        2
    } else if rigidity >= 0.55 {
        1
    } else {
        0
    };
    cost_bin * 9 + stag_bin * 3 + rig_bin
}

struct GlobalQData {
    q: [[f64; NUM_ACTIONS]; NUM_STATES],
    visits: [[u64; NUM_ACTIONS]; NUM_STATES],
    ema_rate: [f64; NUM_STATES],
    ema_samples: [u64; NUM_STATES],
}

/// Tabla Q compartida entre hilos (sincronización ponderada, `ema_rate` global y persistencia CSV).
pub struct SharedQTable {
    inner: Mutex<GlobalQData>,
}

impl Default for SharedQTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedQTable {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(GlobalQData {
                q: [[0.0; NUM_ACTIONS]; NUM_STATES],
                visits: [[0; NUM_ACTIONS]; NUM_STATES],
                ema_rate: [0.0; NUM_STATES],
                ema_samples: [0; NUM_STATES],
            }),
        }
    }

    fn merge_locked(
        guard: &mut GlobalQData,
        local_q: &mut [[f64; NUM_ACTIONS]; NUM_STATES],
        local_visits: &mut [[u64; NUM_ACTIONS]; NUM_STATES],
        unsynced_visits: &mut [[u64; NUM_ACTIONS]; NUM_STATES],
        local_ema: &mut [f64; NUM_STATES],
        local_ema_init: &mut [bool; NUM_STATES],
        unsynced_ema: &mut [u64; NUM_STATES],
    ) {
        for s in 0..NUM_STATES {
            for a in 0..NUM_ACTIONS {
                let new_v = unsynced_visits[s][a];
                if new_v > 0 {
                    let old_v = guard.visits[s][a];
                    // Limita el peso efectivo histórico para que Q siga adaptándose tras muchas visitas.
                    let eff_old = old_v.min(2048) as f64;
                    let f_new = new_v as f64;
                    guard.q[s][a] =
                        (guard.q[s][a] * eff_old + local_q[s][a] * f_new) / (eff_old + f_new);
                    guard.visits[s][a] = old_v.saturating_add(new_v);
                    unsynced_visits[s][a] = 0;
                }
                local_q[s][a] = guard.q[s][a];
                local_visits[s][a] = guard.visits[s][a];
            }

            let new_e = unsynced_ema[s];
            if new_e > 0 {
                let old_e = guard.ema_samples[s];
                let eff_old = old_e.min(256) as f64;
                let f_new = new_e as f64;
                guard.ema_rate[s] =
                    (guard.ema_rate[s] * eff_old + local_ema[s] * f_new) / (eff_old + f_new);
                guard.ema_samples[s] = old_e.saturating_add(new_e);
                unsynced_ema[s] = 0;
            }
            if guard.ema_samples[s] > 0 {
                local_ema[s] = guard.ema_rate[s];
                local_ema_init[s] = true;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sync(
        &self,
        local_q: &mut [[f64; NUM_ACTIONS]; NUM_STATES],
        local_visits: &mut [[u64; NUM_ACTIONS]; NUM_STATES],
        unsynced_visits: &mut [[u64; NUM_ACTIONS]; NUM_STATES],
        local_ema: &mut [f64; NUM_STATES],
        local_ema_init: &mut [bool; NUM_STATES],
        unsynced_ema: &mut [u64; NUM_STATES],
    ) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::merge_locked(
            &mut guard,
            local_q,
            local_visits,
            unsynced_visits,
            local_ema,
            local_ema_init,
            unsynced_ema,
        );
    }

    /// Intento de sincronización no bloqueante (`try_lock`) para evitar contención en el bucle crítico.
    #[allow(clippy::too_many_arguments)]
    pub fn try_sync(
        &self,
        local_q: &mut [[f64; NUM_ACTIONS]; NUM_STATES],
        local_visits: &mut [[u64; NUM_ACTIONS]; NUM_STATES],
        unsynced_visits: &mut [[u64; NUM_ACTIONS]; NUM_STATES],
        local_ema: &mut [f64; NUM_STATES],
        local_ema_init: &mut [bool; NUM_STATES],
        unsynced_ema: &mut [u64; NUM_STATES],
    ) -> bool {
        let Ok(mut guard) = self.inner.try_lock() else {
            return false;
        };
        Self::merge_locked(
            &mut guard,
            local_q,
            local_visits,
            unsynced_visits,
            local_ema,
            local_ema_init,
            unsynced_ema,
        );
        true
    }

    pub fn snapshot(&self) -> ([[f64; NUM_ACTIONS]; NUM_STATES], [[u64; NUM_ACTIONS]; NUM_STATES]) {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (guard.q, guard.visits)
    }

    pub fn total_decisions(&self) -> u64 {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut sum = 0u64;
        for row in &guard.visits {
            for &v in row {
                sum = sum.saturating_add(v);
            }
        }
        sum
    }

    /// Guarda la tabla Q global (incluyendo `ema_rate` por estado) en CSV.
    pub fn save_csv(&self, path: &Path) -> io::Result<()> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        writeln!(w, "state,action,q,visits,ema_rate,ema_samples")?;
        for s in 0..NUM_STATES {
            for a in 0..NUM_ACTIONS {
                writeln!(
                    w,
                    "{},{},{:.10},{},{:.10},{}",
                    s, a, guard.q[s][a], guard.visits[s][a], guard.ema_rate[s], guard.ema_samples[s]
                )?;
            }
        }
        w.flush()
    }

    /// Carga una tabla Q desde CSV (compatible con formato antiguo de 4 columnas y nuevo de 6).
    pub fn load_csv(&self, path: &Path) -> io::Result<()> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut q = [[0.0; NUM_ACTIONS]; NUM_STATES];
        let mut visits = [[0u64; NUM_ACTIONS]; NUM_STATES];
        let mut ema_rate = [0.0; NUM_STATES];
        let mut ema_samples = [0u64; NUM_STATES];

        for (line_idx, line) in reader.lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() || (line_idx == 0 && trimmed.starts_with("state")) {
                continue;
            }
            let parts: Vec<&str> = trimmed.split(',').collect();
            if parts.len() != 4 && parts.len() != 6 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Línea CSV inválida ({}): {}", line_idx + 1, trimmed),
                ));
            }
            let s: usize = parts[0]
                .parse()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Estado inválido"))?;
            let a: usize = parts[1]
                .parse()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Acción inválida"))?;
            let qv: f64 = parts[2]
                .parse()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Valor Q inválido"))?;
            let v: u64 = parts[3]
                .parse()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Visitas inválidas"))?;
            if s >= NUM_STATES || a >= NUM_ACTIONS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Índice fuera de rango en tabla Q",
                ));
            }
            q[s][a] = qv;
            visits[s][a] = v;

            if parts.len() == 6 {
                let er: f64 = parts[4].parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "ema_rate inválido")
                })?;
                let es: u64 = parts[5].parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "ema_samples inválido")
                })?;
                ema_rate[s] = er;
                ema_samples[s] = es;
            }
        }

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.q = q;
        guard.visits = visits;
        guard.ema_rate = ema_rate;
        guard.ema_samples = ema_samples;
        Ok(())
    }
}

/// Agente Q-Learning + UCB1 local a cada hilo (sin bloqueos durante el macro-bloque).
pub struct LocalAgent {
    q: [[f64; NUM_ACTIONS]; NUM_STATES],
    visits: [[u64; NUM_ACTIONS]; NUM_STATES],
    unsynced_visits: [[u64; NUM_ACTIONS]; NUM_STATES],
    state_visits: [u64; NUM_STATES],
    ema_rate: [f64; NUM_STATES],
    ema_initialized: [bool; NUM_STATES],
    unsynced_ema: [u64; NUM_STATES],
    synced_once: bool,
    pub alpha: f64,
    pub gamma: f64,
    pub ucb_c: f64,
    pub epsilon: f64,
    pub ema_beta: f64,
}

impl Default for LocalAgent {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalAgent {
    pub fn new() -> Self {
        Self {
            q: [[0.0; NUM_ACTIONS]; NUM_STATES],
            visits: [[0; NUM_ACTIONS]; NUM_STATES],
            unsynced_visits: [[0; NUM_ACTIONS]; NUM_STATES],
            state_visits: [0; NUM_STATES],
            ema_rate: [0.0; NUM_STATES],
            ema_initialized: [false; NUM_STATES],
            unsynced_ema: [0; NUM_STATES],
            synced_once: false,
            alpha: 0.15,
            gamma: 0.85,
            ucb_c: 0.35,
            epsilon: 0.03,
            ema_beta: 0.20,
        }
    }

    #[inline]
    pub fn has_synced(&self) -> bool {
        self.synced_once
    }

    /// Selecciona una acción sin sesgo de orden (acciones no visitadas al azar + suelo epsilon-greedy).
    pub fn select_action(&self, state: usize, rng: &mut FastRng) -> usize {
        let mut unvisited = [0usize; NUM_ACTIONS];
        let mut count = 0usize;
        for a in 0..NUM_ACTIONS {
            if self.visits[state][a] == 0 {
                unvisited[count] = a;
                count += 1;
            }
        }
        if count > 0 {
            return unvisited[rng.next_usize(count)];
        }

        if self.epsilon > 0.0 && rng.next_f64() < self.epsilon {
            return rng.next_usize(NUM_ACTIONS);
        }

        let ln_total = (self.state_visits[state].max(1) as f64).ln();
        let start = rng.next_usize(NUM_ACTIONS);
        let mut best_a = start;
        let mut best_score = f64::NEG_INFINITY;

        for off in 0..NUM_ACTIONS {
            let a = (start + off) % NUM_ACTIONS;
            let bonus = self.ucb_c * (ln_total / (self.visits[state][a] as f64)).sqrt();
            let score = self.q[state][a] + bonus;
            if score > best_score {
                best_score = score;
                best_a = a;
            }
        }
        best_a
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        state: usize,
        action: usize,
        next_state: usize,
        delta_cost: i64,
        delta_record: i64,
        dt_ms: f64,
        solved: bool,
    ) {
        let target = if solved {
            1.0
        } else {
            let weighted = (delta_cost as f64) + 2.0 * (delta_record as f64);
            let rate = weighted / dt_ms.max(0.05);
            let reward = if !self.ema_initialized[state] {
                // Evita premiar falsamente la primera acción observada cuando no hay línea base.
                self.ema_rate[state] = rate;
                self.ema_initialized[state] = true;
                self.unsynced_ema[state] += 1;
                0.0
            } else {
                let baseline = self.ema_rate[state];
                let advantage = rate - baseline;
                self.ema_rate[state] = (1.0 - self.ema_beta) * baseline + self.ema_beta * rate;
                self.unsynced_ema[state] += 1;
                advantage.tanh()
            };

            let max_next_q = self.q[next_state]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            reward + self.gamma * max_next_q
        };

        self.q[state][action] += self.alpha * (target - self.q[state][action]);
        self.visits[state][action] += 1;
        self.unsynced_visits[state][action] += 1;
        self.state_visits[state] += 1;
    }

    pub fn sync_with(&mut self, shared: &SharedQTable) {
        shared.sync(
            &mut self.q,
            &mut self.visits,
            &mut self.unsynced_visits,
            &mut self.ema_rate,
            &mut self.ema_initialized,
            &mut self.unsynced_ema,
        );
        for s in 0..NUM_STATES {
            self.state_visits[s] = self.visits[s].iter().sum();
        }
        self.synced_once = true;
    }

    pub fn try_sync_with(&mut self, shared: &SharedQTable) -> bool {
        let ok = shared.try_sync(
            &mut self.q,
            &mut self.visits,
            &mut self.unsynced_visits,
            &mut self.ema_rate,
            &mut self.ema_initialized,
            &mut self.unsynced_ema,
        );
        if ok {
            for s in 0..NUM_STATES {
                self.state_visits[s] = self.visits[s].iter().sum();
            }
            self.synced_once = true;
        }
        ok
    }
}
