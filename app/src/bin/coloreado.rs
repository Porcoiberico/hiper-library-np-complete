use std::collections::HashSet;
use std::env;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use motor::{
    available_ram_bytes, mcnemar_test, plan_resources, run_memetic_async_with_q,
    run_memetic_sync_with_q, run_parallel_with_q, summarize, EngineConfig, FastRng, GlsMemory,
    MemeticConfig, MemeticProblem, Problem, SearchProfile, SharedQTable, NUM_ACTIONS, NUM_STATES,
};

struct GraphColoring {
    n: usize,
    k: usize,
    num_edges: usize,
    adj: Vec<Vec<u32>>,
    is_fixed: Vec<bool>,
    fixed_color: Vec<u32>,
    free_nodes: Vec<u32>,
    preproc_elapsed: Duration,
}

#[derive(Clone)]
struct GraphColorState {
    colors: Vec<u32>,
    /// Matriz aplanada `n * k`: cuántos vecinos de `u` tienen color `c`.
    adj_color_counts: Vec<u32>,
    cost: i64,
    conf_list: Vec<u32>,
    pos_in_conf: Vec<u32>,
}

#[inline]
fn edge_key(u: usize, v: usize) -> u64 {
    let (a, b) = if u < v { (u, v) } else { (v, u) };
    ((a as u64) << 32) | (b as u64)
}

impl GraphColoring {
    /// Genera un grafo simple `k`-coloreable (coloración plantada) con grado medio aproximado `avg_deg`.
    /// Una fracción `fixed_ratio` de los vértices se fija a su color plantado para probar rigidez.
    fn generate_planted(
        n: usize,
        k: usize,
        avg_deg: f64,
        fixed_ratio: f64,
        seed: u64,
    ) -> Result<Self, String> {
        if n < 2 || n > (u32::MAX as usize) {
            return Err(format!("N debe estar en [2, {}] (recibido {})", u32::MAX, n));
        }
        if k < 2 || k > (u32::MAX as usize) {
            return Err(format!("K (colores) debe estar en [2, {}] (recibido {})", u32::MAX, k));
        }
        if !avg_deg.is_finite() || avg_deg < 0.0 {
            return Err(format!("--avg-deg debe ser >= 0 (recibido {})", avg_deg));
        }
        if !fixed_ratio.is_finite() || !(0.0..=1.0).contains(&fixed_ratio) {
            return Err(format!(
                "--fixed-ratio debe estar en [0.0, 1.0] (recibido {})",
                fixed_ratio
            ));
        }
        let counts_len = n
            .checked_mul(k)
            .ok_or_else(|| "El producto N * K desborda usize".to_string())?;
        if counts_len > 64 * 1024 * 1024 {
            return Err(format!(
                "La tabla adj_color_counts (N*K = {}) es demasiado grande para este prototipo",
                counts_len
            ));
        }

        let t0 = Instant::now();
        let mut rng = FastRng::new(seed);

        // Coloración plantada balanceada para garantizar que siempre existe coste 0.
        let mut plant: Vec<u32> = (0..n).map(|i| (i % k) as u32).collect();
        for i in (1..n).rev() {
            let j = rng.next_usize(i + 1);
            plant.swap(i, j);
        }

        let mut class_sizes = vec![0usize; k];
        for &c in &plant {
            class_sizes[c as usize] += 1;
        }
        let mut sum_sq: u128 = 0;
        for &sz in &class_sizes {
            sum_sq += (sz as u128) * (sz as u128);
        }
        let n128 = n as u128;
        let max_edges = ((n128 * n128 - sum_sq) / 2) as usize;
        let target_edges = (((n as f64) * avg_deg / 2.0).round() as usize).min(max_edges);

        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut num_edges = 0usize;

        if target_edges > max_edges / 2 && n <= 2_000 {
            let mut candidates = Vec::with_capacity(max_edges);
            for u in 0..n {
                for v in (u + 1)..n {
                    if plant[u] != plant[v] {
                        candidates.push((u as u32, v as u32));
                    }
                }
            }
            for i in (1..candidates.len()).rev() {
                let j = rng.next_usize(i + 1);
                candidates.swap(i, j);
            }
            for &(u_u32, v_u32) in candidates.iter().take(target_edges) {
                adj[u_u32 as usize].push(v_u32);
                adj[v_u32 as usize].push(u_u32);
                num_edges += 1;
            }
        } else {
            let mut seen = HashSet::with_capacity(target_edges.saturating_mul(2).max(16));
            let max_tries = target_edges.saturating_mul(20).max(1_000);
            let mut tries = 0usize;
            while num_edges < target_edges && tries < max_tries {
                tries += 1;
                let u = rng.next_usize(n);
                let v = rng.next_usize(n);
                if u == v || plant[u] == plant[v] {
                    continue;
                }
                let key = edge_key(u, v);
                if seen.insert(key) {
                    adj[u].push(v as u32);
                    adj[v].push(u as u32);
                    num_edges += 1;
                }
            }
            if num_edges < target_edges {
                eprintln!(
                    "Aviso: solo se generaron {}/{} aristas válidas tras {} intentos",
                    num_edges, target_edges, tries
                );
            }
        }

        // Selección aleatoria de vértices prefijados.
        let fixed_target = ((n as f64) * fixed_ratio).round() as usize;
        let mut order: Vec<u32> = (0..n as u32).collect();
        for i in (1..n).rev() {
            let j = rng.next_usize(i + 1);
            order.swap(i, j);
        }

        let mut is_fixed = vec![false; n];
        let mut fixed_color = vec![0u32; n];
        for &u_u32 in order.iter().take(fixed_target.min(n)) {
            let u = u_u32 as usize;
            is_fixed[u] = true;
            fixed_color[u] = plant[u];
        }

        let mut free_nodes = Vec::with_capacity(n.saturating_sub(fixed_target));
        for u in 0..n {
            if !is_fixed[u] {
                free_nodes.push(u as u32);
            }
        }

        Ok(Self {
            n,
            k,
            num_edges,
            adj,
            is_fixed,
            fixed_color,
            free_nodes,
            preproc_elapsed: t0.elapsed(),
        })
    }

    fn shared_memory_bytes(&self) -> usize {
        self.adj.len() * std::mem::size_of::<Vec<u32>>()
            + self.num_edges * 2 * std::mem::size_of::<u32>()
            + self.is_fixed.len() * std::mem::size_of::<bool>()
            + self.fixed_color.len() * std::mem::size_of::<u32>()
            + self.free_nodes.len() * std::mem::size_of::<u32>()
    }

    fn recalculate_cost(&self, state: &GraphColorState) -> i64 {
        let mut conflicts = 0i64;
        for u in 0..self.n {
            let cu = state.colors[u];
            for &w_u32 in &self.adj[u] {
                let w = w_u32 as usize;
                if u < w && cu == state.colors[w] {
                    conflicts += 1;
                }
            }
        }
        conflicts
    }

    #[inline]
    fn is_conflicted(&self, state: &GraphColorState, u: usize) -> bool {
        if self.is_fixed[u] {
            return false;
        }
        let cu = state.colors[u] as usize;
        state.adj_color_counts[u * self.k + cu] > 0
    }

    #[inline]
    fn set_conf(&self, state: &mut GraphColorState, u: usize) {
        let conflicted = self.is_conflicted(state, u);
        let pos = state.pos_in_conf[u];
        if conflicted {
            if pos == u32::MAX {
                state.pos_in_conf[u] = state.conf_list.len() as u32;
                state.conf_list.push(u as u32);
            }
        } else if pos != u32::MAX {
            let p = pos as usize;
            if let Some(last) = state.conf_list.pop() {
                if p < state.conf_list.len() {
                    state.conf_list[p] = last;
                    state.pos_in_conf[last as usize] = p as u32;
                }
            }
            state.pos_in_conf[u] = u32::MAX;
        }
    }

    fn recolor_raw(&self, state: &mut GraphColorState, u: usize, new_c: usize) -> i64 {
        let old_c = state.colors[u] as usize;
        if old_c == new_c {
            return 0;
        }
        let base = u * self.k;
        let delta = (state.adj_color_counts[base + new_c] as i64)
            - (state.adj_color_counts[base + old_c] as i64);
        state.colors[u] = new_c as u32;
        state.cost += delta;

        for &w_u32 in &self.adj[u] {
            let w_base = (w_u32 as usize) * self.k;
            state.adj_color_counts[w_base + old_c] -= 1;
            state.adj_color_counts[w_base + new_c] += 1;
        }
        delta
    }
}

impl Problem for GraphColoring {
    type State = GraphColorState;
    /// `(vertex_id, new_color)`
    type Move = (u32, u32);

    fn free_size(&self) -> usize {
        self.free_nodes.len()
    }

    fn rigidity(&self) -> f64 {
        ((self.n - self.free_nodes.len()) as f64) / (self.n as f64)
    }

    fn init_state(&self, rng: &mut FastRng) -> Self::State {
        let genome = self.init_genome(rng);
        self.state_from_genome(&genome)
    }

    fn init_state_cancellable(
        &self,
        rng: &mut FastRng,
        stop_flag: &AtomicBool,
    ) -> Option<Self::State> {
        let genome = self.init_genome_cancellable(rng, stop_flag)?;
        self.state_from_genome_cancellable(&genome, stop_flag)
    }

    #[inline]
    fn cost(&self, state: &Self::State) -> i64 {
        state.cost
    }

    #[inline]
    fn eval_delta(&self, state: &Self::State, mov: Self::Move) -> i64 {
        let u = mov.0 as usize;
        let new_c = mov.1 as usize;
        if u >= self.n || new_c >= self.k || self.is_fixed[u] {
            return 0;
        }
        let old_c = state.colors[u] as usize;
        if old_c == new_c {
            return 0;
        }
        let base = u * self.k;
        (state.adj_color_counts[base + new_c] as i64)
            - (state.adj_color_counts[base + old_c] as i64)
    }

    fn apply_move(&self, state: &mut Self::State, mov: Self::Move) {
        let u = mov.0 as usize;
        let new_c = mov.1 as usize;
        if u >= self.n || new_c >= self.k || self.is_fixed[u] {
            return;
        }
        if state.colors[u] as usize == new_c {
            return;
        }
        let _ = self.recolor_raw(state, u, new_c);
        self.set_conf(state, u);
        for &w_u32 in &self.adj[u] {
            let w = w_u32 as usize;
            if !self.is_fixed[w] {
                self.set_conf(state, w);
            }
        }
    }

    fn propose_move(
        &self,
        state: &Self::State,
        directed_prob: f64,
        rng: &mut FastRng,
    ) -> Option<Self::Move> {
        if self.free_nodes.is_empty() || self.k < 2 {
            return None;
        }

        let u = if !state.conf_list.is_empty() {
            state.conf_list[rng.next_usize(state.conf_list.len())] as usize
        } else {
            self.free_nodes[rng.next_usize(self.free_nodes.len())] as usize
        };
        let old_c = state.colors[u] as usize;

        if rng.next_f64() < directed_prob {
            let base = u * self.k;
            let mut best_c = 0usize;
            let mut best_hits = u32::MAX;
            let mut ties = 0usize;

            if self.k <= 32 {
                for c in 0..self.k {
                    if c == old_c {
                        continue;
                    }
                    let hits = state.adj_color_counts[base + c];
                    if hits < best_hits {
                        best_hits = hits;
                        best_c = c;
                        ties = 1;
                    } else if hits == best_hits {
                        ties += 1;
                        if rng.next_usize(ties) == 0 {
                            best_c = c;
                        }
                    }
                }
            } else {
                for _ in 0..32 {
                    let mut c = rng.next_usize(self.k - 1);
                    if c >= old_c {
                        c += 1;
                    }
                    let hits = state.adj_color_counts[base + c];
                    if hits < best_hits {
                        best_hits = hits;
                        best_c = c;
                        ties = 1;
                    } else if hits == best_hits {
                        ties += 1;
                        if rng.next_usize(ties) == 0 {
                            best_c = c;
                        }
                    }
                }
            }
            return Some((u as u32, best_c as u32));
        }

        let mut new_c = rng.next_usize(self.k - 1);
        if new_c >= old_c {
            new_c += 1;
        }
        Some((u as u32, new_c as u32))
    }

    #[inline]
    fn tabu_key(&self, _state: &Self::State, mov: Self::Move) -> Option<u64> {
        Some(((mov.0 as u64) << 32) | (mov.1 as u64))
    }

    #[inline]
    fn gls_delta(&self, state: &Self::State, mov: Self::Move, gls: &GlsMemory) -> f64 {
        let u = mov.0 as usize;
        let new_c = mov.1 as usize;
        if u >= self.n || new_c >= self.k || self.is_fixed[u] {
            return 0.0;
        }
        let old_c = state.colors[u] as usize;
        if old_c == new_c {
            return 0.0;
        }
        let mut delta = 0.0;
        for &w_u32 in &self.adj[u] {
            let w = w_u32 as usize;
            let cw = state.colors[w] as usize;
            if cw == old_c {
                delta -= gls.get(edge_key(u, w));
            } else if cw == new_c {
                delta += gls.get(edge_key(u, w));
            }
        }
        delta
    }

    fn penalize_stagnation(&self, state: &Self::State, gls: &mut GlsMemory, rng: &mut FastRng) {
        if state.conf_list.is_empty() {
            return;
        }
        let samples = state.conf_list.len().min(8);
        for _ in 0..samples {
            let u = state.conf_list[rng.next_usize(state.conf_list.len())] as usize;
            let cu = state.colors[u];
            for &w_u32 in &self.adj[u] {
                let w = w_u32 as usize;
                if state.colors[w] == cu {
                    gls.add(edge_key(u, w), 1.0);
                }
            }
        }
    }

    /// Movimiento compuesto estilo intercambio de Kempe acotado:
    /// mueve un vértice en conflicto `u` a `new_c` y recolorea sus `1..=8` vecinos de color `new_c`
    /// al color antiguo de `u`.
    fn try_compound_move(&self, state: &mut Self::State, rng: &mut FastRng) -> Option<i64> {
        if self.k < 2 || state.conf_list.is_empty() {
            return None;
        }
        let u = state.conf_list[rng.next_usize(state.conf_list.len())] as usize;
        let old_c = state.colors[u] as usize;

        let mut chosen: Option<(usize, Vec<usize>)> = None;
        let tries = (self.k - 1).min(4);
        for _ in 0..tries {
            let mut c = rng.next_usize(self.k - 1);
            if c >= old_c {
                c += 1;
            }
            let count = state.adj_color_counts[u * self.k + c] as usize;
            if (1..=8).contains(&count) {
                let mut nbrs = Vec::with_capacity(count);
                let mut blocked = false;
                for &w_u32 in &self.adj[u] {
                    let w = w_u32 as usize;
                    if state.colors[w] as usize == c {
                        if self.is_fixed[w] {
                            blocked = true;
                            break;
                        }
                        nbrs.push(w);
                    }
                }
                if !blocked && !nbrs.is_empty() {
                    chosen = Some((c, nbrs));
                    break;
                }
            }
        }

        let (new_c, conflict_nbrs) = chosen?;

        let mut total = self.recolor_raw(state, u, new_c);
        for &w in &conflict_nbrs {
            total += self.recolor_raw(state, w, old_c);
        }

        if total < 0 || (total == 0 && rng.next_usize(5) == 0) {
            self.set_conf(state, u);
            for &w_u32 in &self.adj[u] {
                let w = w_u32 as usize;
                if !self.is_fixed[w] {
                    self.set_conf(state, w);
                }
            }
            for &w in &conflict_nbrs {
                self.set_conf(state, w);
                for &z_u32 in &self.adj[w] {
                    let z = z_u32 as usize;
                    if !self.is_fixed[z] {
                        self.set_conf(state, z);
                    }
                }
            }
            Some(total)
        } else {
            for &w in conflict_nbrs.iter().rev() {
                let _ = self.recolor_raw(state, w, new_c);
            }
            let _ = self.recolor_raw(state, u, old_c);
            None
        }
    }

    fn verify(&self, state: &Self::State) -> bool {
        if state.colors.len() != self.n {
            return false;
        }
        for u in 0..self.n {
            let cu = state.colors[u];
            if (cu as usize) >= self.k {
                return false;
            }
            if self.is_fixed[u] && cu != self.fixed_color[u] {
                return false;
            }
        }
        for u in 0..self.n {
            let cu = state.colors[u];
            for &w_u32 in &self.adj[u] {
                let w = w_u32 as usize;
                if u < w && cu == state.colors[w] {
                    return false;
                }
            }
        }
        true
    }
}

impl MemeticProblem for GraphColoring {
    type Genome = Vec<u32>;

    fn init_genome(&self, rng: &mut FastRng) -> Self::Genome {
        // Invariante: AtomicBool local en false nunca provoca cancelación.
        let never_stop = AtomicBool::new(false);
        self.init_genome_cancellable(rng, &never_stop)
            .expect("never_stop nunca es true")
    }

    fn init_genome_cancellable(
        &self,
        rng: &mut FastRng,
        stop_flag: &AtomicBool,
    ) -> Option<Self::Genome> {
        let l = self.free_nodes.len();
        let mut genome = Vec::with_capacity(l);
        for i in 0..l {
            if (i & 1023) == 0 && stop_flag.load(Ordering::Relaxed) {
                return None;
            }
            genome.push(rng.next_usize(self.k) as u32);
        }
        Some(genome)
    }

    /// Cruce uniforme (representación no permutacional).
    fn crossover(
        &self,
        parent_a: &Self::Genome,
        parent_b: &Self::Genome,
        rng: &mut FastRng,
    ) -> Self::Genome {
        let l = parent_a.len();
        let mut child = Vec::with_capacity(l);
        for i in 0..l {
            if rng.next_usize(2) == 0 {
                child.push(parent_a[i]);
            } else {
                child.push(parent_b[i]);
            }
        }
        child
    }

    fn mutate(&self, genome: &mut Self::Genome, rng: &mut FastRng) {
        if genome.is_empty() || self.k < 2 {
            return;
        }
        let idx = rng.next_usize(genome.len());
        let old_c = genome[idx] as usize;
        let mut new_c = rng.next_usize(self.k - 1);
        if new_c >= old_c {
            new_c += 1;
        }
        genome[idx] = new_c as u32;
    }

    fn state_from_genome(&self, genome: &Self::Genome) -> Self::State {
        // Invariante: AtomicBool local en false nunca provoca cancelación.
        let never_stop = AtomicBool::new(false);
        self.state_from_genome_cancellable(genome, &never_stop)
            .expect("never_stop nunca es true")
    }

    fn state_from_genome_cancellable(
        &self,
        genome: &Self::Genome,
        stop_flag: &AtomicBool,
    ) -> Option<Self::State> {
        let mut colors = vec![0u32; self.n];
        for u in 0..self.n {
            if self.is_fixed[u] {
                colors[u] = self.fixed_color[u];
            }
        }
        for (i, &u_u32) in self.free_nodes.iter().enumerate() {
            colors[u_u32 as usize] = genome[i];
        }

        let mut adj_color_counts = vec![0u32; self.n * self.k];
        let mut cost = 0i64;
        for u in 0..self.n {
            if (u & 1023) == 0 && stop_flag.load(Ordering::Relaxed) {
                return None;
            }
            let cu = colors[u];
            let base = u * self.k;
            for &w_u32 in &self.adj[u] {
                let w = w_u32 as usize;
                let cw = colors[w];
                adj_color_counts[base + cw as usize] += 1;
                if u < w && cu == cw {
                    cost += 1;
                }
            }
        }

        let mut conf_list = Vec::new();
        let mut pos_in_conf = vec![u32::MAX; self.n];
        for &u_u32 in &self.free_nodes {
            let u = u_u32 as usize;
            let cu = colors[u] as usize;
            if adj_color_counts[u * self.k + cu] > 0 {
                pos_in_conf[u] = conf_list.len() as u32;
                conf_list.push(u_u32);
            }
        }

        Some(GraphColorState {
            colors,
            adj_color_counts,
            cost,
            conf_list,
            pos_in_conf,
        })
    }

    fn genome_from_state(&self, state: &Self::State) -> Self::Genome {
        self.free_nodes
            .iter()
            .map(|&u_u32| state.colors[u_u32 as usize])
            .collect()
    }
}

struct CliArgs {
    mode: String,
    n: usize,
    k: usize,
    avg_deg: f64,
    fixed_ratio: f64,
    seed: u64,
    reps: usize,
    workers_override: Option<usize>,
    use_rl: bool,
    timeout_secs: f64,
}

fn print_usage() {
    println!("Uso: coloreado --mode <ls|async|sync|ab> [opciones]");
    println!("Opciones:");
    println!("  --n <usize>             Número de vértices (por defecto: 500)");
    println!("  --k <usize>             Número de colores (por defecto: 3)");
    println!("  --avg-deg <f64>         Grado medio aproximado (por defecto: 5.0)");
    println!("  --fixed-ratio <0..=1>   Fracción de vértices prefijados (por defecto: 0.0)");
    println!("  --seed <u64>            Semilla base (por defecto: 42)");
    println!("  --reps <usize>          Pares en modo ab (por defecto: 20)");
    println!("  --workers <usize>       Fuerza número de hilos");
    println!("  --timeout <segundos>    Timeout por ejecución en modo ab (por defecto: 1.0)");
    println!("  --no-rl                 Desactiva selección RL");
    println!("  -h, --help              Muestra esta ayuda");
}

fn parse_next<'a>(args: &'a [String], idx: usize, flag: &str) -> Result<&'a str, String> {
    args.get(idx + 1)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("Falta un valor para {}", flag))
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let mut mode = "async".to_string();
    let mut n = 500usize;
    let mut k = 3usize;
    let mut avg_deg = 5.0f64;
    let mut fixed_ratio = 0.0f64;
    let mut seed = 42u64;
    let mut reps = 20usize;
    let mut workers_override = None;
    let mut use_rl = true;
    let mut timeout_secs = 1.0f64;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut idx = 0;
    while idx < args.len() {
        let flag = args[idx].as_str();
        match flag {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "--mode" => {
                mode = parse_next(&args, idx, flag)?.to_string();
                idx += 2;
            }
            "--n" => {
                let raw = parse_next(&args, idx, flag)?;
                n = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Valor inválido para --n: '{}'", raw))?;
                idx += 2;
            }
            "--k" => {
                let raw = parse_next(&args, idx, flag)?;
                k = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Valor inválido para --k: '{}'", raw))?;
                idx += 2;
            }
            "--avg-deg" => {
                let raw = parse_next(&args, idx, flag)?;
                avg_deg = raw
                    .parse::<f64>()
                    .map_err(|_| format!("Valor inválido para --avg-deg: '{}'", raw))?;
                idx += 2;
            }
            "--fixed-ratio" => {
                let raw = parse_next(&args, idx, flag)?;
                fixed_ratio = raw
                    .parse::<f64>()
                    .map_err(|_| format!("Valor inválido para --fixed-ratio: '{}'", raw))?;
                idx += 2;
            }
            "--seed" => {
                let raw = parse_next(&args, idx, flag)?;
                seed = raw
                    .parse::<u64>()
                    .map_err(|_| format!("Valor inválido para --seed: '{}'", raw))?;
                idx += 2;
            }
            "--reps" => {
                let raw = parse_next(&args, idx, flag)?;
                reps = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Valor inválido para --reps: '{}'", raw))?;
                if reps == 0 {
                    return Err("--reps debe ser >= 1".to_string());
                }
                idx += 2;
            }
            "--workers" => {
                let raw = parse_next(&args, idx, flag)?;
                let w = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Valor inválido para --workers: '{}'", raw))?;
                if w == 0 {
                    return Err("--workers debe ser >= 1".to_string());
                }
                workers_override = Some(w);
                idx += 2;
            }
            "--timeout" => {
                let raw = parse_next(&args, idx, flag)?;
                timeout_secs = raw
                    .parse::<f64>()
                    .map_err(|_| format!("Valor inválido para --timeout: '{}'", raw))?;
                if !timeout_secs.is_finite() || timeout_secs <= 0.0 {
                    return Err(format!("--timeout debe ser > 0 (recibido {})", raw));
                }
                idx += 2;
            }
            "--no-rl" => {
                use_rl = false;
                idx += 1;
            }
            other => {
                return Err(format!(
                    "Argumento desconocido '{}'. Usa --help para ver las opciones.",
                    other
                ));
            }
        }
    }

    Ok(Some(CliArgs {
        mode,
        n,
        k,
        avg_deg,
        fixed_ratio,
        seed,
        reps,
        workers_override,
        use_rl,
        timeout_secs,
    }))
}

fn print_learned_policy(shared_q: &SharedQTable) {
    let (q, visits) = shared_q.snapshot();
    let portfolio = SearchProfile::default_portfolio();
    let cost_labels = ["1-5", "6-20", ">20"];
    let stag_labels = ["Fluido", "Estancado", "Bloqueo"];
    let rig_labels = ["<0.55", "0.55-0.88", ">0.88"];

    println!(
        "\nPolítica RL aprendida ({} decisiones):",
        shared_q.total_decisions()
    );
    for s in 0..NUM_STATES {
        let total_v: u64 = visits[s].iter().sum();
        if total_v == 0 {
            continue;
        }
        let mut best_a = 0;
        let mut best_v = visits[s][0];
        for a in 1..NUM_ACTIONS {
            if visits[s][a] > best_v {
                best_v = visits[s][a];
                best_a = a;
            }
        }
        let c_bin = s / 9;
        let st_bin = (s % 9) / 3;
        let r_bin = s % 3;
        println!(
            "  [{:>4} | {:>9} | rig {:>9}] -> {:<18} (Q={:+.3}, visitas={}/{})",
            cost_labels[c_bin],
            stag_labels[st_bin],
            rig_labels[r_bin],
            portfolio[best_a].name,
            q[s][best_a],
            best_v,
            total_v
        );
    }
}

fn build_config(
    problem: &GraphColoring,
    args: &CliArgs,
    seed: u64,
    timeout: Option<Duration>,
) -> MemeticConfig {
    let max_cores = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4);
    let l = problem.free_size();
    let desired_workers = args.workers_override.unwrap_or_else(|| max_cores.min(4));
    let desired_pop = (desired_workers * 2).max(6);

    let max_tabu = (l.saturating_mul(problem.k.saturating_sub(1)) / 8).max(8);
    let tabu_cap = (l / 10).clamp(12, 256).min(max_tabu);

    let shared_bytes = problem.shared_memory_bytes() as u64;
    let bytes_per_worker =
        ((problem.n * problem.k * 4) + (problem.n * 8) + (tabu_cap * 8) + (1 << 20)) as u64;
    let bytes_per_ind = (l * 4) as u64;

    let plan = plan_resources(
        desired_workers,
        desired_pop,
        shared_bytes,
        bytes_per_worker,
        bytes_per_ind,
        0.75,
        None,
    );

    MemeticConfig {
        engine: EngineConfig {
            num_workers: plan.num_workers.max(1),
            max_steps: (l as u64).saturating_mul(2_000).max(200_000),
            macro_block_steps: 64,
            probes_per_step: 16,
            tabu_capacity: tabu_cap,
            stagnation_limit: (l / 2).clamp(32, 256) as u64,
            seed,
            sync_every_blocks: 8,
            portfolio: SearchProfile::default_portfolio(),
            use_rl: args.use_rl,
            static_action: 1,
            check_stop_every: 64,
            pin_threads: true,
            save_best_snapshots: true,
        },
        population_size: plan.population_size,
        elite_size: 2,
        tournament_size: 3,
        max_evaluations: if timeout.is_some() { 500_000 } else { 2_000 },
        steps_per_child: (l as u64).saturating_mul(4).clamp(256, 4_096),
        stagnation_restarts: 24,
        mutation_prob: 0.25,
        max_time: timeout,
    }
}

fn run() -> Result<(), String> {
    let Some(args) = parse_args()? else {
        return Ok(());
    };
    let shared_q = SharedQTable::new();

    match args.mode.as_str() {
        "async" | "sync" => {
            let problem = GraphColoring::generate_planted(
                args.n,
                args.k,
                args.avg_deg,
                args.fixed_ratio,
                args.seed,
            )?;
            let cfg = build_config(&problem, &args, args.seed, None);
            let ram_gb = available_ram_bytes()
                .map(|b| (b as f64) / (1024.0 * 1024.0 * 1024.0))
                .unwrap_or(0.0);

            println!(
                "Coloreado N={} | K={} colores | Aristas={} (deg={:.2}) | Fijos={} | Libres={} | RAM disp: {:.2} GiB",
                problem.n,
                problem.k,
                problem.num_edges,
                (problem.num_edges as f64 * 2.0) / (problem.n as f64),
                problem.n - problem.free_size(),
                problem.free_size(),
                ram_gb
            );
            println!(
                "Gen: {:.4} s | Plan: {} hilos, pob={}, tabu_cap={}",
                problem.preproc_elapsed.as_secs_f64(),
                cfg.engine.num_workers,
                cfg.population_size,
                cfg.engine.tabu_capacity
            );

            let res = if args.mode == "sync" {
                run_memetic_sync_with_q(&problem, &cfg, &shared_q)
            } else {
                run_memetic_async_with_q(&problem, &cfg, &shared_q)
            };
            let recalc = problem.recalculate_cost(&res.best_state);

            println!(
                "Modo={} | RL={} | Resuelto={} | Verificado={} | Coste={} (recalc={}) | Tiempo={:.4} s",
                args.mode,
                args.use_rl,
                res.solved,
                res.stats.verified,
                res.best_cost,
                recalc,
                res.elapsed.as_secs_f64()
            );
            println!(
                "Gen0={} | Evals={} | Gens eq={:.2} | Reinicios={} | Pasos LS={}",
                res.stats.solved_in_init,
                res.stats.evaluations,
                res.stats.equivalent_generations,
                res.stats.restarts,
                res.stats.total_ls_steps
            );
            if args.use_rl && shared_q.total_decisions() > 0 {
                print_learned_policy(&shared_q);
            }
        }
        "ls" => {
            let problem = GraphColoring::generate_planted(
                args.n,
                args.k,
                args.avg_deg,
                args.fixed_ratio,
                args.seed,
            )?;
            let cfg = build_config(&problem, &args, args.seed, None);
            println!(
                "Coloreado LS | N={} | K={} | Aristas={} | Fijos={} | Libres={} | {} hilos | RL={}",
                problem.n,
                problem.k,
                problem.num_edges,
                problem.n - problem.free_size(),
                problem.free_size(),
                cfg.engine.num_workers,
                cfg.engine.use_rl
            );
            let res = run_parallel_with_q(&problem, &cfg.engine, &shared_q);
            let recalc = problem.recalculate_cost(&res.best_state);
            println!(
                "Resuelto={} | Verificado={} | Coste={} (recalc={}) | Pasos={} | Tiempo={:.4} s",
                res.solved,
                res.verified,
                res.best_cost,
                recalc,
                res.steps_done,
                res.elapsed.as_secs_f64()
            );
            if args.use_rl && shared_q.total_decisions() > 0 {
                print_learned_policy(&shared_q);
            }
        }
        "ab" => {
            let timeout = Duration::from_secs_f64(args.timeout_secs);
            let mut out_static = Vec::with_capacity(args.reps);
            let mut out_rl = Vec::with_capacity(args.reps);
            let mut t_ok_static = Vec::new();
            let mut t_ok_rl = Vec::new();

            println!(
                "Coloreado A/B (N={}, K={}, avg_deg={:.2}, fixed_ratio={:.2}, {} pares, timeout={:.2} s):",
                args.n, args.k, args.avg_deg, args.fixed_ratio, args.reps, args.timeout_secs
            );

            for r in 0..args.reps {
                let s = args.seed.wrapping_add(r as u64 * 7_919);
                let prob = GraphColoring::generate_planted(
                    args.n,
                    args.k,
                    args.avg_deg,
                    args.fixed_ratio,
                    s,
                )?;

                let mut cfg_static = build_config(&prob, &args, s, Some(timeout));
                cfg_static.engine.use_rl = false;
                let dummy_q = SharedQTable::new();
                let res_s = run_memetic_async_with_q(&prob, &cfg_static, &dummy_q);
                let ok_s = res_s.solved && res_s.stats.verified;
                out_static.push(ok_s);
                if ok_s {
                    t_ok_static.push(res_s.elapsed.as_secs_f64());
                }

                let mut cfg_rl = build_config(&prob, &args, s, Some(timeout));
                cfg_rl.engine.use_rl = true;
                let res_r = run_memetic_async_with_q(&prob, &cfg_rl, &shared_q);
                let ok_r = res_r.solved && res_r.stats.verified;
                out_rl.push(ok_r);
                if ok_r {
                    t_ok_rl.push(res_r.elapsed.as_secs_f64());
                }
            }

            if let Some(mc) = mcnemar_test(&out_rl, &out_static) {
                let ok_r = out_rl.iter().filter(|&&b| b).count();
                let ok_s = out_static.iter().filter(|&&b| b).count();
                println!(
                    "  Estático: {}/{} | RL: {}/{}",
                    ok_s, args.reps, ok_r, args.reps
                );
                println!(
                    "  Contingencia: ambos={} ninguno={} solo_RL={} solo_Est={}",
                    mc.both, mc.neither, mc.only_a, mc.only_b
                );
                println!(
                    "  McNemar (Edwards): chi2={:.4}, p={:.4}",
                    mc.chi2_corrected, mc.p_value
                );
            }
            if let Some(ss) = summarize(&t_ok_static) {
                println!(
                    "  Tiempo éxitos Estático: mediana={:.4} s, media={:.4} s",
                    ss.median, ss.mean
                );
            }
            if let Some(sr) = summarize(&t_ok_rl) {
                println!(
                    "  Tiempo éxitos RL:       mediana={:.4} s, media={:.4} s",
                    sr.median, sr.mean
                );
            }
            if shared_q.total_decisions() > 0 {
                print_learned_policy(&shared_q);
            }
        }
        other => {
            return Err(format!(
                "Modo desconocido '{}'. Usa: ls | async | sync | ab",
                other
            ));
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("Error: {}", msg);
            ExitCode::FAILURE
        }
    }
}
