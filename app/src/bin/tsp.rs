use std::env;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use motor::{
    available_ram_bytes, plan_resources, run_memetic_async_with_q, run_parallel_with_q,
    EngineConfig, FastRng, GlsMemory, MemeticConfig, MemeticProblem, Problem, SearchProfile,
    SharedQTable,
};

struct Tsp {
    n: usize,
    /// Distancias enteras simétricas aplanadas `n * n`.
    dist: Vec<i64>,
    preproc_elapsed: std::time::Duration,
}

#[derive(Clone)]
struct TspState {
    tour: Vec<u32>,
    cost: i64,
}

#[inline]
fn edge_key(a: u32, b: u32) -> u64 {
    let (u, v) = if a < b { (a, b) } else { (b, a) };
    ((u as u64) << 32) | (v as u64)
}

impl Tsp {
    fn generate_euclidean(n: usize, max_coord: i64, seed: u64) -> Result<Self, String> {
        if n < 4 || n > 10_000 {
            return Err(format!("N debe estar en [4, 10000] (recibido {})", n));
        }
        let t0 = Instant::now();
        let mut rng = FastRng::new(seed);
        let mut coords = Vec::with_capacity(n);
        for _ in 0..n {
            let x = rng.next_usize(max_coord as usize) as f64;
            let y = rng.next_usize(max_coord as usize) as f64;
            coords.push((x, y));
        }
        let mut dist = vec![0i64; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = coords[i].0 - coords[j].0;
                let dy = coords[i].1 - coords[j].1;
                let d = (dx * dx + dy * dy).sqrt().round() as i64;
                dist[i * n + j] = d;
                dist[j * n + i] = d;
            }
        }
        Ok(Self {
            n,
            dist,
            preproc_elapsed: t0.elapsed(),
        })
    }

    #[inline]
    fn d(&self, a: u32, b: u32) -> i64 {
        self.dist[(a as usize) * self.n + (b as usize)]
    }

    fn tour_cost(&self, tour: &[u32]) -> i64 {
        let mut total = 0i64;
        let n = tour.len();
        for i in 0..n {
            total += self.d(tour[i], tour[(i + 1) % n]);
        }
        total
    }

    fn nearest_neighbor_cost(&self) -> i64 {
        let mut visited = vec![false; self.n];
        let mut cur = 0usize;
        visited[0] = true;
        let mut total = 0i64;
        for _ in 1..self.n {
            let mut best = None;
            let mut best_d = i64::MAX;
            for j in 0..self.n {
                if !visited[j] {
                    let dj = self.dist[cur * self.n + j];
                    if dj < best_d {
                        best_d = dj;
                        best = Some(j);
                    }
                }
            }
            if let Some(next) = best {
                visited[next] = true;
                total += best_d;
                cur = next;
            }
        }
        total + self.dist[cur * self.n]
    }
}

impl Problem for Tsp {
    type State = TspState;
    /// Movimiento 2-opt: invierte el segmento `tour[i..=j]` (con `0 <= i < j < n`).
    type Move = (u32, u32);

    fn free_size(&self) -> usize {
        self.n
    }

    fn rigidity(&self) -> f64 {
        0.0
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
        let i = mov.0 as usize;
        let j = mov.1 as usize;
        let n = self.n;
        if i >= j || j >= n || (i == 0 && j == n - 1) {
            return 0;
        }
        let a = state.tour[(i + n - 1) % n];
        let b = state.tour[i];
        let c = state.tour[j];
        let d = state.tour[(j + 1) % n];
        (self.d(a, c) + self.d(b, d)) - (self.d(a, b) + self.d(c, d))
    }

    fn apply_move(&self, state: &mut Self::State, mov: Self::Move) {
        let i = mov.0 as usize;
        let j = mov.1 as usize;
        if i >= j || j >= self.n || (i == 0 && j == self.n - 1) {
            return;
        }
        let delta = self.eval_delta(state, mov);
        state.tour[i..=j].reverse();
        state.cost += delta;
    }

    fn propose_move(
        &self,
        state: &Self::State,
        directed_prob: f64,
        rng: &mut FastRng,
    ) -> Option<Self::Move> {
        let n = self.n;
        if n < 4 {
            return None;
        }
        if rng.next_f64() < directed_prob {
            let mut best = None;
            let mut best_delta = i64::MAX;
            for _ in 0..24 {
                let mut i = rng.next_usize(n);
                let mut j = rng.next_usize(n);
                if i == j {
                    continue;
                }
                if i > j {
                    std::mem::swap(&mut i, &mut j);
                }
                if i == 0 && j == n - 1 {
                    continue;
                }
                let delta = self.eval_delta(state, (i as u32, j as u32));
                if delta < best_delta {
                    best_delta = delta;
                    best = Some((i as u32, j as u32));
                    if delta < 0 {
                        break;
                    }
                }
            }
            if best.is_some() {
                return best;
            }
        }

        loop {
            let mut i = rng.next_usize(n);
            let mut j = rng.next_usize(n);
            if i == j {
                continue;
            }
            if i > j {
                std::mem::swap(&mut i, &mut j);
            }
            if !(i == 0 && j == n - 1) {
                return Some((i as u32, j as u32));
            }
        }
    }

    #[inline]
    fn tabu_key(&self, state: &Self::State, mov: Self::Move) -> Option<u64> {
        let i = mov.0 as usize;
        let j = mov.1 as usize;
        if i >= j || j >= self.n {
            return None;
        }
        Some(edge_key(state.tour[i], state.tour[j]))
    }

    #[inline]
    fn gls_delta(&self, state: &Self::State, mov: Self::Move, gls: &GlsMemory) -> f64 {
        let i = mov.0 as usize;
        let j = mov.1 as usize;
        let n = self.n;
        if i >= j || j >= n || (i == 0 && j == n - 1) {
            return 0.0;
        }
        let a = state.tour[(i + n - 1) % n];
        let b = state.tour[i];
        let c = state.tour[j];
        let d = state.tour[(j + 1) % n];
        let leaving = gls.get(edge_key(a, b)) + gls.get(edge_key(c, d));
        let entering = gls.get(edge_key(a, c)) + gls.get(edge_key(b, d));
        entering - leaving
    }

    fn penalize_stagnation(&self, state: &Self::State, gls: &mut GlsMemory, _rng: &mut FastRng) {
        let n = self.n;
        let mut worst_edge = None;
        let mut worst_util = -1.0f64;
        for i in 0..n {
            let u = state.tour[i];
            let v = state.tour[(i + 1) % n];
            let key = edge_key(u, v);
            let util = (self.d(u, v) as f64) / (1.0 + gls.get(key));
            if util > worst_util {
                worst_util = util;
                worst_edge = Some(key);
            }
        }
        if let Some(key) = worst_edge {
            gls.add(key, 1.0);
        }
    }

    /// Movimiento compuesto double-bridge (4-opt no secuencial) para escapar de óptimos 2-opt.
    fn try_compound_move(&self, state: &mut Self::State, rng: &mut FastRng) -> Option<i64> {
        let n = self.n;
        if n < 8 {
            return None;
        }
        let mut cuts = [0usize; 4];
        cuts[0] = 1 + rng.next_usize(n - 4);
        cuts[1] = cuts[0] + 1 + rng.next_usize(n - cuts[0] - 3);
        cuts[2] = cuts[1] + 1 + rng.next_usize(n - cuts[1] - 2);
        cuts[3] = cuts[2] + 1 + rng.next_usize(n - cuts[2] - 1);

        let mut cand = Vec::with_capacity(n);
        cand.extend_from_slice(&state.tour[0..cuts[0]]);
        cand.extend_from_slice(&state.tour[cuts[2]..cuts[3]]);
        cand.extend_from_slice(&state.tour[cuts[1]..cuts[2]]);
        cand.extend_from_slice(&state.tour[cuts[0]..cuts[1]]);
        cand.extend_from_slice(&state.tour[cuts[3]..n]);

        let new_cost = self.tour_cost(&cand);
        let delta = new_cost - state.cost;
        if delta < 0 || (delta == 0 && rng.next_usize(4) == 0) {
            state.tour = cand;
            state.cost = new_cost;
            Some(delta)
        } else {
            None
        }
    }

    fn verify(&self, state: &Self::State) -> bool {
        if state.tour.len() != self.n {
            return false;
        }
        let mut seen = vec![false; self.n];
        for &v in &state.tour {
            let idx = v as usize;
            if idx >= self.n || seen[idx] {
                return false;
            }
            seen[idx] = true;
        }
        self.tour_cost(&state.tour) == state.cost
    }
}

impl MemeticProblem for Tsp {
    type Genome = Vec<u32>;

    fn init_genome(&self, rng: &mut FastRng) -> Self::Genome {
        let mut g: Vec<u32> = (0..self.n as u32).collect();
        for i in (1..self.n).rev() {
            let j = rng.next_usize(i + 1);
            g.swap(i, j);
        }
        g
    }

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

    /// Order Crossover (OX) para permutaciones cíclicas (TSP).
    fn crossover(
        &self,
        parent_a: &Self::Genome,
        parent_b: &Self::Genome,
        rng: &mut FastRng,
    ) -> Self::Genome {
        let n = self.n;
        let mut a = rng.next_usize(n);
        let mut b = rng.next_usize(n);
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        let mut child = vec![u32::MAX; n];
        let mut used = vec![false; n];
        for i in a..=b {
            child[i] = parent_a[i];
            used[parent_a[i] as usize] = true;
        }
        let mut write = (b + 1) % n;
        for step in 0..n {
            let v = parent_b[(b + 1 + step) % n];
            if !used[v as usize] {
                child[write] = v;
                used[v as usize] = true;
                write = (write + 1) % n;
            }
        }
        child
    }

    fn mutate(&self, genome: &mut Self::Genome, rng: &mut FastRng) {
        let n = genome.len();
        if n < 4 {
            return;
        }
        let mut i = rng.next_usize(n);
        let mut j = rng.next_usize(n);
        if i > j {
            std::mem::swap(&mut i, &mut j);
        }
        genome[i..=j].reverse();
    }

    fn state_from_genome(&self, genome: &Self::Genome) -> Self::State {
        let cost = self.tour_cost(genome);
        TspState {
            tour: genome.clone(),
            cost,
        }
    }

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

    fn genome_from_state(&self, state: &Self::State) -> Self::Genome {
        state.tour.clone()
    }
}

fn run() -> Result<(), String> {
    let mut mode = "ls".to_string();
    let mut n = 100usize;
    let mut seed = 42u64;
    let mut steps = 20_000u64;
    let mut workers = 4usize;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--mode" => {
                mode = args.get(idx + 1).ok_or("Falta valor para --mode")?.clone();
                idx += 2;
            }
            "--n" => {
                n = args
                    .get(idx + 1)
                    .ok_or("Falta valor para --n")?
                    .parse()
                    .map_err(|_| "Valor inválido para --n")?;
                idx += 2;
            }
            "--seed" => {
                seed = args
                    .get(idx + 1)
                    .ok_or("Falta valor para --seed")?
                    .parse()
                    .map_err(|_| "Valor inválido para --seed")?;
                idx += 2;
            }
            "--steps" => {
                steps = args
                    .get(idx + 1)
                    .ok_or("Falta valor para --steps")?
                    .parse()
                    .map_err(|_| "Valor inválido para --steps")?;
                idx += 2;
            }
            "--workers" => {
                workers = args
                    .get(idx + 1)
                    .ok_or("Falta valor para --workers")?
                    .parse()
                    .map_err(|_| "Valor inválido para --workers")?;
                idx += 2;
            }
            other => return Err(format!("Argumento desconocido '{}'", other)),
        }
    }

    let problem = Tsp::generate_euclidean(n, 1_000, seed)?;
    let nn_cost = problem.nearest_neighbor_cost();
    let shared_q = SharedQTable::new();
    let plan = plan_resources(workers, 8, (n * n * 8) as u64, 1 << 20, (n * 4) as u64, 0.75, None);
    let ram_gb = available_ram_bytes()
        .map(|b| (b as f64) / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(0.0);

    println!(
        "TSP N={} | NN baseline={} | Gen={:.4} s | RAM disp={:.2} GiB | {} hilos",
        n,
        nn_cost,
        problem.preproc_elapsed.as_secs_f64(),
        ram_gb,
        plan.num_workers
    );

    let engine = EngineConfig {
        num_workers: plan.num_workers.max(1),
        max_steps: steps,
        macro_block_steps: 64,
        probes_per_step: 16,
        tabu_capacity: (n * 2).clamp(32, 4_096),
        stagnation_limit: (n as u64).max(32),
        seed,
        sync_every_blocks: 8,
        portfolio: SearchProfile::default_portfolio(),
        use_rl: true,
        static_action: 1,
        check_stop_every: 64,
        pin_threads: true,
        save_best_snapshots: true,
    };

    match mode.as_str() {
        "ls" => {
            let res = run_parallel_with_q(&problem, &engine, &shared_q);
            let recalc = problem.tour_cost(&res.best_state.tour);
            let mejora = 100.0 * (1.0 - (res.best_cost as f64) / (nn_cost as f64));
            println!(
                "LS | Coste={} (recalc={}) | Mejora vs NN={:+.2}% | Pasos={} | Tiempo={:.4} s",
                res.best_cost,
                recalc,
                mejora,
                res.steps_done,
                res.elapsed.as_secs_f64()
            );
        }
        "async" => {
            let cfg = MemeticConfig {
                engine,
                population_size: plan.population_size,
                elite_size: 2,
                tournament_size: 3,
                max_evaluations: 200,
                steps_per_child: (n as u64 * 10).max(500),
                stagnation_restarts: 8,
                mutation_prob: 0.25,
                max_time: None,
            };
            let res = run_memetic_async_with_q(&problem, &cfg, &shared_q);
            let recalc = problem.tour_cost(&res.best_state.tour);
            let mejora = 100.0 * (1.0 - (res.best_cost as f64) / (nn_cost as f64));
            println!(
                "Async | Coste={} (recalc={}) | Mejora vs NN={:+.2}% | Evals={} | Tiempo={:.4} s",
                res.best_cost,
                recalc,
                mejora,
                res.stats.evaluations,
                res.elapsed.as_secs_f64()
            );
        }
        other => return Err(format!("Modo desconocido '{}' (usa ls | async)", other)),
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
