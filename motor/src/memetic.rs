use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::engine::{repair_state, EngineConfig, WorkerBuffers};
use crate::rl::SharedQTable;
use crate::rng::FastRng;
use crate::sys::pin_thread_to_core;
use crate::traits::MemeticProblem;

/// Cruce por Ciclos (Cycle Crossover, CX) para permutaciones de `0..L`.
/// Reutiliza `child`, `inv_a` y `visited` para evitar reservas repetidas en heap.
pub fn cycle_crossover_u32(
    parent_a: &[u32],
    parent_b: &[u32],
    child: &mut Vec<u32>,
    inv_a: &mut Vec<u32>,
    visited: &mut Vec<bool>,
    rng: &mut FastRng,
) {
    let n = parent_a.len();
    debug_assert_eq!(n, parent_b.len());
    child.resize(n, 0);
    inv_a.resize(n, 0);
    visited.clear();
    visited.resize(n, false);

    if n == 0 {
        return;
    }

    for (i, &val) in parent_a.iter().enumerate() {
        inv_a[val as usize] = i as u32;
    }

    let mut use_a = true;
    let start_offset = rng.next_usize(n);

    for off in 0..n {
        let start = (start_offset + off) % n;
        if visited[start] {
            continue;
        }
        let mut idx = start;
        while !visited[idx] {
            visited[idx] = true;
            child[idx] = if use_a { parent_a[idx] } else { parent_b[idx] };
            let next_val = parent_b[idx];
            idx = inv_a[next_val as usize] as usize;
        }
        use_a = !use_a;
    }
}

#[derive(Clone, Debug)]
pub struct MemeticConfig {
    pub engine: EngineConfig,
    pub population_size: usize,
    pub elite_size: usize,
    pub tournament_size: usize,
    /// Máximo de evaluaciones de hijos tras la población inicial.
    pub max_evaluations: u64,
    /// Presupuesto de búsqueda local por hijo (`0` = automático `max(64, free_size / 8)`).
    pub steps_per_child: u64,
    /// Evaluaciones sin mejora global antes de conservar la élite y regenerar el resto.
    pub stagnation_restarts: u64,
    pub mutation_prob: f64,
    pub max_time: Option<Duration>,
}

impl Default for MemeticConfig {
    fn default() -> Self {
        Self {
            engine: EngineConfig::default(),
            population_size: 8,
            elite_size: 2,
            tournament_size: 3,
            max_evaluations: 1_000,
            steps_per_child: 0,
            stagnation_restarts: 24,
            mutation_prob: 0.25,
            max_time: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MemeticStats {
    pub evaluations: u64,
    pub equivalent_generations: f64,
    pub restarts: u64,
    pub total_ls_steps: u64,
    pub solved_in_init: bool,
    pub verified: bool,
}

#[derive(Debug)]
pub struct MemeticResult<S> {
    pub best_state: S,
    pub best_cost: i64,
    pub elapsed: Duration,
    pub solved: bool,
    pub stats: MemeticStats,
}

#[derive(Clone)]
struct Individual<G> {
    genome: G,
    cost: i64,
}

struct SharedPop<G> {
    individuals: Vec<Individual<G>>,
    best_genome: Option<G>,
    best_cost: i64,
    stagnation_evals: u64,
    restarts: u64,
}

fn select_tournament<G: Clone>(pop: &[Individual<G>], k: usize, rng: &mut FastRng) -> G {
    let k = k.max(1);
    let mut best_idx = rng.next_usize(pop.len());
    let mut best_cost = pop[best_idx].cost;
    for _ in 1..k {
        let idx = rng.next_usize(pop.len());
        if pop[idx].cost < best_cost {
            best_cost = pop[idx].cost;
            best_idx = idx;
        }
    }
    pop[best_idx].genome.clone()
}

fn resolve_child_steps(config: &MemeticConfig, free_size: usize) -> u64 {
    if config.steps_per_child > 0 {
        config.steps_per_child
    } else {
        ((free_size / 8) as u64).max(64)
    }
}

/// Ruta rápida secuencial cuando `num_workers == 1` (sin crear hilos OS ni bloqueos).
fn run_memetic_single_thread<P: MemeticProblem>(
    problem: &P,
    config: &MemeticConfig,
    shared_q: &SharedQTable,
    start: Instant,
    deadline: Option<Instant>,
) -> MemeticResult<P::State> {
    let pop_size = config.population_size.max(2);
    let elite_size = config.elite_size.min(pop_size - 1).max(1);
    let free_size = problem.free_size();
    let child_steps = resolve_child_steps(config, free_size);
    let stop_flag = AtomicBool::new(false);
    let mut buffers = WorkerBuffers::new(config.engine.seed, free_size, config.engine.tabu_capacity);

    let mut individuals: Vec<Individual<P::Genome>> = Vec::with_capacity(pop_size);
    let mut best_genome: Option<P::Genome> = None;
    let mut best_cost = i64::MAX;
    let mut total_ls_steps = 0u64;

    // Fase 0: población inicial (Gen 0).
    for _ in 0..pop_size {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                break;
            }
        }
        let genome = problem.init_genome(&mut buffers.rng);
        let mut state = problem.state_from_genome(&genome);
        let mut cost = problem.cost(&state);
        let mut local_best_cost = cost;
        let mut local_best_genome = genome;

        total_ls_steps += repair_state(
            problem,
            &mut state,
            &mut cost,
            best_cost,
            child_steps,
            &config.engine,
            &mut buffers,
            shared_q,
            &stop_flag,
            deadline,
            |s, nc| {
                if nc < local_best_cost {
                    local_best_cost = nc;
                    if nc > 0 {
                        local_best_genome = problem.genome_from_state(s);
                    }
                }
            },
        );

        if cost == 0 {
            if config.engine.use_rl {
                buffers.agent.sync_with(shared_q);
            }
            let verified = problem.verify(&state);
            return MemeticResult {
                best_state: state,
                best_cost: 0,
                elapsed: start.elapsed(),
                solved: true,
                stats: MemeticStats {
                    evaluations: 0,
                    equivalent_generations: 0.0,
                    restarts: 0,
                    total_ls_steps,
                    solved_in_init: true,
                    verified,
                },
            };
        }

        if local_best_cost < best_cost {
            best_cost = local_best_cost;
            best_genome = Some(local_best_genome.clone());
        }
        individuals.push(Individual {
            genome: local_best_genome,
            cost: local_best_cost,
        });
    }

    // Fase 1: Steady-State sin barreras ni locks.
    let mut evaluations = 0u64;
    let mut stagnation_evals = 0u64;
    let mut restarts = 0u64;
    let mut reseed_pending = 0usize;
    let mut solved_state: Option<P::State> = None;

    while evaluations < config.max_evaluations && !individuals.is_empty() {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                break;
            }
        }
        evaluations += 1;

        let need_reseed = if reseed_pending > 0 {
            reseed_pending -= 1;
            true
        } else {
            false
        };

        let child_genome = if need_reseed {
            problem.init_genome(&mut buffers.rng)
        } else {
            let pa = select_tournament(&individuals, config.tournament_size, &mut buffers.rng);
            let pb = select_tournament(&individuals, config.tournament_size, &mut buffers.rng);
            let mut child = problem.crossover(&pa, &pb, &mut buffers.rng);
            if buffers.rng.next_f64() < config.mutation_prob {
                problem.mutate(&mut child, &mut buffers.rng);
            }
            child
        };

        let mut state = problem.state_from_genome(&child_genome);
        let mut cost = problem.cost(&state);
        let mut local_best_cost = cost;
        let mut local_best_genome = child_genome;

        total_ls_steps += repair_state(
            problem,
            &mut state,
            &mut cost,
            best_cost,
            child_steps,
            &config.engine,
            &mut buffers,
            shared_q,
            &stop_flag,
            deadline,
            |s, nc| {
                if nc < local_best_cost {
                    local_best_cost = nc;
                    if nc > 0 {
                        local_best_genome = problem.genome_from_state(s);
                    }
                }
            },
        );

        if cost == 0 {
            best_cost = 0;
            solved_state = Some(state);
            break;
        }

        if local_best_cost < best_cost {
            best_cost = local_best_cost;
            best_genome = Some(local_best_genome.clone());
            stagnation_evals = 0;
        } else {
            stagnation_evals += 1;
        }

        if need_reseed && individuals.len() > elite_size {
            let span = individuals.len() - elite_size;
            let ridx = elite_size + buffers.rng.next_usize(span);
            individuals[ridx] = Individual {
                genome: local_best_genome,
                cost: local_best_cost,
            };
        } else if let Some((worst_idx, worst_cost)) = individuals
            .iter()
            .enumerate()
            .max_by_key(|(_, ind)| ind.cost)
            .map(|(i, ind)| (i, ind.cost))
        {
            if local_best_cost <= worst_cost {
                individuals[worst_idx] = Individual {
                    genome: local_best_genome,
                    cost: local_best_cost,
                };
            }
        }

        if config.stagnation_restarts > 0 && stagnation_evals >= config.stagnation_restarts {
            individuals.sort_by_key(|ind| ind.cost);
            stagnation_evals = 0;
            restarts += 1;
            reseed_pending = individuals.len().saturating_sub(elite_size);
        }
    }

    if config.engine.use_rl {
        buffers.agent.sync_with(shared_q);
    }

    let final_state = match solved_state {
        Some(s) => s,
        None => problem.state_from_genome(&best_genome.expect("La población no puede estar vacía")),
    };
    let solved = best_cost == 0;
    let verified = solved && problem.verify(&final_state);

    MemeticResult {
        best_state: final_state,
        best_cost,
        elapsed: start.elapsed(),
        solved,
        stats: MemeticStats {
            evaluations,
            equivalent_generations: (evaluations as f64) / (pop_size as f64),
            restarts,
            total_ls_steps,
            solved_in_init: false,
            verified,
        },
    }
}

/// Motor memético asíncrono Steady-State (un único `thread::scope`, sin barreras generacionales).
pub fn run_memetic_async_with_q<P: MemeticProblem + Sync>(
    problem: &P,
    config: &MemeticConfig,
    shared_q: &SharedQTable,
) -> MemeticResult<P::State> {
    let start = Instant::now();
    let deadline = config.max_time.map(|d| start + d);
    let workers = config.engine.num_workers.max(1);

    if workers == 1 {
        return run_memetic_single_thread(problem, config, shared_q, start, deadline);
    }

    let pop_size = config.population_size.max(2);
    let elite_size = config.elite_size.min(pop_size - 1).max(1);
    let free_size = problem.free_size();
    let child_steps = resolve_child_steps(config, free_size);

    let stop_flag = AtomicBool::new(false);
    let init_solved = AtomicBool::new(false);
    let ls_steps_total = AtomicU64::new(0);
    let init_cursor = AtomicUsize::new(0);
    let init_done = AtomicUsize::new(0);
    let eval_cursor = AtomicU64::new(0);
    let reseed_pending = AtomicUsize::new(0);

    let pop = RwLock::new(SharedPop::<P::Genome> {
        individuals: Vec::with_capacity(pop_size),
        best_genome: None,
        best_cost: i64::MAX,
        stagnation_evals: 0,
        restarts: 0,
    });
    let winner: Mutex<Option<P::State>> = Mutex::new(None);

    // Un único `thread::scope` para Fase 0 + Fase 1 (crea y ancla los hilos una sola vez).
    thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|wid| {
                let pop_ref = &pop;
                let stop_ref = &stop_flag;
                let init_solved_ref = &init_solved;
                let init_ref = &init_cursor;
                let init_done_ref = &init_done;
                let eval_ref = &eval_cursor;
                let reseed_ref = &reseed_pending;
                let winner_ref = &winner;
                let ls_ref = &ls_steps_total;

                scope.spawn(move || {
                    if config.engine.pin_threads {
                        let _ = pin_thread_to_core(wid);
                    }
                    let seed = config
                        .engine
                        .seed
                        .wrapping_add((wid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut buffers =
                        WorkerBuffers::new(seed, free_size, config.engine.tabu_capacity);

                    // Fase 0: inicialización cooperativa de la población inicial (Gen 0).
                    loop {
                        if stop_ref.load(Ordering::Relaxed) {
                            break;
                        }
                        if let Some(dl) = deadline {
                            if Instant::now() >= dl {
                                stop_ref.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        let idx = init_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= pop_size {
                            break;
                        }

                        let Some(genome) =
                            problem.init_genome_cancellable(&mut buffers.rng, stop_ref)
                        else {
                            break;
                        };
                        let Some(mut state) =
                            problem.state_from_genome_cancellable(&genome, stop_ref)
                        else {
                            break;
                        };
                        let mut cost = problem.cost(&state);
                        let mut best_local_cost = cost;
                        let mut best_local_genome = genome;

                        let global_hint = pop_ref
                            .read()
                            .unwrap_or_else(|e| e.into_inner())
                            .best_cost;

                        let steps = repair_state(
                            problem,
                            &mut state,
                            &mut cost,
                            global_hint,
                            child_steps,
                            &config.engine,
                            &mut buffers,
                            shared_q,
                            stop_ref,
                            deadline,
                            |s, new_cost| {
                                if new_cost < best_local_cost {
                                    best_local_cost = new_cost;
                                    if new_cost > 0 {
                                        best_local_genome = problem.genome_from_state(s);
                                    }
                                }
                            },
                        );
                        ls_ref.fetch_add(steps, Ordering::Relaxed);

                        if cost == 0 {
                            let win_genome = problem.genome_from_state(&state);
                            let mut w = winner_ref.lock().unwrap_or_else(|e| e.into_inner());
                            if w.is_none() {
                                *w = Some(state);
                            }
                            let mut pg = pop_ref.write().unwrap_or_else(|e| e.into_inner());
                            pg.best_cost = 0;
                            pg.best_genome = Some(win_genome);
                            init_solved_ref.store(true, Ordering::Relaxed);
                            stop_ref.store(true, Ordering::Relaxed);
                            if config.engine.use_rl {
                                buffers.agent.sync_with(shared_q);
                            }
                            return;
                        }

                        {
                            let mut pg = pop_ref.write().unwrap_or_else(|e| e.into_inner());
                            if best_local_cost < pg.best_cost {
                                pg.best_cost = best_local_cost;
                                pg.best_genome = Some(best_local_genome.clone());
                            }
                            pg.individuals.push(Individual {
                                genome: best_local_genome,
                                cost: best_local_cost,
                            });
                        }
                        init_done_ref.fetch_add(1, Ordering::Release);
                    }

                    // Espera ligera hasta que todos los individuos iniciales estén listos.
                    while !stop_ref.load(Ordering::Relaxed)
                        && init_done_ref.load(Ordering::Acquire) < pop_size
                    {
                        if let Some(dl) = deadline {
                            if Instant::now() >= dl {
                                stop_ref.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        thread::yield_now();
                    }

                    // Fase 1: Steady-State asíncrono sin barreras generacionales.
                    loop {
                        if stop_ref.load(Ordering::Relaxed) {
                            break;
                        }
                        if let Some(dl) = deadline {
                            if Instant::now() >= dl {
                                break;
                            }
                        }
                        let eval_idx = eval_ref.fetch_add(1, Ordering::Relaxed);
                        if eval_idx >= config.max_evaluations {
                            break;
                        }

                        let need_reseed = reseed_ref
                            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                                if v > 0 {
                                    Some(v - 1)
                                } else {
                                    None
                                }
                            })
                            .is_ok();

                        let (child_genome, global_hint) = if need_reseed {
                            let hint = pop_ref
                                .read()
                                .unwrap_or_else(|e| e.into_inner())
                                .best_cost;
                            let Some(g) =
                                problem.init_genome_cancellable(&mut buffers.rng, stop_ref)
                            else {
                                break;
                            };
                            (g, hint)
                        } else {
                            let (pa, pb, hint) = {
                                let pg = pop_ref.read().unwrap_or_else(|e| e.into_inner());
                                if pg.individuals.is_empty() {
                                    break;
                                }
                                let a = select_tournament(
                                    &pg.individuals,
                                    config.tournament_size,
                                    &mut buffers.rng,
                                );
                                let b = select_tournament(
                                    &pg.individuals,
                                    config.tournament_size,
                                    &mut buffers.rng,
                                );
                                (a, b, pg.best_cost)
                            };
                            let mut child = problem.crossover(&pa, &pb, &mut buffers.rng);
                            if buffers.rng.next_f64() < config.mutation_prob {
                                problem.mutate(&mut child, &mut buffers.rng);
                            }
                            (child, hint)
                        };

                        let Some(mut state) =
                            problem.state_from_genome_cancellable(&child_genome, stop_ref)
                        else {
                            break;
                        };
                        let mut cost = problem.cost(&state);
                        let mut best_local_cost = cost;
                        let mut best_local_genome = child_genome;

                        let steps = repair_state(
                            problem,
                            &mut state,
                            &mut cost,
                            global_hint,
                            child_steps,
                            &config.engine,
                            &mut buffers,
                            shared_q,
                            stop_ref,
                            deadline,
                            |s, new_cost| {
                                if new_cost < best_local_cost {
                                    best_local_cost = new_cost;
                                    if new_cost > 0 {
                                        best_local_genome = problem.genome_from_state(s);
                                    }
                                }
                            },
                        );
                        ls_ref.fetch_add(steps, Ordering::Relaxed);

                        if cost == 0 {
                            let win_genome = problem.genome_from_state(&state);
                            let mut w = winner_ref.lock().unwrap_or_else(|e| e.into_inner());
                            if w.is_none() {
                                *w = Some(state);
                            }
                            let mut pg = pop_ref.write().unwrap_or_else(|e| e.into_inner());
                            pg.best_cost = 0;
                            pg.best_genome = Some(win_genome);
                            stop_ref.store(true, Ordering::Relaxed);
                            break;
                        }

                        if stop_ref.load(Ordering::Relaxed) {
                            break;
                        }

                        let mut pg = pop_ref.write().unwrap_or_else(|e| e.into_inner());
                        if best_local_cost < pg.best_cost {
                            pg.best_cost = best_local_cost;
                            pg.best_genome = Some(best_local_genome.clone());
                            pg.stagnation_evals = 0;
                        } else {
                            pg.stagnation_evals += 1;
                        }

                        if need_reseed && pg.individuals.len() > elite_size {
                            let span = pg.individuals.len() - elite_size;
                            let ridx = elite_size + buffers.rng.next_usize(span);
                            pg.individuals[ridx] = Individual {
                                genome: best_local_genome,
                                cost: best_local_cost,
                            };
                        } else if let Some((worst_idx, worst_cost)) = pg
                            .individuals
                            .iter()
                            .enumerate()
                            .max_by_key(|(_, ind)| ind.cost)
                            .map(|(i, ind)| (i, ind.cost))
                        {
                            if best_local_cost <= worst_cost {
                                pg.individuals[worst_idx] = Individual {
                                    genome: best_local_genome,
                                    cost: best_local_cost,
                                };
                            }
                        }

                        if config.stagnation_restarts > 0
                            && pg.stagnation_evals >= config.stagnation_restarts
                        {
                            pg.individuals.sort_by_key(|ind| ind.cost);
                            pg.stagnation_evals = 0;
                            pg.restarts += 1;
                            let to_reseed = pg.individuals.len().saturating_sub(elite_size);
                            reseed_ref.store(to_reseed, Ordering::Relaxed);
                        }
                    }

                    if config.engine.use_rl {
                        buffers.agent.sync_with(shared_q);
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().expect("Hilo trabajador memético falló");
        }
    });

    let solved_in_init = init_solved.load(Ordering::Relaxed);
    let evaluations = if solved_in_init {
        0
    } else {
        eval_cursor.load(Ordering::Relaxed).min(config.max_evaluations)
    };
    let total_ls_steps = ls_steps_total.load(Ordering::Relaxed);
    let (best_cost, restarts, best_genome) = {
        let pg = pop.read().unwrap_or_else(|e| e.into_inner());
        (pg.best_cost, pg.restarts, pg.best_genome.clone())
    };

    let best_state = match winner.lock().unwrap_or_else(|e| e.into_inner()).take() {
        Some(s) => s,
        None => {
            let g = best_genome.expect("La población debería tener al menos un individuo");
            problem.state_from_genome(&g)
        }
    };
    let solved = best_cost == 0;
    let verified = solved && problem.verify(&best_state);

    MemeticResult {
        best_state,
        best_cost,
        elapsed: start.elapsed(),
        solved,
        stats: MemeticStats {
            evaluations,
            equivalent_generations: (evaluations as f64) / (pop_size as f64),
            restarts,
            total_ls_steps,
            solved_in_init,
            verified,
        },
    }
}

pub fn run_memetic_async<P: MemeticProblem + Sync>(
    problem: &P,
    config: &MemeticConfig,
) -> MemeticResult<P::State> {
    let shared_q = SharedQTable::new();
    run_memetic_async_with_q(problem, config, &shared_q)
}

/// Motor memético síncrono generacional (con barrera por generación), útil para comparativas A/B.
pub fn run_memetic_sync_with_q<P: MemeticProblem + Sync>(
    problem: &P,
    config: &MemeticConfig,
    shared_q: &SharedQTable,
) -> MemeticResult<P::State> {
    let start = Instant::now();
    let deadline = config.max_time.map(|d| start + d);
    let workers = config.engine.num_workers.max(1);
    let pop_size = config.population_size.max(2);
    let elite_size = config.elite_size.min(pop_size - 1).max(1);
    let free_size = problem.free_size();
    let child_steps = resolve_child_steps(config, free_size);
    let stop_flag = AtomicBool::new(false);

    let mut buffers_vec: Vec<WorkerBuffers> = (0..workers)
        .map(|wid| {
            let seed = config
                .engine
                .seed
                .wrapping_add((wid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            WorkerBuffers::new(seed, free_size, config.engine.tabu_capacity)
        })
        .collect();

    let mut pop: Vec<Individual<P::Genome>> = Vec::with_capacity(pop_size);
    let mut best_cost = i64::MAX;
    let mut best_genome: Option<P::Genome> = None;
    let mut total_ls_steps = 0u64;
    let mut evaluations = 0u64;
    let mut restarts = 0u64;
    let mut stagnation_evals = 0u64;

    // Gen 0
    for i in 0..pop_size {
        if stop_flag.load(Ordering::Relaxed) {
            break;
        }
        let buf = &mut buffers_vec[i % workers];
        let g = problem.init_genome(&mut buf.rng);
        let mut s = problem.state_from_genome(&g);
        let mut c = problem.cost(&s);
        let mut local_best_cost = c;
        let mut local_best_genome = g;

        total_ls_steps += repair_state(
            problem,
            &mut s,
            &mut c,
            best_cost,
            child_steps,
            &config.engine,
            buf,
            shared_q,
            &stop_flag,
            deadline,
            |st, nc| {
                if nc < local_best_cost {
                    local_best_cost = nc;
                    if nc > 0 {
                        local_best_genome = problem.genome_from_state(st);
                    }
                }
            },
        );
        if c == 0 {
            if config.engine.use_rl {
                buf.agent.sync_with(shared_q);
            }
            let verified = problem.verify(&s);
            return MemeticResult {
                best_state: s,
                best_cost: 0,
                elapsed: start.elapsed(),
                solved: true,
                stats: MemeticStats {
                    evaluations: 0,
                    equivalent_generations: 0.0,
                    restarts: 0,
                    total_ls_steps,
                    solved_in_init: true,
                    verified,
                },
            };
        }
        if local_best_cost < best_cost {
            best_cost = local_best_cost;
            best_genome = Some(local_best_genome.clone());
        }
        pop.push(Individual {
            genome: local_best_genome,
            cost: local_best_cost,
        });
    }

    pop.sort_by_key(|ind| ind.cost);
    let per_worker = pop_size.div_ceil(workers);
    let mut solved_state: Option<P::State> = None;

    while evaluations < config.max_evaluations && !stop_flag.load(Ordering::Relaxed) {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                break;
            }
        }

        let batches: Vec<Vec<(i64, P::Genome, u64, Option<P::State>)>> = if workers == 1 {
            let buf = &mut buffers_vec[0];
            let mut out = Vec::new();
            for _ in 0..pop_size {
                if stop_flag.load(Ordering::Relaxed) {
                    break;
                }
                let pa = select_tournament(&pop, config.tournament_size, &mut buf.rng);
                let pb = select_tournament(&pop, config.tournament_size, &mut buf.rng);
                let mut child = problem.crossover(&pa, &pb, &mut buf.rng);
                if buf.rng.next_f64() < config.mutation_prob {
                    problem.mutate(&mut child, &mut buf.rng);
                }
                let mut s = problem.state_from_genome(&child);
                let mut c = problem.cost(&s);
                let mut local_best_cost = c;
                let mut local_best_genome = child;

                let steps = repair_state(
                    problem,
                    &mut s,
                    &mut c,
                    best_cost,
                    child_steps,
                    &config.engine,
                    buf,
                    shared_q,
                    &stop_flag,
                    deadline,
                    |st, nc| {
                        if nc < local_best_cost {
                            local_best_cost = nc;
                            if nc > 0 {
                                local_best_genome = problem.genome_from_state(st);
                            }
                        }
                    },
                );
                if c == 0 {
                    let wg = problem.genome_from_state(&s);
                    out.push((0, wg, steps, Some(s)));
                    break;
                }
                out.push((local_best_cost, local_best_genome, steps, None));
            }
            vec![out]
        } else {
            let pop_ref = &pop;
            thread::scope(|scope| {
                let handles: Vec<_> = buffers_vec
                    .iter_mut()
                    .enumerate()
                    .map(|(wid, buf)| {
                        let start_i = wid * per_worker;
                        let end_i = ((wid + 1) * per_worker).min(pop_size);
                        let stop_ref = &stop_flag;
                        scope.spawn(move || {
                            if config.engine.pin_threads {
                                let _ = pin_thread_to_core(wid);
                            }
                            let mut out = Vec::new();
                            for _ in start_i..end_i {
                                if stop_ref.load(Ordering::Relaxed) {
                                    break;
                                }
                                let pa =
                                    select_tournament(pop_ref, config.tournament_size, &mut buf.rng);
                                let pb =
                                    select_tournament(pop_ref, config.tournament_size, &mut buf.rng);
                                let mut child = problem.crossover(&pa, &pb, &mut buf.rng);
                                if buf.rng.next_f64() < config.mutation_prob {
                                    problem.mutate(&mut child, &mut buf.rng);
                                }
                                let mut s = problem.state_from_genome(&child);
                                let mut c = problem.cost(&s);
                                let mut local_best_cost = c;
                                let mut local_best_genome = child;

                                let steps = repair_state(
                                    problem,
                                    &mut s,
                                    &mut c,
                                    best_cost,
                                    child_steps,
                                    &config.engine,
                                    buf,
                                    shared_q,
                                    stop_ref,
                                    deadline,
                                    |st, nc| {
                                        if nc < local_best_cost {
                                            local_best_cost = nc;
                                            if nc > 0 {
                                                local_best_genome = problem.genome_from_state(st);
                                            }
                                        }
                                    },
                                );
                                if c == 0 {
                                    let wg = problem.genome_from_state(&s);
                                    out.push((0, wg, steps, Some(s)));
                                    break;
                                }
                                out.push((local_best_cost, local_best_genome, steps, None));
                            }
                            out
                        })
                    })
                    .collect();

                handles
                    .into_iter()
                    .map(|h| h.join().expect("Hilo generacional falló"))
                    .collect()
            })
        };

        let mut next_pop: Vec<Individual<P::Genome>> = pop.iter().take(elite_size).cloned().collect();
        for batch in batches {
            for (c, g, steps, maybe_s) in batch {
                evaluations += 1;
                total_ls_steps += steps;
                if let Some(s) = maybe_s {
                    best_cost = 0;
                    best_genome = Some(g);
                    solved_state = Some(s);
                    break;
                }
                if c < best_cost {
                    best_cost = c;
                    best_genome = Some(g.clone());
                    stagnation_evals = 0;
                } else {
                    stagnation_evals += 1;
                }
                next_pop.push(Individual { genome: g, cost: c });
            }
            if solved_state.is_some() {
                break;
            }
        }
        if solved_state.is_some() {
            break;
        }

        next_pop.sort_by_key(|ind| ind.cost);
        next_pop.truncate(pop_size);

        if config.stagnation_restarts > 0 && stagnation_evals >= config.stagnation_restarts {
            stagnation_evals = 0;
            restarts += 1;
            let buf = &mut buffers_vec[0];
            for ind in next_pop.iter_mut().skip(elite_size) {
                let g = problem.init_genome(&mut buf.rng);
                let s = problem.state_from_genome(&g);
                let c = problem.cost(&s);
                *ind = Individual { genome: g, cost: c };
            }
            next_pop.sort_by_key(|ind| ind.cost);
        }
        pop = next_pop;
    }

    if config.engine.use_rl {
        for buf in &mut buffers_vec {
            buf.agent.sync_with(shared_q);
        }
    }

    let best_state = match solved_state {
        Some(s) => s,
        None => problem.state_from_genome(&best_genome.expect("Población vacía")),
    };
    let solved = best_cost == 0;
    let verified = solved && problem.verify(&best_state);

    MemeticResult {
        best_state,
        best_cost,
        elapsed: start.elapsed(),
        solved,
        stats: MemeticStats {
            evaluations,
            equivalent_generations: (evaluations as f64) / (pop_size as f64),
            restarts,
            total_ls_steps,
            solved_in_init: false,
            verified,
        },
    }
}

pub fn run_memetic_sync<P: MemeticProblem + Sync>(
    problem: &P,
    config: &MemeticConfig,
) -> MemeticResult<P::State> {
    let shared_q = SharedQTable::new();
    run_memetic_sync_with_q(problem, config, &shared_q)
}
