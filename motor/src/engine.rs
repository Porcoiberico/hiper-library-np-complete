use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::gls::GlsMemory;
use crate::profile::SearchProfile;
use crate::rl::{encode_state, LocalAgent, SharedQTable, NUM_ACTIONS};
use crate::rng::FastRng;
use crate::sys::pin_thread_to_core;
use crate::tabu::TabuMemory;
use crate::traits::Problem;

/// Buffers reutilizables por hilo: cero reservas en heap dentro del bucle crítico.
pub struct WorkerBuffers {
    pub rng: FastRng,
    pub tabu: TabuMemory,
    pub gls: GlsMemory,
    pub agent: LocalAgent,
}

impl WorkerBuffers {
    pub fn new(seed: u64, free_size: usize, tabu_capacity: usize) -> Self {
        Self {
            rng: FastRng::new(seed),
            tabu: TabuMemory::new(tabu_capacity, free_size),
            gls: GlsMemory::new(),
            agent: LocalAgent::new(),
        }
    }
}

/// Parámetros globales del motor de búsqueda local y control RL.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub num_workers: usize,
    pub max_steps: u64,
    pub macro_block_steps: u64,
    pub probes_per_step: usize,
    pub tabu_capacity: usize,
    pub stagnation_limit: u64,
    pub seed: u64,
    pub sync_every_blocks: u64,
    pub portfolio: [SearchProfile; 5],
    /// `true` activa la hiperheurística RL (Q-Learning + UCB1); `false` fija `static_action` (A/B).
    pub use_rl: bool,
    pub static_action: usize,
    /// Frecuencia de lectura del indicador atómico `AtomicBool` y del timeout.
    pub check_stop_every: u64,
    /// Ancla cada hilo trabajador a un núcleo lógico (First-Touch) cuando hay > 1 hilo.
    pub pin_threads: bool,
    /// `false` evita clonar el estado completo en cada mejora intermedia (útil en escalas ultra-masivas).
    pub save_best_snapshots: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            num_workers: 4,
            max_steps: 200_000,
            macro_block_steps: 256,
            probes_per_step: 16,
            tabu_capacity: 16_384,
            stagnation_limit: 64,
            seed: 42,
            sync_every_blocks: 8,
            portfolio: SearchProfile::default_portfolio(),
            use_rl: true,
            static_action: 1, // Balanceado
            check_stop_every: 64,
            pin_threads: true,
            save_best_snapshots: true,
        }
    }
}

/// Resultado de un trabajador o de la ejecución multi-hilo independiente.
#[derive(Debug)]
pub struct SearchResult<S> {
    pub best_state: S,
    pub best_cost: i64,
    pub steps_done: u64,
    pub elapsed: Duration,
    pub solved: bool,
    pub verified: bool,
}

/// Reparación local First-Improvement (Tabú + GLS + VNS opcional + Q-Learning/UCB1).
/// `on_improve` se monomorfiza en tiempo de compilación (cero coste de llamada virtual).
#[allow(clippy::too_many_arguments)]
pub fn repair_state<P: Problem, F: FnMut(&P::State, i64)>(
    problem: &P,
    state: &mut P::State,
    current_cost: &mut i64,
    global_best_cost: i64,
    max_steps: u64,
    config: &EngineConfig,
    buffers: &mut WorkerBuffers,
    shared_q: &SharedQTable,
    stop_flag: &AtomicBool,
    deadline: Option<Instant>,
    mut on_improve: F,
) -> u64 {
    if *current_cost == 0 {
        on_improve(state, 0);
        stop_flag.store(true, Ordering::Relaxed);
        return 0;
    }

    let rigidity = problem.rigidity();
    let check_every = config.check_stop_every.max(1);
    let mut best_local_cost = *current_cost;
    let mut record_cost = (*current_cost).min(global_best_cost);
    let mut step: u64 = 0;
    let mut stagnation: u64 = 0;
    let mut block_idx: u64 = 0;

    if config.use_rl && !buffers.agent.has_synced() {
        buffers.agent.try_sync_with(shared_q);
    }

    while step < max_steps && !stop_flag.load(Ordering::Relaxed) {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                break;
            }
        }

        let rl_state = encode_state(*current_cost, stagnation, rigidity);
        let action = if config.use_rl {
            buffers.agent.select_action(rl_state, &mut buffers.rng)
        } else {
            config.static_action.min(NUM_ACTIONS - 1)
        };
        let profile = config.portfolio[action];

        if let Some(evap) = profile.evaporate_factor {
            buffers.gls.evaporate(evap);
        }

        let block_start = Instant::now();
        let cost_at_block_start = *current_cost;
        let record_at_block_start = record_cost;
        let block_end = (step + config.macro_block_steps.max(1)).min(max_steps);

        while step < block_end {
            step += 1;

            if step % check_every == 0 {
                if stop_flag.load(Ordering::Relaxed) {
                    return step;
                }
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return step;
                    }
                }
            }

            if profile.enable_compound_moves && (step & 31) == 0 {
                if let Some(delta) = problem.try_compound_move(state, &mut buffers.rng) {
                    *current_cost += delta;
                    if *current_cost < best_local_cost {
                        best_local_cost = *current_cost;
                        if *current_cost < record_cost {
                            record_cost = *current_cost;
                        }
                        stagnation = 0;
                        on_improve(state, *current_cost);

                        if *current_cost == 0 {
                            if config.use_rl {
                                let next_rl = encode_state(0, 0, rigidity);
                                let dt_ms = block_start.elapsed().as_secs_f64() * 1000.0;
                                buffers.agent.update(
                                    rl_state,
                                    action,
                                    next_rl,
                                    cost_at_block_start,
                                    record_at_block_start,
                                    dt_ms,
                                    true,
                                );
                                buffers.agent.sync_with(shared_q);
                            }
                            stop_flag.store(true, Ordering::Relaxed);
                            return step;
                        }
                    } else {
                        stagnation += 1;
                    }
                    continue;
                }
            }

            let mut chosen_move: Option<P::Move> = None;
            let mut chosen_delta: i64 = 0;
            let mut chosen_aug: f64 = f64::INFINITY;
            let mut chosen_tabu_key: Option<u64> = None;

            for _ in 0..config.probes_per_step {
                let Some(mov) =
                    problem.propose_move(state, profile.directed_prob, &mut buffers.rng)
                else {
                    continue;
                };

                let delta = problem.eval_delta(state, mov);
                let tabu_key = problem.tabu_key(state, mov);
                let is_tabu = match tabu_key {
                    Some(k) => buffers.tabu.is_tabu(k, step),
                    None => false,
                };
                let aspiration = (*current_cost + delta) < best_local_cost;

                if is_tabu && !aspiration {
                    continue;
                }

                let gls_delta = if profile.lambda_pen > 0.0 {
                    profile.lambda_pen * problem.gls_delta(state, mov, &buffers.gls)
                } else {
                    0.0
                };
                let aug = (delta as f64) + gls_delta;

                if aug < chosen_aug {
                    chosen_aug = aug;
                    chosen_delta = delta;
                    chosen_move = Some(mov);
                    chosen_tabu_key = tabu_key;

                    // First-improvement inmediato si mejora sin penalización en contra.
                    if delta < 0 && gls_delta <= 0.0 {
                        break;
                    }
                }
            }

            if let Some(mov) = chosen_move {
                if let Some(k) = chosen_tabu_key {
                    buffers
                        .tabu
                        .forbid(k, step, profile.tabu_factor, &mut buffers.rng);
                }
                problem.apply_move(state, mov);
                *current_cost += chosen_delta;

                if *current_cost < best_local_cost {
                    best_local_cost = *current_cost;
                    if *current_cost < record_cost {
                        record_cost = *current_cost;
                    }
                    stagnation = 0;
                    on_improve(state, *current_cost);

                    if *current_cost == 0 {
                        if config.use_rl {
                            let next_rl = encode_state(0, 0, rigidity);
                            let dt_ms = block_start.elapsed().as_secs_f64() * 1000.0;
                            buffers.agent.update(
                                rl_state,
                                action,
                                next_rl,
                                cost_at_block_start,
                                record_at_block_start,
                                dt_ms,
                                true,
                            );
                            buffers.agent.sync_with(shared_q);
                        }
                        stop_flag.store(true, Ordering::Relaxed);
                        return step;
                    }
                } else {
                    stagnation += 1;
                }
            } else {
                stagnation += 1;
            }

            if stagnation > 0 && stagnation % config.stagnation_limit == 0 {
                problem.penalize_stagnation(state, &mut buffers.gls, &mut buffers.rng);
            }
        }

        if config.use_rl {
            let dt_ms = block_start.elapsed().as_secs_f64() * 1000.0;
            let next_rl_state = encode_state(*current_cost, stagnation, rigidity);
            let delta_cost = cost_at_block_start - *current_cost;
            let delta_record = record_at_block_start - record_cost;

            buffers.agent.update(
                rl_state,
                action,
                next_rl_state,
                delta_cost,
                delta_record,
                dt_ms,
                false,
            );

            block_idx += 1;
            if config.sync_every_blocks > 0 && block_idx % config.sync_every_blocks == 0 {
                buffers.agent.try_sync_with(shared_q);
            }
        }
    }

    step
}

fn run_worker_inner<P: Problem>(
    problem: &P,
    config: &EngineConfig,
    buffers: &mut WorkerBuffers,
    shared_q: &SharedQTable,
    stop_flag: &AtomicBool,
    do_verify: bool,
) -> Option<SearchResult<P::State>> {
    let start_total = Instant::now();
    let mut state = problem.init_state_cancellable(&mut buffers.rng, stop_flag)?;
    let mut current_cost = problem.cost(&state);

    if current_cost == 0 {
        stop_flag.store(true, Ordering::Relaxed);
        let verified = do_verify && problem.verify(&state);
        return Some(SearchResult {
            best_state: state,
            best_cost: 0,
            steps_done: 0,
            elapsed: start_total.elapsed(),
            solved: true,
            verified,
        });
    }

    let mut best_cost = current_cost;
    let mut best_state: Option<P::State> = None;

    let steps_done = repair_state(
        problem,
        &mut state,
        &mut current_cost,
        best_cost,
        config.max_steps,
        config,
        buffers,
        shared_q,
        stop_flag,
        None,
        |s, new_cost| {
            if new_cost < best_cost {
                best_cost = new_cost;
                if new_cost > 0 && config.save_best_snapshots {
                    best_state = Some(s.clone());
                }
            }
        },
    );

    if config.use_rl {
        buffers.agent.sync_with(shared_q);
    }

    let (final_state, reported_cost) = if current_cost == 0 {
        (state, 0)
    } else if let Some(bs) = best_state {
        (bs, best_cost)
    } else {
        (state, current_cost)
    };
    let solved = reported_cost == 0;
    let verified = solved && do_verify && problem.verify(&final_state);

    Some(SearchResult {
        best_state: final_state,
        best_cost: reported_cost,
        steps_done,
        elapsed: start_total.elapsed(),
        solved,
        verified,
    })
}

/// Ejecuta un trabajador completo de trayectoria única (ideal para escalas ultra-masivas como `10^9`).
pub fn run_worker<P: Problem>(
    problem: &P,
    config: &EngineConfig,
    buffers: &mut WorkerBuffers,
    shared_q: &SharedQTable,
    stop_flag: &AtomicBool,
) -> SearchResult<P::State> {
    let start_total = Instant::now();
    let mut state = problem.init_state(&mut buffers.rng);
    let mut current_cost = problem.cost(&state);

    if current_cost == 0 {
        stop_flag.store(true, Ordering::Relaxed);
        let verified = problem.verify(&state);
        return SearchResult {
            best_state: state,
            best_cost: 0,
            steps_done: 0,
            elapsed: start_total.elapsed(),
            solved: true,
            verified,
        };
    }

    let mut best_cost = current_cost;
    let mut best_state: Option<P::State> = None;

    let steps_done = repair_state(
        problem,
        &mut state,
        &mut current_cost,
        best_cost,
        config.max_steps,
        config,
        buffers,
        shared_q,
        stop_flag,
        None,
        |s, new_cost| {
            if new_cost < best_cost {
                best_cost = new_cost;
                if new_cost > 0 && config.save_best_snapshots {
                    best_state = Some(s.clone());
                }
            }
        },
    );

    if config.use_rl {
        buffers.agent.sync_with(shared_q);
    }

    let (final_state, reported_cost) = if current_cost == 0 {
        (state, 0)
    } else if let Some(bs) = best_state {
        (bs, best_cost)
    } else {
        (state, current_cost)
    };
    let solved = reported_cost == 0;
    let verified = solved && problem.verify(&final_state);

    SearchResult {
        best_state: final_state,
        best_cost: reported_cost,
        steps_done,
        elapsed: start_total.elapsed(),
        solved,
        verified,
    }
}

/// Lanza `num_workers` trayectorias en paralelo compartiendo `problem` y una `SharedQTable` externa.
/// Verifica matemáticamente solo la solución ganadora.
pub fn run_parallel_with_q<P: Problem + Sync>(
    problem: &P,
    config: &EngineConfig,
    shared_q: &SharedQTable,
) -> SearchResult<P::State> {
    let workers = config.num_workers.max(1);
    let stop_flag = AtomicBool::new(false);
    let free_size = problem.free_size();
    let start = Instant::now();

    if workers == 1 {
        let mut buffers = WorkerBuffers::new(config.seed, free_size, config.tabu_capacity);
        let mut res = run_worker(problem, config, &mut buffers, shared_q, &stop_flag);
        res.elapsed = start.elapsed();
        return res;
    }

    let results: Vec<Option<SearchResult<P::State>>> = thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|wid| {
                let stop_ref = &stop_flag;
                scope.spawn(move || {
                    if config.pin_threads {
                        let _ = pin_thread_to_core(wid);
                    }
                    let worker_seed = config
                        .seed
                        .wrapping_add((wid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut buffers =
                        WorkerBuffers::new(worker_seed, free_size, config.tabu_capacity);
                    run_worker_inner(problem, config, &mut buffers, shared_q, stop_ref, false)
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|h| h.join().expect("El hilo trabajador falló"))
            .collect()
    });

    let mut best = results
        .into_iter()
        .flatten()
        .min_by_key(|r| r.best_cost)
        .expect("Debe existir al menos un resultado");
    best.verified = best.best_cost == 0 && problem.verify(&best.best_state);
    best.elapsed = start.elapsed();
    best
}

pub fn run_parallel<P: Problem + Sync>(
    problem: &P,
    config: &EngineConfig,
) -> SearchResult<P::State> {
    let shared_q = SharedQTable::new();
    run_parallel_with_q(problem, config, &shared_q)
}
