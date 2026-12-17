pub mod compact;
pub mod engine;
pub mod gls;
pub mod memetic;
pub mod metrics;
pub mod profile;
pub mod rl;
pub mod rng;
pub mod sys;
pub mod tabu;
pub mod traits;

pub use compact::{BitSet, CompactGls, FreeSelectIndex, NibbleCounters, PrefixCounts};
pub use engine::{
    repair_state, run_parallel, run_parallel_with_q, run_worker, EngineConfig, SearchResult,
    WorkerBuffers,
};
pub use gls::GlsMemory;
pub use memetic::{
    cycle_crossover_u32, run_memetic_async, run_memetic_async_with_q, run_memetic_sync,
    run_memetic_sync_with_q, MemeticConfig, MemeticResult, MemeticStats,
};
pub use metrics::{
    append_csv_row, log_log_regression, mcnemar_test, summarize, LogLogFit, McNemarResult,
    StatsSummary,
};
pub use profile::SearchProfile;
pub use rl::{encode_state, LocalAgent, SharedQTable, NUM_ACTIONS, NUM_STATES};
pub use rng::FastRng;
pub use sys::{available_ram_bytes, pin_thread_to_core, plan_resources, MemoryPlan};
pub use tabu::TabuMemory;
pub use traits::{MemeticProblem, Problem};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitset_basico_y_count_ones() {
        let mut bs = BitSet::new(130);
        assert_eq!(bs.count_ones(), 0);
        assert!(!bs.get(0));
        assert!(!bs.get(64));
        assert!(!bs.get(129));

        bs.set(0);
        bs.set(63);
        bs.set(64);
        bs.set(129);
        assert!(bs.get(0));
        assert!(bs.get(63));
        assert!(bs.get(64));
        assert!(bs.get(129));
        assert_eq!(bs.count_ones(), 4);
    }

    #[test]
    fn nibble_counters_con_overflow() {
        let mut nc = NibbleCounters::new(16);
        assert_eq!(nc.get(3), 0);
        assert_eq!(nc.overflow_len(), 0);

        for i in 0..20u16 {
            let prev = nc.inc(3);
            assert_eq!(prev, i);
            assert_eq!(nc.get(3), i + 1);
        }
        assert!(nc.overflow_len() > 0);

        for i in (1..=20u16).rev() {
            nc.dec(3);
            assert_eq!(nc.get(3), i - 1);
        }
        assert_eq!(nc.get(3), 0);
    }

    #[test]
    fn prefix_counts_rango() {
        let mut bs = BitSet::new(100);
        for &idx in &[1usize, 2, 10, 63, 64, 99] {
            bs.set(idx);
        }
        let pref = PrefixCounts::from_bitset(&bs);
        assert_eq!(pref.count_ones_in(&bs, 0, 100), 6);
        assert_eq!(pref.count_ones_in(&bs, 0, 10), 2);
        assert_eq!(pref.count_ones_in(&bs, 10, 64), 2);
        assert_eq!(pref.count_ones_in(&bs, 64, 100), 2);
    }

    #[test]
    fn free_select_index_mapeo_exacto() {
        let mut bs = BitSet::new(130);
        let esperados = [0usize, 5, 63, 64, 70, 128, 129];
        for &idx in &esperados {
            bs.set(idx);
        }
        let fsi = FreeSelectIndex::from_free_bitset(bs);
        assert_eq!(fsi.total_free(), esperados.len());
        for (rank, &pos) in esperados.iter().enumerate() {
            assert_eq!(fsi.select(rank), pos);
        }
    }

    #[test]
    fn cycle_crossover_preserva_permutacion() {
        let p1: Vec<u32> = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let p2: Vec<u32> = vec![4, 2, 7, 1, 0, 6, 3, 5];
        let mut child = Vec::new();
        let mut inv_a = Vec::new();
        let mut visited = Vec::new();
        let mut rng = FastRng::new(123);

        cycle_crossover_u32(&p1, &p2, &mut child, &mut inv_a, &mut visited, &mut rng);
        assert_eq!(child.len(), p1.len());

        let mut seen = vec![false; p1.len()];
        for &v in &child {
            assert!((v as usize) < p1.len());
            assert!(!seen[v as usize]);
            seen[v as usize] = true;
        }
    }

    #[test]
    fn metrics_summarize_mcnemar_y_regresion() {
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
        let s = summarize(&xs).expect("summarize debe devolver Some");
        assert!((s.median - 3.0).abs() < 1e-9);
        assert!((s.mean - 3.0).abs() < 1e-9);

        let a = [true, true, true, false, false, true, true, true];
        let b = [true, false, false, false, false, false, false, false];
        let mc = mcnemar_test(&a, &b).expect("mcnemar debe devolver Some");
        assert_eq!(mc.both, 1);
        assert_eq!(mc.neither, 2);
        assert_eq!(mc.only_a, 5);
        assert_eq!(mc.only_b, 0);
        assert!(mc.p_value >= 0.0 && mc.p_value <= 1.0);

        let rx = [10.0, 100.0, 1000.0];
        let ry = [10.0, 100.0, 1000.0];
        let fit = log_log_regression(&rx, &ry).expect("regresión debe devolver Some");
        assert!((fit.slope - 1.0).abs() < 1e-6);
        assert!((fit.r_squared - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rl_encode_state_y_qtable_en_rango() {
        for cost in [1i64, 5, 6, 20, 21, 500] {
            for stag in [0u64, 10, 100] {
                for rig in [0.0f64, 0.5, 0.7, 0.95] {
                    let s = encode_state(cost, stag, rig);
                    assert!(s < NUM_STATES);
                }
            }
        }
        let q = SharedQTable::new();
        assert_eq!(q.total_decisions(), 0);
        let (table, visits) = q.snapshot();
        assert_eq!(table.len(), NUM_STATES);
        assert_eq!(visits.len(), NUM_STATES);
        assert_eq!(table[0].len(), NUM_ACTIONS);
    }
}
