use std::collections::HashMap;
use std::env;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use motor::{
    append_csv_row, available_ram_bytes, cycle_crossover_u32, log_log_regression, mcnemar_test,
    plan_resources, run_memetic_async_with_q, run_memetic_sync_with_q, run_parallel_with_q,
    summarize, BitSet, EngineConfig, FastRng, FreeSelectIndex, GlsMemory, MemeticConfig,
    MemeticProblem, NibbleCounters, PrefixCounts, Problem, SearchProfile, SharedQTable,
    NUM_ACTIONS, NUM_STATES,
};

fn validate_n(n: usize, label: &str) -> Result<(), String> {
    if n == 2 || n == 3 {
        return Err(format!(
            "N-Reinas no tiene solución para N={} ({} debe estar en [4, {}])",
            n,
            label,
            u32::MAX
        ));
    }
    if n < 4 || n > (u32::MAX as usize) {
        return Err(format!(
            "{} debe estar en [4, {}] (recibido {})",
            label,
            u32::MAX,
            n
        ));
    }
    Ok(())
}

struct NReinas {
    n: usize,
    k_target: usize,
    attempts_used: usize,
    fixed_queens: Vec<(u32, u32)>,
    free_cols: Vec<u32>,
    free_rows: Vec<u32>,
    free_col_index: FreeSelectIndex,
    row_used: BitSet,
    d1_used: BitSet,
    d2_used: BitSet,
    row_prefix: PrefixCounts,
    d1_prefix: PrefixCounts,
    d2_prefix: PrefixCounts,
    mrv_order: Vec<u32>,
    preproc_elapsed: Duration,
}

#[derive(Clone)]
struct NReinasState {
    perm: Vec<u32>,
    inv_perm: Vec<u32>,
    d1_counts: NibbleCounters,
    d2_counts: NibbleCounters,
    cost: i64,
    conf_list: Vec<u32>,
    pos_in_conf: Vec<u32>,
}

impl NReinas {
    fn generate_single(
        n: usize,
        k: usize,
        seed: u64,
    ) -> (Vec<(u32, u32)>, BitSet, BitSet, BitSet, BitSet) {
        let mut rng = FastRng::new(seed);
        let nm1 = n - 1;
        let num_diags = 2 * n - 1;

        let mut col_order: Vec<u32> = (0..n as u32).collect();
        for i in (1..n).rev() {
            let j = rng.next_usize(i + 1);
            col_order.swap(i, j);
        }

        let mut avail_rows: Vec<u32> = (0..n as u32).collect();
        let mut col_used = BitSet::new(n);
        let mut row_used = BitSet::new(n);
        let mut d1_used = BitSet::new(num_diags);
        let mut d2_used = BitSet::new(num_diags);
        let mut fixed_queens = Vec::with_capacity(k);

        let exhaustive_limit = if (k as u64) * 10 > (n as u64) * 8 && n <= 20_000 {
            1024
        } else {
            256
        };

        for &col_u32 in &col_order {
            if fixed_queens.len() >= k {
                break;
            }
            let c = col_u32 as usize;
            let rem = avail_rows.len();
            let mut chosen_pos: Option<usize> = None;

            let probes = rem.min(64);
            for _ in 0..probes {
                let pos = rng.next_usize(rem);
                let r = avail_rows[pos] as usize;
                if !d1_used.get(r + c) && !d2_used.get(r + nm1 - c) {
                    chosen_pos = Some(pos);
                    break;
                }
            }
            if chosen_pos.is_none() && rem <= exhaustive_limit {
                for (pos, &r_u32) in avail_rows.iter().enumerate() {
                    let r = r_u32 as usize;
                    if !d1_used.get(r + c) && !d2_used.get(r + nm1 - c) {
                        chosen_pos = Some(pos);
                        break;
                    }
                }
            }

            if let Some(pos) = chosen_pos {
                let r_u32 = avail_rows.swap_remove(pos);
                let r = r_u32 as usize;
                col_used.set(c);
                row_used.set(r);
                d1_used.set(r + c);
                d2_used.set(r + nm1 - c);
                fixed_queens.push((r_u32, col_u32));
            }
        }

        (fixed_queens, col_used, row_used, d1_used, d2_used)
    }

    fn generate(n: usize, k_target: usize, seed: u64) -> Result<Self, String> {
        validate_n(n, "N")?;
        let k = k_target.min(n);
        let t0 = Instant::now();
        let nm1 = n - 1;

        let max_attempts = if n <= 20_000 {
            64
        } else if n <= 200_000 {
            4
        } else {
            1
        };

        let mut best_attempt = Self::generate_single(n, k, seed);
        let mut attempts_used = 1usize;

        while best_attempt.0.len() < k && attempts_used < max_attempts {
            let derived_seed =
                seed.wrapping_add((attempts_used as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let cand = Self::generate_single(n, k, derived_seed);
            attempts_used += 1;
            if cand.0.len() > best_attempt.0.len() {
                best_attempt = cand;
            }
        }

        let (fixed_queens, col_used, row_used, d1_used, d2_used) = best_attempt;

        let mut free_col_bits = BitSet::new(n);
        let mut free_cols = Vec::with_capacity(n - fixed_queens.len());
        let mut free_rows = Vec::with_capacity(n - fixed_queens.len());
        for i in 0..n {
            if !col_used.get(i) {
                free_col_bits.set(i);
                free_cols.push(i as u32);
            }
            if !row_used.get(i) {
                free_rows.push(i as u32);
            }
        }
        let free_col_index = FreeSelectIndex::from_free_bitset(free_col_bits);

        let row_prefix = PrefixCounts::from_bitset(&row_used);
        let d1_prefix = PrefixCounts::from_bitset(&d1_used);
        let d2_prefix = PrefixCounts::from_bitset(&d2_used);

        let mut packed_mrv = Vec::with_capacity(free_cols.len());
        for (i, &c_u32) in free_cols.iter().enumerate() {
            let c = c_u32 as usize;
            let d1_forb = d1_prefix.count_ones_in(&d1_used, c, c + n);
            let d2_forb = d2_prefix.count_ones_in(&d2_used, nm1 - c, nm1 - c + n);
            let est_score = (2 * n).saturating_sub(d1_forb + d2_forb) as u64;
            packed_mrv.push((est_score << 32) | (i as u64));
        }
        packed_mrv.sort_unstable();
        let mrv_order: Vec<u32> = packed_mrv
            .into_iter()
            .map(|p| (p & 0xFFFF_FFFF) as u32)
            .collect();

        Ok(Self {
            n,
            k_target: k,
            attempts_used,
            fixed_queens,
            free_cols,
            free_rows,
            free_col_index,
            row_used,
            d1_used,
            d2_used,
            row_prefix,
            d1_prefix,
            d2_prefix,
            mrv_order,
            preproc_elapsed: t0.elapsed(),
        })
    }

    fn domain_memory_bytes(&self) -> usize {
        self.row_used.memory_bytes()
            + self.d1_used.memory_bytes()
            + self.d2_used.memory_bytes()
            + self.row_prefix.memory_bytes()
            + self.d1_prefix.memory_bytes()
            + self.d2_prefix.memory_bytes()
            + self.free_col_index.memory_bytes()
    }

    fn shared_memory_bytes(&self) -> usize {
        self.domain_memory_bytes()
            + self.fixed_queens.len() * std::mem::size_of::<(u32, u32)>()
            + self.free_cols.len() * std::mem::size_of::<u32>()
            + self.free_rows.len() * std::mem::size_of::<u32>()
            + self.mrv_order.len() * std::mem::size_of::<u32>()
    }

    #[inline]
    fn pair_delta(
        counts: &NibbleCounters,
        old_a: usize,
        old_b: usize,
        new_a: usize,
        new_b: usize,
    ) -> i64 {
        let rem = if old_a == old_b {
            let k = counts.get(old_a) as i64;
            3 - 2 * k
        } else {
            (1 - counts.get(old_a) as i64) + (1 - counts.get(old_b) as i64)
        };
        let add = if new_a == new_b {
            let m = counts.get(new_a) as i64;
            2 * m + 1
        } else {
            (counts.get(new_a) as i64) + (counts.get(new_b) as i64)
        };
        rem + add
    }

    #[inline]
    fn is_conflicted(&self, state: &NReinasState, i: usize) -> bool {
        let c = self.free_cols[i] as usize;
        let r = self.free_rows[state.perm[i] as usize] as usize;
        state.d1_counts.get(r + c) > 1 || state.d2_counts.get(r + (self.n - 1) - c) > 1
    }

    #[inline]
    fn set_conf(&self, state: &mut NReinasState, i: usize) {
        let conflicted = self.is_conflicted(state, i);
        let pos = state.pos_in_conf[i];
        if conflicted {
            if pos == u32::MAX {
                state.pos_in_conf[i] = state.conf_list.len() as u32;
                state.conf_list.push(i as u32);
            }
        } else if pos != u32::MAX {
            let p = pos as usize;
            if let Some(last) = state.conf_list.pop() {
                if p < state.conf_list.len() {
                    state.conf_list[p] = last;
                    state.pos_in_conf[last as usize] = p as u32;
                }
            }
            state.pos_in_conf[i] = u32::MAX;
        }
    }

    fn rebuild_conf(&self, state: &mut NReinasState) {
        state.conf_list.clear();
        state.pos_in_conf.fill(u32::MAX);
        for i in 0..self.free_cols.len() {
            if self.is_conflicted(state, i) {
                state.pos_in_conf[i] = state.conf_list.len() as u32;
                state.conf_list.push(i as u32);
            }
        }
    }

    fn rebuild_conf_cancellable(&self, state: &mut NReinasState, stop_flag: &AtomicBool) -> bool {
        state.conf_list.clear();
        state.pos_in_conf.fill(u32::MAX);
        for i in 0..self.free_cols.len() {
            if (i & 1023) == 0 && stop_flag.load(Ordering::Relaxed) {
                return false;
            }
            if self.is_conflicted(state, i) {
                state.pos_in_conf[i] = state.conf_list.len() as u32;
                state.conf_list.push(i as u32);
            }
        }
        true
    }

    fn swap_raw(&self, state: &mut NReinasState, i: usize, j: usize) -> i64 {
        let delta = self.eval_delta(state, (i as u32, j as u32));
        let ri = state.perm[i] as usize;
        let rj = state.perm[j] as usize;
        let c1 = self.free_cols[i] as usize;
        let c2 = self.free_cols[j] as usize;
        let r1 = self.free_rows[ri] as usize;
        let r2 = self.free_rows[rj] as usize;
        let nm1 = self.n - 1;

        state.d1_counts.dec(r1 + c1);
        state.d1_counts.dec(r2 + c2);
        state.d1_counts.inc(r2 + c1);
        state.d1_counts.inc(r1 + c2);

        state.d2_counts.dec(r1 + nm1 - c1);
        state.d2_counts.dec(r2 + nm1 - c2);
        state.d2_counts.inc(r2 + nm1 - c1);
        state.d2_counts.inc(r1 + nm1 - c2);

        state.perm[i] = rj as u32;
        state.perm[j] = ri as u32;
        state.inv_perm[ri] = j as u32;
        state.inv_perm[rj] = i as u32;
        state.cost += delta;
        delta
    }
}

impl Problem for NReinas {
    type State = NReinasState;
    type Move = (u32, u32);

    fn free_size(&self) -> usize {
        self.free_cols.len()
    }

    fn rigidity(&self) -> f64 {
        (self.fixed_queens.len() as f64) / (self.n as f64)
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
        if i == j {
            return 0;
        }
        let c1 = self.free_cols[i] as usize;
        let c2 = self.free_cols[j] as usize;
        let r1 = self.free_rows[state.perm[i] as usize] as usize;
        let r2 = self.free_rows[state.perm[j] as usize] as usize;
        let nm1 = self.n - 1;

        let d1_delta = Self::pair_delta(&state.d1_counts, r1 + c1, r2 + c2, r2 + c1, r1 + c2);
        let d2_delta = Self::pair_delta(
            &state.d2_counts,
            r1 + nm1 - c1,
            r2 + nm1 - c2,
            r2 + nm1 - c1,
            r1 + nm1 - c2,
        );
        d1_delta + d2_delta
    }

    fn apply_move(&self, state: &mut Self::State, mov: Self::Move) {
        let i = mov.0 as usize;
        let j = mov.1 as usize;
        if i == j {
            return;
        }
        let both_stale = state.pos_in_conf[i] == u32::MAX && state.pos_in_conf[j] == u32::MAX;
        let _ = self.swap_raw(state, i, j);
        self.set_conf(state, i);
        self.set_conf(state, j);

        if state.cost > 0 && (state.conf_list.is_empty() || both_stale) {
            self.rebuild_conf(state);
        }
    }

    fn propose_move(
        &self,
        state: &Self::State,
        directed_prob: f64,
        rng: &mut FastRng,
    ) -> Option<Self::Move> {
        let l = self.free_cols.len();
        if l < 2 {
            return None;
        }

        let mut i: Option<usize> = None;
        if !state.conf_list.is_empty() {
            for _ in 0..4 {
                let cand = state.conf_list[rng.next_usize(state.conf_list.len())] as usize;
                if self.is_conflicted(state, cand) {
                    i = Some(cand);
                    break;
                }
            }
        }
        let i = i.unwrap_or_else(|| rng.next_usize(l));

        if rng.next_f64() < directed_prob {
            if state.conf_list.len() > 1 && rng.next_usize(4) == 0 {
                let mut j = state.conf_list[rng.next_usize(state.conf_list.len())] as usize;
                if j == i {
                    j = state.conf_list[(rng.next_usize(state.conf_list.len() - 1) + 1)
                        % state.conf_list.len()] as usize;
                }
                if j != i {
                    return Some((i as u32, j as u32));
                }
            }

            let c_i = self.free_cols[i] as usize;
            let ri = state.perm[i] as usize;
            let nm1 = self.n - 1;
            let mut best_j = None;
            let mut best_hits = u16::MAX;

            for _ in 0..8 {
                let r_idx = rng.next_usize(l);
                if r_idx == ri {
                    continue;
                }
                let r = self.free_rows[r_idx] as usize;
                let hits = state.d1_counts.get(r + c_i) + state.d2_counts.get(r + nm1 - c_i);
                if hits < best_hits {
                    best_hits = hits;
                    best_j = Some(state.inv_perm[r_idx] as usize);
                    if hits == 0 {
                        break;
                    }
                }
            }

            if let Some(j) = best_j {
                return Some((i as u32, j as u32));
            }
        }

        let mut j = rng.next_usize(l - 1);
        if j >= i {
            j += 1;
        }
        Some((i as u32, j as u32))
    }

    #[inline]
    fn tabu_key(&self, _state: &Self::State, mov: Self::Move) -> Option<u64> {
        let (a, b) = if mov.0 < mov.1 {
            (mov.0, mov.1)
        } else {
            (mov.1, mov.0)
        };
        Some(((a as u64) << 32) | (b as u64))
    }

    #[inline]
    fn gls_delta(&self, state: &Self::State, mov: Self::Move, gls: &GlsMemory) -> f64 {
        let i = mov.0 as usize;
        let j = mov.1 as usize;
        let c1 = self.free_cols[i] as usize;
        let c2 = self.free_cols[j] as usize;
        let r1 = self.free_rows[state.perm[i] as usize] as usize;
        let r2 = self.free_rows[state.perm[j] as usize] as usize;
        let nm1 = self.n - 1;
        let d2_tag = 1u64 << 32;

        let leaving = gls.get((r1 + c1) as u64)
            + gls.get((r2 + c2) as u64)
            + gls.get(d2_tag | ((r1 + nm1 - c1) as u64))
            + gls.get(d2_tag | ((r2 + nm1 - c2) as u64));
        let entering = gls.get((r2 + c1) as u64)
            + gls.get((r1 + c2) as u64)
            + gls.get(d2_tag | ((r2 + nm1 - c1) as u64))
            + gls.get(d2_tag | ((r1 + nm1 - c2) as u64));
        entering - leaving
    }

    fn penalize_stagnation(&self, state: &Self::State, gls: &mut GlsMemory, rng: &mut FastRng) {
        if state.conf_list.is_empty() {
            return;
        }
        let nm1 = self.n - 1;
        let d2_tag = 1u64 << 32;
        let samples = state.conf_list.len().min(8);
        for _ in 0..samples {
            let i = state.conf_list[rng.next_usize(state.conf_list.len())] as usize;
            let c = self.free_cols[i] as usize;
            let r = self.free_rows[state.perm[i] as usize] as usize;
            let d1 = r + c;
            let d2 = r + nm1 - c;
            if state.d1_counts.get(d1) > 1 {
                gls.add(d1 as u64, 1.0);
            }
            if state.d2_counts.get(d2) > 1 {
                gls.add(d2_tag | (d2 as u64), 1.0);
            }
        }
    }

    fn try_compound_move(&self, state: &mut Self::State, rng: &mut FastRng) -> Option<i64> {
        let l = self.free_cols.len();
        if l < 3 || state.conf_list.is_empty() {
            return None;
        }
        let i = state.conf_list[rng.next_usize(state.conf_list.len())] as usize;
        let mut j = rng.next_usize(l - 1);
        if j >= i {
            j += 1;
        }
        let mut k = rng.next_usize(l);
        while k == i || k == j {
            k = rng.next_usize(l);
        }

        let d1 = self.swap_raw(state, i, j);
        let d2 = self.swap_raw(state, j, k);
        let total = d1 + d2;

        if total < 0 || (total == 0 && rng.next_usize(5) == 0) {
            self.set_conf(state, i);
            self.set_conf(state, j);
            self.set_conf(state, k);
            if state.cost > 0 && state.conf_list.is_empty() {
                self.rebuild_conf(state);
            }
            Some(total)
        } else {
            let _ = self.swap_raw(state, j, k);
            let _ = self.swap_raw(state, i, j);
            None
        }
    }

    fn verify(&self, state: &Self::State) -> bool {
        let l = self.free_cols.len();
        if l != self.free_rows.len()
            || l.saturating_add(self.fixed_queens.len()) != self.n
            || state.perm.len() != l
            || self.free_col_index.total_free() != l
        {
            return false;
        }
        let nm1 = self.n - 1;
        let num_diags = 2 * self.n - 1;
        let mut row_seen = BitSet::new(self.n);
        let mut col_seen = BitSet::new(self.n);
        let mut d1_seen = BitSet::new(num_diags);
        let mut d2_seen = BitSet::new(num_diags);

        for &(r_u32, c_u32) in &self.fixed_queens {
            let r = r_u32 as usize;
            let c = c_u32 as usize;
            let d1 = r + c;
            let d2 = r + nm1 - c;
            if row_seen.get(r) || col_seen.get(c) || d1_seen.get(d1) || d2_seen.get(d2) {
                return false;
            }
            row_seen.set(r);
            col_seen.set(c);
            d1_seen.set(d1);
            d2_seen.set(d2);
        }

        for (i, &r_idx_u32) in state.perm.iter().enumerate() {
            let r_idx = r_idx_u32 as usize;
            if r_idx >= l {
                return false;
            }
            let c = self.free_col_index.select(i);
            if c != self.free_cols[i] as usize {
                return false;
            }
            let r = self.free_rows[r_idx] as usize;
            let d1 = r + c;
            let d2 = r + nm1 - c;
            if row_seen.get(r) || col_seen.get(c) || d1_seen.get(d1) || d2_seen.get(d2) {
                return false;
            }
            row_seen.set(r);
            col_seen.set(c);
            d1_seen.set(d1);
            d2_seen.set(d2);
        }

        row_seen.count_ones() == self.n && col_seen.count_ones() == self.n
    }
}

impl MemeticProblem for NReinas {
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
        let l = self.free_cols.len();
        let nm1 = self.n - 1;
        let num_diags = 2 * self.n - 1;

        let mut d1_counts = NibbleCounters::new(num_diags);
        let mut d2_counts = NibbleCounters::new(num_diags);
        for (idx, &(r_u32, c_u32)) in self.fixed_queens.iter().enumerate() {
            if (idx & 4095) == 0 && stop_flag.load(Ordering::Relaxed) {
                return None;
            }
            let r = r_u32 as usize;
            let c = c_u32 as usize;
            d1_counts.inc(r + c);
            d2_counts.inc(r + nm1 - c);
        }

        let mut perm = vec![0u32; l];
        let mut avail_rows: Vec<u32> = (0..l as u32).collect();

        for (step, &col_idx_u32) in self.mrv_order.iter().enumerate() {
            if (step & 1023) == 0 && stop_flag.load(Ordering::Relaxed) {
                return None;
            }
            let col_idx = col_idx_u32 as usize;
            let c = self.free_cols[col_idx] as usize;
            let rem = avail_rows.len();

            let mut best_pos = 0;
            let mut best_hits = u16::MAX;

            if rem <= 256 {
                for (pos, &r_idx_u32) in avail_rows.iter().enumerate() {
                    let r = self.free_rows[r_idx_u32 as usize] as usize;
                    let hits = d1_counts.get(r + c) + d2_counts.get(r + nm1 - c);
                    if hits < best_hits {
                        best_hits = hits;
                        best_pos = pos;
                        if hits == 0 {
                            break;
                        }
                    }
                }
            } else {
                for _ in 0..32 {
                    let pos = rng.next_usize(rem);
                    let r = self.free_rows[avail_rows[pos] as usize] as usize;
                    let hits = d1_counts.get(r + c) + d2_counts.get(r + nm1 - c);
                    if hits < best_hits {
                        best_hits = hits;
                        best_pos = pos;
                        if hits == 0 {
                            break;
                        }
                    }
                }
            }

            let r_idx_u32 = avail_rows.swap_remove(best_pos);
            let r = self.free_rows[r_idx_u32 as usize] as usize;
            perm[col_idx] = r_idx_u32;
            d1_counts.inc(r + c);
            d2_counts.inc(r + nm1 - c);
        }

        Some(perm)
    }

    fn crossover(
        &self,
        parent_a: &Self::Genome,
        parent_b: &Self::Genome,
        rng: &mut FastRng,
    ) -> Self::Genome {
        let mut child = Vec::with_capacity(parent_a.len());
        let mut inv_a = Vec::with_capacity(parent_a.len());
        let mut visited = Vec::with_capacity(parent_a.len());
        cycle_crossover_u32(parent_a, parent_b, &mut child, &mut inv_a, &mut visited, rng);
        child
    }

    fn mutate(&self, genome: &mut Self::Genome, rng: &mut FastRng) {
        let l = genome.len();
        if l < 2 {
            return;
        }
        let a = rng.next_usize(l);
        let mut b = rng.next_usize(l - 1);
        if b >= a {
            b += 1;
        }
        genome.swap(a, b);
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
        let l = self.free_cols.len();
        let nm1 = self.n - 1;
        let num_diags = 2 * self.n - 1;
        let mut d1_counts = NibbleCounters::new(num_diags);
        let mut d2_counts = NibbleCounters::new(num_diags);

        for (idx, &(r_u32, c_u32)) in self.fixed_queens.iter().enumerate() {
            if (idx & 4095) == 0 && stop_flag.load(Ordering::Relaxed) {
                return None;
            }
            let r = r_u32 as usize;
            let c = c_u32 as usize;
            d1_counts.inc(r + c);
            d2_counts.inc(r + nm1 - c);
        }

        let mut inv_perm = vec![0u32; l];
        let mut cost: i64 = 0;
        for (i, &r_idx_u32) in genome.iter().enumerate() {
            if (i & 1023) == 0 && stop_flag.load(Ordering::Relaxed) {
                return None;
            }
            let r_idx = r_idx_u32 as usize;
            let c = self.free_cols[i] as usize;
            let r = self.free_rows[r_idx] as usize;
            cost += d1_counts.inc(r + c) as i64;
            cost += d2_counts.inc(r + nm1 - c) as i64;
            inv_perm[r_idx] = i as u32;
        }

        let mut state = NReinasState {
            perm: genome.clone(),
            inv_perm,
            d1_counts,
            d2_counts,
            cost,
            conf_list: Vec::new(),
            pos_in_conf: vec![u32::MAX; l],
        };
        if !self.rebuild_conf_cancellable(&mut state, stop_flag) {
            return None;
        }
        Some(state)
    }

    fn genome_from_state(&self, state: &Self::State) -> Self::Genome {
        state.perm.clone()
    }
}

/// Variante ultra-comprimida para escalas `10^5` – `10^8+`:
/// sin `fixed_queens`, sin `free_cols`/`free_rows`, sin `mrv_order` y sin `inv_perm`.
/// Precondición de `verify`: las `k_placed` reinas fijas fueron colocadas por `generate`
/// sin repetir filas, columnas ni diagonales (no se almacenan sus coordenadas para ahorrar RAM).
struct NReinasUltra {
    n: usize,
    k_target: usize,
    k_placed: usize,
    free_col_index: FreeSelectIndex,
    free_row_index: FreeSelectIndex,
    d1_used: BitSet,
    d2_used: BitSet,
    preproc_elapsed: Duration,
}

#[derive(Clone)]
struct UltraState {
    perm: Vec<u32>,
    d1_counts: NibbleCounters,
    d2_counts: NibbleCounters,
    cost: i64,
    conf_list: Vec<u32>,
    pos_in_conf: HashMap<u32, u32>,
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn estimate_ultra_bytes(n: usize, k_target: usize, workers: usize) -> (u64, u64, u64, u64) {
    let n64 = n as u64;
    let l64 = n.saturating_sub(k_target.min(n)) as u64;
    let tabu_cap = (l64 * 2).clamp(1_024, 65_536);

    let raw_bitsets = n64 / 4 + (2 * n64) / 4;
    let shared_bytes = raw_bitsets + raw_bitsets / 6;

    let worker_bytes = l64 * 4 + n64 * 2 + tabu_cap * 8 + (16 << 20);
    let verify_temp_bytes = l64.div_ceil(8) + (2 * n64).div_ceil(8) * 2;
    let peak_bytes = shared_bytes + worker_bytes * (workers.max(1) as u64) + verify_temp_bytes;
    (shared_bytes, worker_bytes, verify_temp_bytes, peak_bytes)
}

impl NReinasUltra {
    fn generate(n: usize, k_target: usize, seed: u64) -> Result<Self, String> {
        validate_n(n, "N")?;
        let k = k_target.min(n);
        let t0 = Instant::now();
        let nm1 = n - 1;
        let num_diags = 2 * n - 1;

        let mut rng = FastRng::new(seed);
        let mut col_used = BitSet::new(n);
        let mut row_used = BitSet::new(n);
        let mut d1_used = BitSet::new(num_diags);
        let mut d2_used = BitSet::new(num_diags);

        let mut step = (rng.next_usize(n - 1) + 1) | 1;
        while gcd(step, n) != 1 {
            step += 2;
            if step >= n {
                step = 1;
            }
        }
        let mut c = rng.next_usize(n);
        let probes_per_col = if (k as u64) * 10 <= (n as u64) * 6 {
            64
        } else if n > 200_000 {
            512
        } else {
            1024
        };

        let mut placed = 0usize;
        for _ in 0..n {
            if placed >= k {
                break;
            }
            for _ in 0..probes_per_col {
                let r = rng.next_usize(n);
                if !row_used.get(r) && !d1_used.get(r + c) && !d2_used.get(r + nm1 - c) {
                    col_used.set(c);
                    row_used.set(r);
                    d1_used.set(r + c);
                    d2_used.set(r + nm1 - c);
                    placed += 1;
                    break;
                }
            }
            c += step;
            if c >= n {
                c -= n;
            }
        }

        let mut free_col_bits = BitSet::new(n);
        for i in 0..n {
            if !col_used.get(i) {
                free_col_bits.set(i);
            }
        }
        drop(col_used);
        let free_col_index = FreeSelectIndex::from_free_bitset(free_col_bits);

        let mut free_row_bits = BitSet::new(n);
        for i in 0..n {
            if !row_used.get(i) {
                free_row_bits.set(i);
            }
        }
        drop(row_used);
        let free_row_index = FreeSelectIndex::from_free_bitset(free_row_bits);

        Ok(Self {
            n,
            k_target: k,
            k_placed: placed,
            free_col_index,
            free_row_index,
            d1_used,
            d2_used,
            preproc_elapsed: t0.elapsed(),
        })
    }

    fn domain_memory_bytes(&self) -> usize {
        self.free_col_index.memory_bytes()
            + self.free_row_index.memory_bytes()
            + self.d1_used.memory_bytes()
            + self.d2_used.memory_bytes()
    }

    #[inline]
    fn is_conflicted(&self, state: &UltraState, i: usize) -> bool {
        let c = self.free_col_index.select(i);
        let r = self.free_row_index.select(state.perm[i] as usize);
        state.d1_counts.get(r + c) > 1 || state.d2_counts.get(r + (self.n - 1) - c) > 1
    }

    #[inline]
    fn set_conf(&self, state: &mut UltraState, i: usize) {
        let conflicted = self.is_conflicted(state, i);
        let i_u32 = i as u32;
        if conflicted {
            if !state.pos_in_conf.contains_key(&i_u32) {
                state.pos_in_conf.insert(i_u32, state.conf_list.len() as u32);
                state.conf_list.push(i_u32);
            }
        } else if let Some(pos) = state.pos_in_conf.remove(&i_u32) {
            let p = pos as usize;
            if let Some(last) = state.conf_list.pop() {
                if p < state.conf_list.len() {
                    state.conf_list[p] = last;
                    state.pos_in_conf.insert(last, p as u32);
                }
            }
        }
    }

    fn prune_stale_conf(&self, state: &mut UltraState) {
        let mut idx = 0;
        while idx < state.conf_list.len() {
            let q = state.conf_list[idx] as usize;
            if self.is_conflicted(state, q) {
                idx += 1;
            } else if let Some(last) = state.conf_list.pop() {
                state.pos_in_conf.remove(&(q as u32));
                if idx < state.conf_list.len() {
                    state.conf_list[idx] = last;
                    state.pos_in_conf.insert(last, idx as u32);
                }
            }
        }
    }

    fn rebuild_conf(&self, state: &mut UltraState) {
        state.conf_list.clear();
        state.pos_in_conf.clear();
        for i in 0..state.perm.len() {
            if self.is_conflicted(state, i) {
                state.pos_in_conf.insert(i as u32, state.conf_list.len() as u32);
                state.conf_list.push(i as u32);
            }
        }
    }

    fn rebuild_conf_cancellable(&self, state: &mut UltraState, stop_flag: &AtomicBool) -> bool {
        state.conf_list.clear();
        state.pos_in_conf.clear();
        for i in 0..state.perm.len() {
            if (i & 8191) == 0 && stop_flag.load(Ordering::Relaxed) {
                return false;
            }
            if self.is_conflicted(state, i) {
                state.pos_in_conf.insert(i as u32, state.conf_list.len() as u32);
                state.conf_list.push(i as u32);
            }
        }
        true
    }

    fn swap_raw(&self, state: &mut UltraState, i: usize, j: usize) -> i64 {
        let delta = self.eval_delta(state, (i as u32, j as u32));
        let ri = state.perm[i];
        let rj = state.perm[j];
        let c1 = self.free_col_index.select(i);
        let c2 = self.free_col_index.select(j);
        let r1 = self.free_row_index.select(ri as usize);
        let r2 = self.free_row_index.select(rj as usize);
        let nm1 = self.n - 1;

        state.d1_counts.dec(r1 + c1);
        state.d1_counts.dec(r2 + c2);
        state.d1_counts.inc(r2 + c1);
        state.d1_counts.inc(r1 + c2);

        state.d2_counts.dec(r1 + nm1 - c1);
        state.d2_counts.dec(r2 + nm1 - c2);
        state.d2_counts.inc(r2 + nm1 - c1);
        state.d2_counts.inc(r1 + nm1 - c2);

        state.perm[i] = rj;
        state.perm[j] = ri;
        state.cost += delta;
        delta
    }
}

impl Problem for NReinasUltra {
    type State = UltraState;
    type Move = (u32, u32);

    fn free_size(&self) -> usize {
        self.free_col_index.total_free()
    }

    fn rigidity(&self) -> f64 {
        (self.k_placed as f64) / (self.n as f64)
    }

    fn init_state(&self, rng: &mut FastRng) -> Self::State {
        // Invariante: AtomicBool local en false nunca provoca cancelación.
        let never_stop = AtomicBool::new(false);
        self.init_state_cancellable(rng, &never_stop)
            .expect("never_stop nunca es true")
    }

    fn init_state_cancellable(
        &self,
        rng: &mut FastRng,
        stop_flag: &AtomicBool,
    ) -> Option<Self::State> {
        let l = self.free_size();
        let nm1 = self.n - 1;
        let num_diags = 2 * self.n - 1;

        let mut d1_counts = NibbleCounters::new(num_diags);
        let mut d2_counts = NibbleCounters::new(num_diags);
        for d in 0..num_diags {
            if (d & 16383) == 0 && stop_flag.load(Ordering::Relaxed) {
                return None;
            }
            if self.d1_used.get(d) {
                d1_counts.inc(d);
            }
            if self.d2_used.get(d) {
                d2_counts.inc(d);
            }
        }

        let mut perm: Vec<u32> = (0..l as u32).collect();
        let mut cost: i64 = 0;

        for i in 0..l {
            if (i & 8191) == 0 && stop_flag.load(Ordering::Relaxed) {
                return None;
            }
            let c = self.free_col_index.select(i);
            let rem = l - i;

            let mut best_pos = i;
            let mut best_hits = u16::MAX;

            if rem <= 256 {
                for pos in i..l {
                    let r = self.free_row_index.select(perm[pos] as usize);
                    let hits = d1_counts.get(r + c) + d2_counts.get(r + nm1 - c);
                    if hits < best_hits {
                        best_hits = hits;
                        best_pos = pos;
                        if hits == 0 {
                            break;
                        }
                    }
                }
            } else {
                let probes = if rem <= 2_048 {
                    rem.min(128)
                } else {
                    rem.min(64)
                };
                for _ in 0..probes {
                    let pos = i + rng.next_usize(rem);
                    let r = self.free_row_index.select(perm[pos] as usize);
                    let hits = d1_counts.get(r + c) + d2_counts.get(r + nm1 - c);
                    if hits < best_hits {
                        best_hits = hits;
                        best_pos = pos;
                        if hits == 0 {
                            break;
                        }
                    }
                }
            }

            perm.swap(i, best_pos);
            let r = self.free_row_index.select(perm[i] as usize);
            cost += d1_counts.inc(r + c) as i64;
            cost += d2_counts.inc(r + nm1 - c) as i64;
        }

        let mut state = UltraState {
            perm,
            d1_counts,
            d2_counts,
            cost,
            conf_list: Vec::new(),
            pos_in_conf: HashMap::new(),
        };
        if cost > 0 && !self.rebuild_conf_cancellable(&mut state, stop_flag) {
            return None;
        }
        Some(state)
    }

    #[inline]
    fn cost(&self, state: &Self::State) -> i64 {
        state.cost
    }

    #[inline]
    fn eval_delta(&self, state: &Self::State, mov: Self::Move) -> i64 {
        let i = mov.0 as usize;
        let j = mov.1 as usize;
        if i == j {
            return 0;
        }
        let c1 = self.free_col_index.select(i);
        let c2 = self.free_col_index.select(j);
        let r1 = self.free_row_index.select(state.perm[i] as usize);
        let r2 = self.free_row_index.select(state.perm[j] as usize);
        let nm1 = self.n - 1;

        let d1_delta = NReinas::pair_delta(&state.d1_counts, r1 + c1, r2 + c2, r2 + c1, r1 + c2);
        let d2_delta = NReinas::pair_delta(
            &state.d2_counts,
            r1 + nm1 - c1,
            r2 + nm1 - c2,
            r2 + nm1 - c1,
            r1 + nm1 - c2,
        );
        d1_delta + d2_delta
    }

    fn apply_move(&self, state: &mut Self::State, mov: Self::Move) {
        let i = mov.0 as usize;
        let j = mov.1 as usize;
        if i == j {
            return;
        }
        let _ = self.swap_raw(state, i, j);
        self.set_conf(state, i);
        self.set_conf(state, j);

        if state.cost > 0 {
            let bloat_limit = (state.cost as usize).saturating_mul(3).saturating_add(32);
            if state.conf_list.len() > bloat_limit {
                self.prune_stale_conf(state);
            }
            if state.conf_list.is_empty() {
                self.rebuild_conf(state);
            }
        }
    }

    fn propose_move(
        &self,
        state: &Self::State,
        directed_prob: f64,
        rng: &mut FastRng,
    ) -> Option<Self::Move> {
        let l = state.perm.len();
        if l < 2 {
            return None;
        }

        let mut i: Option<usize> = None;
        if !state.conf_list.is_empty() {
            for _ in 0..8 {
                let cand = state.conf_list[rng.next_usize(state.conf_list.len())] as usize;
                if self.is_conflicted(state, cand) {
                    i = Some(cand);
                    break;
                }
            }
        }
        let i = i.unwrap_or_else(|| rng.next_usize(l));

        if rng.next_f64() < directed_prob {
            let c1 = self.free_col_index.select(i);
            let r1 = self.free_row_index.select(state.perm[i] as usize);
            let nm1 = self.n - 1;
            let d1_old_i = r1 + c1;
            let d2_old_i = r1 + nm1 - c1;

            let mut best_j = None;
            let mut best_delta = i64::MAX;

            let conf_tries = if state.conf_list.len() > 1 {
                state.conf_list.len().min(4)
            } else {
                0
            };
            for _ in 0..conf_tries {
                let j = state.conf_list[rng.next_usize(state.conf_list.len())] as usize;
                if j == i {
                    continue;
                }
                let c2 = self.free_col_index.select(j);
                let r2 = self.free_row_index.select(state.perm[j] as usize);
                let delta =
                    NReinas::pair_delta(&state.d1_counts, d1_old_i, r2 + c2, r2 + c1, r1 + c2)
                        + NReinas::pair_delta(
                            &state.d2_counts,
                            d2_old_i,
                            r2 + nm1 - c2,
                            r2 + nm1 - c1,
                            r1 + nm1 - c2,
                        );
                if delta < best_delta {
                    best_delta = delta;
                    best_j = Some(j);
                    if delta < 0 {
                        return Some((i as u32, j as u32));
                    }
                }
            }

            let rand_tries = if state.cost <= 20 { 128 } else { 24 };
            if l - 1 <= rand_tries {
                for j in 0..l {
                    if j == i {
                        continue;
                    }
                    let c2 = self.free_col_index.select(j);
                    let r2 = self.free_row_index.select(state.perm[j] as usize);
                    let delta =
                        NReinas::pair_delta(&state.d1_counts, d1_old_i, r2 + c2, r2 + c1, r1 + c2)
                            + NReinas::pair_delta(
                                &state.d2_counts,
                                d2_old_i,
                                r2 + nm1 - c2,
                                r2 + nm1 - c1,
                                r1 + nm1 - c2,
                            );
                    if delta < best_delta {
                        best_delta = delta;
                        best_j = Some(j);
                        if delta < 0 {
                            return Some((i as u32, j as u32));
                        }
                    }
                }
            } else {
                for _ in 0..rand_tries {
                    let mut j = rng.next_usize(l - 1);
                    if j >= i {
                        j += 1;
                    }
                    let c2 = self.free_col_index.select(j);
                    let r2 = self.free_row_index.select(state.perm[j] as usize);
                    let delta =
                        NReinas::pair_delta(&state.d1_counts, d1_old_i, r2 + c2, r2 + c1, r1 + c2)
                            + NReinas::pair_delta(
                                &state.d2_counts,
                                d2_old_i,
                                r2 + nm1 - c2,
                                r2 + nm1 - c1,
                                r1 + nm1 - c2,
                            );
                    if delta < best_delta {
                        best_delta = delta;
                        best_j = Some(j);
                        if delta < 0 {
                            return Some((i as u32, j as u32));
                        }
                    }
                }
            }

            if let Some(j) = best_j {
                return Some((i as u32, j as u32));
            }
        }

        let mut j = rng.next_usize(l - 1);
        if j >= i {
            j += 1;
        }
        Some((i as u32, j as u32))
    }

    #[inline]
    fn tabu_key(&self, _state: &Self::State, mov: Self::Move) -> Option<u64> {
        let (a, b) = if mov.0 < mov.1 {
            (mov.0, mov.1)
        } else {
            (mov.1, mov.0)
        };
        Some(((a as u64) << 32) | (b as u64))
    }

    #[inline]
    fn gls_delta(&self, state: &Self::State, mov: Self::Move, gls: &GlsMemory) -> f64 {
        let i = mov.0 as usize;
        let j = mov.1 as usize;
        let c1 = self.free_col_index.select(i);
        let c2 = self.free_col_index.select(j);
        let r1 = self.free_row_index.select(state.perm[i] as usize);
        let r2 = self.free_row_index.select(state.perm[j] as usize);
        let nm1 = self.n - 1;
        let d2_tag = 1u64 << 32;

        let leaving = gls.get((r1 + c1) as u64)
            + gls.get((r2 + c2) as u64)
            + gls.get(d2_tag | ((r1 + nm1 - c1) as u64))
            + gls.get(d2_tag | ((r2 + nm1 - c2) as u64));
        let entering = gls.get((r2 + c1) as u64)
            + gls.get((r1 + c2) as u64)
            + gls.get(d2_tag | ((r2 + nm1 - c1) as u64))
            + gls.get(d2_tag | ((r1 + nm1 - c2) as u64));
        entering - leaving
    }

    fn penalize_stagnation(&self, state: &Self::State, gls: &mut GlsMemory, rng: &mut FastRng) {
        if state.conf_list.is_empty() {
            return;
        }
        let nm1 = self.n - 1;
        let d2_tag = 1u64 << 32;
        let samples = state.conf_list.len().min(8);
        for _ in 0..samples {
            let i = state.conf_list[rng.next_usize(state.conf_list.len())] as usize;
            let c = self.free_col_index.select(i);
            let r = self.free_row_index.select(state.perm[i] as usize);
            let d1 = r + c;
            let d2 = r + nm1 - c;
            if state.d1_counts.get(d1) > 1 {
                gls.add(d1 as u64, 1.0);
            }
            if state.d2_counts.get(d2) > 1 {
                gls.add(d2_tag | (d2 as u64), 1.0);
            }
        }
    }

    fn try_compound_move(&self, state: &mut UltraState, rng: &mut FastRng) -> Option<i64> {
        let l = state.perm.len();
        if l < 3 || state.conf_list.is_empty() {
            return None;
        }
        let mut i: Option<usize> = None;
        for _ in 0..4 {
            let cand = state.conf_list[rng.next_usize(state.conf_list.len())] as usize;
            if self.is_conflicted(state, cand) {
                i = Some(cand);
                break;
            }
        }
        let i = i.unwrap_or_else(|| state.conf_list[rng.next_usize(state.conf_list.len())] as usize);

        let mut j = rng.next_usize(l - 1);
        if j >= i {
            j += 1;
        }
        let mut k = rng.next_usize(l);
        while k == i || k == j {
            k = rng.next_usize(l);
        }

        let d1 = self.swap_raw(state, i, j);
        let d2 = self.swap_raw(state, j, k);
        let total = d1 + d2;

        if total < 0 || (total == 0 && rng.next_usize(5) == 0) {
            self.set_conf(state, i);
            self.set_conf(state, j);
            self.set_conf(state, k);
            if state.cost > 0 {
                let bloat_limit = (state.cost as usize).saturating_mul(3).saturating_add(32);
                if state.conf_list.len() > bloat_limit {
                    self.prune_stale_conf(state);
                }
                if state.conf_list.is_empty() {
                    self.rebuild_conf(state);
                }
            }
            Some(total)
        } else {
            let _ = self.swap_raw(state, j, k);
            let _ = self.swap_raw(state, i, j);
            None
        }
    }

    fn verify(&self, state: &Self::State) -> bool {
        let l = self.free_size();
        if self.k_placed > self.n
            || l.saturating_add(self.k_placed) != self.n
            || state.perm.len() != l
            || self.free_row_index.total_free() != l
            || self.d1_used.count_ones() != self.k_placed
            || self.d2_used.count_ones() != self.k_placed
        {
            return false;
        }
        let nm1 = self.n - 1;
        let num_diags = 2 * self.n - 1;
        let mut free_row_seen = BitSet::new(l);
        let mut d1_seen = BitSet::new(num_diags);
        let mut d2_seen = BitSet::new(num_diags);

        for (i, &r_idx_u32) in state.perm.iter().enumerate() {
            let r_idx = r_idx_u32 as usize;
            if r_idx >= l || free_row_seen.get(r_idx) {
                return false;
            }
            free_row_seen.set(r_idx);
            let c = self.free_col_index.select(i);
            let r = self.free_row_index.select(r_idx);
            let d1 = r + c;
            let d2 = r + nm1 - c;
            if self.d1_used.get(d1)
                || self.d2_used.get(d2)
                || d1_seen.get(d1)
                || d2_seen.get(d2)
            {
                return false;
            }
            d1_seen.set(d1);
            d2_seen.set(d2);
        }

        free_row_seen.count_ones() == l
    }
}

struct CliArgs {
    mode: String,
    n: usize,
    k: usize,
    ratio: f64,
    seed: u64,
    reps: usize,
    workers_override: Option<usize>,
    scales: Vec<usize>,
    use_rl: bool,
    qtable_path: Option<String>,
    csv_path: String,
    csv_explicit: bool,
    timeout_secs: f64,
}

fn print_usage() {
    println!("Uso: app --mode <modo> [opciones]");
    println!("Modos: async | sync | ls | bench | ab | ultra | ultra-bench");
    println!("Opciones:");
    println!("  --n <usize>           Tamaño del tablero (por defecto: 10000; ab: 1000; ultra: 1000000)");
    println!("  --k <usize>           Número de reinas fijas (solo modos individuales y ab)");
    println!("  --ratio <0.0..=1.0>   Proporción K/N (por defecto: 0.40; ab: 0.94)");
    println!("  --seed <u64>          Semilla base (por defecto: 42)");
    println!("  --reps <usize>        Repeticiones / pares A/B (por defecto: 5; ultra-bench: 3; ab: 30)");
    println!("  --workers <usize>     Fuerza número de hilos");
    println!("  --scales <n1,n2,...>  Lista de tamaños para bench / ultra-bench");
    println!("  --no-rl               Desactiva selección RL en modos individuales");
    println!("  --qtable <ruta.csv>   Carga y guarda la tabla Q compartida");
    println!("  --csv <ruta.csv>      Ruta de salida CSV (en ab solo escribe si se indica)");
    println!("  --timeout <segundos>  Timeout por ejecución en modo ab (por defecto: 1.0)");
    println!("  -h, --help            Muestra esta ayuda");
}

fn parse_next<'a>(args: &'a [String], idx: usize, flag: &str) -> Result<&'a str, String> {
    args.get(idx + 1)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("Falta un valor para {}", flag))
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let default_n = 10_000usize;
    let mut mode = "async".to_string();
    let mut n: Option<usize> = None;
    let mut k: Option<usize> = None;
    let mut ratio: Option<f64> = None;
    let mut seed: u64 = 42;
    let mut reps: Option<usize> = None;
    let mut workers_override: Option<usize> = None;
    let mut custom_scales: Option<Vec<usize>> = None;
    let mut use_rl = true;
    let mut qtable_path: Option<String> = None;
    let mut custom_csv: Option<String> = None;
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
                let val = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Valor inválido para --n: '{}'", raw))?;
                n = Some(val);
                idx += 2;
            }
            "--k" => {
                let raw = parse_next(&args, idx, flag)?;
                let val = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Valor inválido para --k: '{}'", raw))?;
                k = Some(val);
                idx += 2;
            }
            "--ratio" => {
                let raw = parse_next(&args, idx, flag)?;
                let val = raw
                    .parse::<f64>()
                    .map_err(|_| format!("Valor inválido para --ratio: '{}'", raw))?;
                if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                    return Err(format!(
                        "--ratio debe estar en [0.0, 1.0] (recibido {})",
                        raw
                    ));
                }
                ratio = Some(val);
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
                let val = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Valor inválido para --reps: '{}'", raw))?;
                if val == 0 {
                    return Err("--reps debe ser >= 1".to_string());
                }
                reps = Some(val);
                idx += 2;
            }
            "--workers" => {
                let raw = parse_next(&args, idx, flag)?;
                let val = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Valor inválido para --workers: '{}'", raw))?;
                if val == 0 {
                    return Err("--workers debe ser >= 1".to_string());
                }
                workers_override = Some(val);
                idx += 2;
            }
            "--scales" => {
                let raw = parse_next(&args, idx, flag)?;
                let mut parsed = Vec::new();
                for token in raw.split(',') {
                    let t = token.trim();
                    let val = t
                        .parse::<usize>()
                        .map_err(|_| format!("Escala inválida en --scales: '{}'", t))?;
                    validate_n(val, "Cada escala en --scales")?;
                    parsed.push(val);
                }
                if parsed.is_empty() {
                    return Err("--scales no puede estar vacío".to_string());
                }
                custom_scales = Some(parsed);
                idx += 2;
            }
            "--no-rl" => {
                use_rl = false;
                idx += 1;
            }
            "--qtable" => {
                qtable_path = Some(parse_next(&args, idx, flag)?.to_string());
                idx += 2;
            }
            "--csv" => {
                custom_csv = Some(parse_next(&args, idx, flag)?.to_string());
                idx += 2;
            }
            "--timeout" => {
                let raw = parse_next(&args, idx, flag)?;
                let val = raw
                    .parse::<f64>()
                    .map_err(|_| format!("Valor inválido para --timeout: '{}'", raw))?;
                if !val.is_finite() || val <= 0.0 {
                    return Err(format!("--timeout debe ser > 0 (recibido {})", raw));
                }
                timeout_secs = val;
                idx += 2;
            }
            other => {
                return Err(format!(
                    "Argumento desconocido '{}'. Usa --help para ver las opciones.",
                    other
                ));
            }
        }
    }

    let n_val = n.unwrap_or(if mode == "ab" {
        1_000
    } else if mode == "ultra" {
        1_000_000
    } else {
        default_n
    });
    validate_n(n_val, "--n")?;

    let ratio_val = ratio.unwrap_or(if mode == "ab" { 0.94 } else { 0.40 });
    let k_val = match k {
        Some(kv) => {
            if mode == "bench" || mode == "ultra-bench" {
                eprintln!(
                    "Aviso: --k se ignora en modo '{}'; usa --ratio {:.2} para controlar K/N.",
                    mode, ratio_val
                );
            }
            if kv > n_val {
                eprintln!(
                    "Aviso: --k ({}) supera --n ({}); se acota a {}.",
                    kv, n_val, n_val
                );
            }
            kv.min(n_val)
        }
        None => ((n_val as f64) * ratio_val).round() as usize,
    };

    let reps_val = reps.unwrap_or(if mode == "ab" {
        30
    } else if mode == "ultra-bench" {
        3
    } else {
        5
    });
    let scales = custom_scales.unwrap_or_else(|| {
        if mode == "ultra-bench" {
            vec![100_000, 1_000_000, 10_000_000]
        } else {
            vec![1_000, 10_000, 50_000, 100_000, 250_000]
        }
    });
    let csv_explicit = custom_csv.is_some();
    let csv_path = custom_csv.unwrap_or_else(|| {
        if mode == "ultra-bench" {
            "resultados_ultra.csv".to_string()
        } else {
            "resultados_escalabilidad.csv".to_string()
        }
    });

    Ok(Some(CliArgs {
        mode,
        n: n_val,
        k: k_val,
        ratio: ratio_val,
        seed,
        reps: reps_val,
        workers_override,
        scales,
        use_rl,
        qtable_path,
        csv_path,
        csv_explicit,
        timeout_secs,
    }))
}

fn mb(bytes: usize) -> f64 {
    (bytes as f64) / (1024.0 * 1024.0)
}

fn mb_u64(bytes: u64) -> f64 {
    (bytes as f64) / (1024.0 * 1024.0)
}

fn log_csv_row(path: &Path, header: &str, row: &str, warned: &mut bool) {
    if let Err(e) = append_csv_row(path, header, row) {
        if !*warned {
            eprintln!("Error escribiendo CSV '{}': {}", path.display(), e);
            *warned = true;
        }
    }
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
    problem: &NReinas,
    args: &CliArgs,
    seed: u64,
    timeout: Option<Duration>,
) -> MemeticConfig {
    let max_cores = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4);
    let l = problem.free_size();
    let rig = problem.rigidity();

    let desired_workers = match args.workers_override {
        Some(w) => w.max(1),
        None => {
            if l < 10_000 {
                1
            } else if l < 25_000 {
                max_cores.min(4)
            } else {
                max_cores
            }
        }
    };

    let desired_pop = if desired_workers == 1 {
        if rig >= 0.85 {
            8
        } else {
            4
        }
    } else {
        (desired_workers * 2).max(6)
    };

    let tabu_cap = (l * 2).clamp(1_024, 65_536);
    let shared_bytes = problem.shared_memory_bytes() as u64;
    let bytes_per_worker =
        (l as u64) * 16 + (problem.n as u64) + (tabu_cap as u64) * 8 + (1 << 20);
    let bytes_per_ind = (l as u64) * 4;

    let plan = plan_resources(
        desired_workers,
        desired_pop,
        shared_bytes,
        bytes_per_worker,
        bytes_per_ind,
        0.75,
        None,
    );

    let (macro_block, steps_per_child, stag_lim) = if rig >= 0.85 {
        (
            24u64,
            ((l * 8) as u64).clamp(512, 2_048),
            (l / 2).clamp(16, 48) as u64,
        )
    } else {
        (
            (l / 16).clamp(32, 256) as u64,
            0u64,
            (l / 2).clamp(16, 64) as u64,
        )
    };

    MemeticConfig {
        engine: EngineConfig {
            num_workers: plan.num_workers,
            max_steps: (l as u64).saturating_mul(20).max(50_000),
            macro_block_steps: macro_block,
            probes_per_step: 16,
            tabu_capacity: tabu_cap,
            stagnation_limit: stag_lim,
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
        steps_per_child,
        stagnation_restarts: 24,
        mutation_prob: 0.25,
        max_time: timeout,
    }
}

fn adjust_ultra_limits(cfg: &mut EngineConfig, l_actual: usize) {
    cfg.max_steps = if l_actual < 256 {
        (l_actual as u64).saturating_mul(200).max(1_000)
    } else {
        (l_actual as u64).saturating_mul(8).max(20_000)
    };
    cfg.stagnation_limit = (l_actual / 2).clamp(16, 64) as u64;
}

fn build_ultra_engine_config(n: usize, k: usize, args: &CliArgs, seed: u64) -> Option<EngineConfig> {
    let max_cores = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4);
    let desired_workers = match args.workers_override {
        Some(w) => w.max(1),
        None => {
            if n >= 5_000_000 {
                1
            } else {
                max_cores.min(4)
            }
        }
    };

    let (shared_b, worker_b, verify_b, _) = estimate_ultra_bytes(n, k, desired_workers);
    if let Some(avail) = available_ram_bytes() {
        let min_peak = shared_b + worker_b + verify_b;
        let budget = ((avail as f64) * 0.90) as u64;
        if min_peak > budget {
            eprintln!(
                "RAM insuficiente para N={} K={}: pico mínimo estimado {:.2} GiB > presupuesto {:.2} GiB (disp {:.2} GiB).",
                n,
                k,
                (min_peak as f64) / (1024.0 * 1024.0 * 1024.0),
                (budget as f64) / (1024.0 * 1024.0 * 1024.0),
                (avail as f64) / (1024.0 * 1024.0 * 1024.0)
            );
            return None;
        }
    }

    let plan = plan_resources(
        desired_workers,
        1,
        shared_b + verify_b,
        worker_b,
        0,
        0.80,
        None,
    );
    let l = n.saturating_sub(k.min(n));
    let tabu_cap = (l * 2).clamp(1_024, 65_536);

    let mut cfg = EngineConfig {
        num_workers: plan.num_workers.max(1),
        max_steps: 0,
        macro_block_steps: 256,
        probes_per_step: 4,
        tabu_capacity: tabu_cap,
        stagnation_limit: 0,
        seed,
        sync_every_blocks: 8,
        portfolio: SearchProfile::default_portfolio(),
        use_rl: args.use_rl,
        static_action: 1,
        check_stop_every: 64,
        pin_threads: true,
        save_best_snapshots: false,
    };
    adjust_ultra_limits(&mut cfg, l);
    Some(cfg)
}

fn run() -> Result<(), String> {
    let Some(args) = parse_args()? else {
        return Ok(());
    };

    let shared_q = SharedQTable::new();
    if let Some(ref p) = args.qtable_path {
        let path = Path::new(p);
        if path.exists() {
            match shared_q.load_csv(path) {
                Ok(()) => println!("Tabla Q cargada desde {}", p),
                Err(e) => eprintln!("No se pudo cargar tabla Q {}: {}", p, e),
            }
        }
    }

    match args.mode.as_str() {
        "async" | "sync" => {
            let problem = NReinas::generate(args.n, args.k, args.seed)?;
            let cfg = build_config(&problem, &args, args.seed, None);
            let ram_gb = available_ram_bytes()
                .map(|b| (b as f64) / (1024.0 * 1024.0 * 1024.0))
                .unwrap_or(0.0);

            if problem.fixed_queens.len() < problem.k_target {
                eprintln!(
                    "Aviso: solo se colocaron {}/{} reinas fijas tras {} intentos",
                    problem.fixed_queens.len(),
                    problem.k_target,
                    problem.attempts_used
                );
            }

            println!(
                "N-Reinas N={} | K={} fijas (colocadas {}) | L={} libres | seed={}",
                args.n,
                args.k,
                problem.fixed_queens.len(),
                problem.free_size(),
                args.seed
            );
            println!(
                "Preproc AC-3: {:.4} s | Dominios+Select: {:.3} MB | RAM disp: {:.2} GiB | Plan: {} hilos, pob={}",
                problem.preproc_elapsed.as_secs_f64(),
                mb(problem.domain_memory_bytes()),
                ram_gb,
                cfg.engine.num_workers,
                cfg.population_size
            );

            let res = if args.mode == "sync" {
                run_memetic_sync_with_q(&problem, &cfg, &shared_q)
            } else {
                run_memetic_async_with_q(&problem, &cfg, &shared_q)
            };

            println!(
                "Modo={} | RL={} | Resuelto={} | Verificado={} | Coste={} | Tiempo={:.4} s",
                args.mode,
                args.use_rl,
                res.solved,
                res.stats.verified,
                res.best_cost,
                res.elapsed.as_secs_f64()
            );
            println!(
                "Gen0={} | Evals={} | Gens eq={:.2} | Reinicios={} | Pasos LS={} | Overflow nibbles={}",
                res.stats.solved_in_init,
                res.stats.evaluations,
                res.stats.equivalent_generations,
                res.stats.restarts,
                res.stats.total_ls_steps,
                res.best_state.d1_counts.overflow_len() + res.best_state.d2_counts.overflow_len()
            );

            if args.use_rl && shared_q.total_decisions() > 0 {
                print_learned_policy(&shared_q);
            }
        }
        "ls" => {
            let problem = NReinas::generate(args.n, args.k, args.seed)?;
            let cfg = build_config(&problem, &args, args.seed, None);
            if problem.fixed_queens.len() < problem.k_target {
                eprintln!(
                    "Aviso: solo se colocaron {}/{} reinas fijas tras {} intentos",
                    problem.fixed_queens.len(),
                    problem.k_target,
                    problem.attempts_used
                );
            }
            println!(
                "Búsqueda Local | N={} | K={} (colocadas {}) | L={} | {} hilos | RL={}",
                args.n,
                args.k,
                problem.fixed_queens.len(),
                problem.free_size(),
                cfg.engine.num_workers,
                cfg.engine.use_rl
            );
            let res = run_parallel_with_q(&problem, &cfg.engine, &shared_q);
            println!(
                "Resuelto={} | Verificado={} | Coste={} | Pasos={} | Tiempo={:.4} s",
                res.solved,
                res.verified,
                res.best_cost,
                res.steps_done,
                res.elapsed.as_secs_f64()
            );
            if args.use_rl && shared_q.total_decisions() > 0 {
                print_learned_policy(&shared_q);
            }
        }
        "ultra" => {
            let Some(mut cfg) = build_ultra_engine_config(args.n, args.k, &args, args.seed) else {
                return Err("RAM insuficiente para la configuración ULTRA solicitada.".to_string());
            };
            let (sh_b, wk_b, ver_b, peak_b) =
                estimate_ultra_bytes(args.n, args.k, cfg.num_workers);
            let ram_gb = available_ram_bytes()
                .map(|b| (b as f64) / (1024.0 * 1024.0 * 1024.0))
                .unwrap_or(0.0);

            println!(
                "N-Reinas ULTRA | N={} | K objetivo={} | {} hilos | RAM disp: {:.2} GiB",
                args.n, args.k, cfg.num_workers, ram_gb
            );
            println!(
                "RAM est: compartida={:.1} MB | hilo={:.1} MB | verify_temp={:.1} MB | pico={:.1} MB",
                mb_u64(sh_b),
                mb_u64(wk_b),
                mb_u64(ver_b),
                mb_u64(peak_b)
            );

            let problem = NReinasUltra::generate(args.n, args.k, args.seed)?;
            adjust_ultra_limits(&mut cfg, problem.free_size());
            if problem.k_placed < problem.k_target {
                eprintln!(
                    "Aviso: solo se colocaron {}/{} reinas fijas",
                    problem.k_placed, problem.k_target
                );
            }
            println!(
                "Gen+Índices: {:.4} s | K colocadas={} | L={} | Dominios+Select: {:.2} MB",
                problem.preproc_elapsed.as_secs_f64(),
                problem.k_placed,
                problem.free_size(),
                mb(problem.domain_memory_bytes())
            );

            let res = run_parallel_with_q(&problem, &cfg, &shared_q);
            let total_s = problem.preproc_elapsed.as_secs_f64() + res.elapsed.as_secs_f64();
            println!(
                "Resuelto={} | Verificado={} | Coste={} | Pasos={} | Búsqueda+Verify={:.4} s | Total={:.4} s | Overflow nibbles={}",
                res.solved,
                res.verified,
                res.best_cost,
                res.steps_done,
                res.elapsed.as_secs_f64(),
                total_s,
                res.best_state.d1_counts.overflow_len() + res.best_state.d2_counts.overflow_len()
            );
            if args.use_rl && shared_q.total_decisions() > 0 {
                print_learned_policy(&shared_q);
            }
        }
        "ultra-bench" => {
            let csv = Path::new(&args.csv_path);
            let header =
                "n,k_target,k_placed,ratio,workers,seed,solved,verified,best_cost,total_s,gen_s,search_s,domain_mb,steps";
            let mut csv_warned = false;
            let mut xs = Vec::new();
            let mut ys = Vec::new();

            println!(
                "Batería ULTRA de escalabilidad (K/N = {:.2}, {} reps por escala):",
                args.ratio, args.reps
            );
            for &n in &args.scales {
                let k = (((n as f64) * args.ratio).round() as usize).min(n);
                let Some(base_cfg) = build_ultra_engine_config(n, k, &args, args.seed) else {
                    continue;
                };
                let mut totals = Vec::with_capacity(args.reps);
                let mut gens = Vec::with_capacity(args.reps);
                let mut searches = Vec::with_capacity(args.reps);
                let mut ok = 0usize;
                let mut last_dom_mb = 0.0;
                let mut min_k = usize::MAX;
                let mut max_k = 0usize;
                let mut max_cost = 0i64;

                for r in 0..args.reps {
                    let s = args.seed.wrapping_add(r as u64 * 1_000_003);
                    let mut cfg = base_cfg.clone();
                    cfg.seed = s;
                    let prob = NReinasUltra::generate(n, k, s)?;
                    adjust_ultra_limits(&mut cfg, prob.free_size());
                    let res = run_parallel_with_q(&prob, &cfg, &shared_q);
                    let g = prob.preproc_elapsed.as_secs_f64();
                    let sr = res.elapsed.as_secs_f64();
                    let tot = g + sr;
                    last_dom_mb = mb(prob.domain_memory_bytes());
                    min_k = min_k.min(prob.k_placed);
                    max_k = max_k.max(prob.k_placed);
                    max_cost = max_cost.max(res.best_cost);
                    if res.solved && res.verified {
                        ok += 1;
                    }
                    totals.push(tot);
                    gens.push(g);
                    searches.push(sr);
                    let row = format!(
                        "{},{},{},{:.4},{},{},{},{},{},{:.6},{:.6},{:.6},{:.4},{}",
                        n,
                        k,
                        prob.k_placed,
                        args.ratio,
                        cfg.num_workers,
                        s,
                        res.solved,
                        res.verified,
                        res.best_cost,
                        tot,
                        g,
                        sr,
                        last_dom_mb,
                        res.steps_done
                    );
                    log_csv_row(csv, header, &row, &mut csv_warned);
                }

                if let (Some(st), Some(sg), Some(ss)) =
                    (summarize(&totals), summarize(&gens), summarize(&searches))
                {
                    let extra = if min_k < k || max_cost > 0 {
                        format!(" | Kreal={}..{} | maxCost={}", min_k, max_k, max_cost)
                    } else {
                        String::new()
                    };
                    println!(
                        "  N={:>9} (K={:>8}) | {}h | Éxito {:>2}/{} | Total {:.4} s (IQR {:.4}) | Gen {:.4} s | Busq {:.4} s | Dom {:.2} MB{}",
                        n, k, base_cfg.num_workers, ok, args.reps, st.median, st.iqr, sg.median, ss.median, last_dom_mb, extra
                    );
                    xs.push(n as f64);
                    ys.push(st.median);
                }
            }

            if let Some(fit) = log_log_regression(&xs, &ys) {
                println!(
                    "Regresión log-log ULTRA: O(N^{:.3}) | R^2 = {:.4} | CSV: {}",
                    fit.slope, fit.r_squared, args.csv_path
                );
            }
        }
        "bench" => {
            let csv = Path::new(&args.csv_path);
            let header =
                "n,k_target,k_placed,ratio,workers,seed,solved,verified,best_cost,elapsed_s,preproc_s,domain_mb,evals,ls_steps";
            let mut csv_warned = false;
            let mut xs = Vec::new();
            let mut ys = Vec::new();

            println!(
                "Batería de escalabilidad (K/N = {:.2}, {} reps por escala):",
                args.ratio, args.reps
            );
            for &n in &args.scales {
                let k = (((n as f64) * args.ratio).round() as usize).min(n);
                let mut times = Vec::with_capacity(args.reps);
                let mut preprocs = Vec::with_capacity(args.reps);
                let mut ok = 0usize;
                let mut last_workers = 1usize;
                let mut last_dom_mb = 0.0;
                let mut min_k = usize::MAX;
                let mut max_k = 0usize;
                let mut max_cost = 0i64;

                for r in 0..args.reps {
                    let s = args.seed.wrapping_add(r as u64 * 1_000_003);
                    let prob = NReinas::generate(n, k, s)?;
                    let cfg = build_config(&prob, &args, s, None);
                    last_workers = cfg.engine.num_workers;
                    last_dom_mb = mb(prob.domain_memory_bytes());
                    let res = run_memetic_async_with_q(&prob, &cfg, &shared_q);
                    let t = res.elapsed.as_secs_f64();
                    let p = prob.preproc_elapsed.as_secs_f64();
                    min_k = min_k.min(prob.fixed_queens.len());
                    max_k = max_k.max(prob.fixed_queens.len());
                    max_cost = max_cost.max(res.best_cost);
                    if res.solved && res.stats.verified {
                        ok += 1;
                    }
                    times.push(t);
                    preprocs.push(p);
                    let row = format!(
                        "{},{},{},{:.4},{},{},{},{},{},{:.6},{:.6},{:.4},{},{}",
                        n,
                        k,
                        prob.fixed_queens.len(),
                        args.ratio,
                        cfg.engine.num_workers,
                        s,
                        res.solved,
                        res.stats.verified,
                        res.best_cost,
                        t,
                        p,
                        last_dom_mb,
                        res.stats.evaluations,
                        res.stats.total_ls_steps
                    );
                    log_csv_row(csv, header, &row, &mut csv_warned);
                }

                if let (Some(st), Some(sp)) = (summarize(&times), summarize(&preprocs)) {
                    let extra = if min_k < k || max_cost > 0 {
                        format!(" | Kreal={}..{} | maxCost={}", min_k, max_k, max_cost)
                    } else {
                        String::new()
                    };
                    println!(
                        "  N={:>7} (K={:>6}) | {}h | Éxito {:>2}/{} | Mediana {:.4} s | IQR {:.4} s | Preproc {:.4} s | Dom {:.3} MB{}",
                        n, k, last_workers, ok, args.reps, st.median, st.iqr, sp.median, last_dom_mb, extra
                    );
                    xs.push(n as f64);
                    ys.push(st.median);
                }
            }

            if let Some(fit) = log_log_regression(&xs, &ys) {
                println!(
                    "Regresión log-log: O(N^{:.3}) | R^2 = {:.4} | CSV: {}",
                    fit.slope, fit.r_squared, args.csv_path
                );
            }
        }
        "ab" => {
            let timeout = Duration::from_secs_f64(args.timeout_secs);
            let csv = Path::new(&args.csv_path);
            let header =
                "pair,n,k_target,k_placed,seed,static_ok,static_s,static_cost,rl_ok,rl_s,rl_cost";
            let mut csv_warned = false;

            let mut out_static = Vec::with_capacity(args.reps);
            let mut out_rl = Vec::with_capacity(args.reps);
            let mut t_ok_static = Vec::new();
            let mut t_ok_rl = Vec::new();
            let mut min_k = usize::MAX;
            let mut max_k = 0usize;
            let mut exact_k = 0usize;

            println!(
                "Comparativa A/B (N={}, K objetivo={}, {} pares, timeout={:.2} s):",
                args.n, args.k, args.reps, args.timeout_secs
            );

            for r in 0..args.reps {
                let s = args.seed.wrapping_add(r as u64 * 7_919);
                let prob = NReinas::generate(args.n, args.k, s)?;
                let placed = prob.fixed_queens.len();
                min_k = min_k.min(placed);
                max_k = max_k.max(placed);
                if placed == prob.k_target {
                    exact_k += 1;
                }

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

                if args.csv_explicit {
                    let row = format!(
                        "{},{},{},{},{},{},{:.6},{},{},{:.6},{}",
                        r,
                        args.n,
                        args.k,
                        placed,
                        s,
                        ok_s,
                        res_s.elapsed.as_secs_f64(),
                        res_s.best_cost,
                        ok_r,
                        res_r.elapsed.as_secs_f64(),
                        res_r.best_cost
                    );
                    log_csv_row(csv, header, &row, &mut csv_warned);
                }
            }

            println!(
                "  K colocadas reales: min={} max={} | exactas={}/{}",
                min_k, max_k, exact_k, args.reps
            );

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
            if args.csv_explicit {
                println!("  CSV A/B: {}", args.csv_path);
            }
        }
        other => {
            return Err(format!(
                "Modo desconocido '{}'. Usa: async | sync | ls | bench | ab | ultra | ultra-bench",
                other
            ));
        }
    }

    if let Some(ref p) = args.qtable_path {
        if args.use_rl && shared_q.total_decisions() > 0 {
            shared_q
                .save_csv(Path::new(p))
                .map_err(|e| format!("Error guardando tabla Q '{}': {}", p, e))?;
            println!("Tabla Q guardada en {}", p);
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
