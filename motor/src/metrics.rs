use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub struct StatsSummary {
    pub count: usize,
    pub mean: f64,
    pub median: f64,
    pub q1: f64,
    pub q3: f64,
    pub iqr: f64,
    pub min: f64,
    pub max: f64,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = p * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub fn summarize(samples: &[f64]) -> Option<StatsSummary> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let count = sorted.len();
    let mean = sorted.iter().sum::<f64>() / (count as f64);
    let q1 = percentile_sorted(&sorted, 0.25);
    let median = percentile_sorted(&sorted, 0.50);
    let q3 = percentile_sorted(&sorted, 0.75);
    Some(StatsSummary {
        count,
        mean,
        median,
        q1,
        q3,
        iqr: q3 - q1,
        min: sorted[0],
        max: sorted[count - 1],
    })
}

#[derive(Clone, Copy, Debug)]
pub struct LogLogFit {
    pub slope: f64,
    pub intercept: f64,
    pub r_squared: f64,
}

/// Ajusta `ln(y) = slope * ln(x) + intercept` para medir leyes de escalado `O(N^alpha)`.
pub fn log_log_regression(xs: &[f64], ys: &[f64]) -> Option<LogLogFit> {
    if xs.len() != ys.len() || xs.len() < 2 {
        return None;
    }
    let mut lx = Vec::with_capacity(xs.len());
    let mut ly = Vec::with_capacity(ys.len());
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        if x <= 0.0 || y <= 0.0 {
            return None;
        }
        lx.push(x.ln());
        ly.push(y.ln());
    }
    let n = lx.len() as f64;
    let mean_x = lx.iter().sum::<f64>() / n;
    let mean_y = ly.iter().sum::<f64>() / n;

    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for (&x, &y) in lx.iter().zip(ly.iter()) {
        let dx = x - mean_x;
        let dy = y - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    if sxx == 0.0 {
        return None;
    }
    let slope = sxy / sxx;
    let intercept = mean_y - slope * mean_x;
    let r_squared = if syy == 0.0 {
        1.0
    } else {
        (sxy * sxy) / (sxx * syy)
    };
    Some(LogLogFit {
        slope,
        intercept,
        r_squared,
    })
}

#[derive(Clone, Copy, Debug)]
pub struct McNemarResult {
    pub both: u64,
    pub neither: u64,
    pub only_a: u64,
    pub only_b: u64,
    pub chi2_corrected: f64,
    pub p_value: f64,
}

fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let ans = t
        * (-z * z - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587
                                        + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    if x >= 0.0 {
        ans
    } else {
        2.0 - ans
    }
}

/// Test pareado de McNemar con corrección de continuidad de Edwards (para comparativas A/B).
pub fn mcnemar_test(outcomes_a: &[bool], outcomes_b: &[bool]) -> Option<McNemarResult> {
    if outcomes_a.len() != outcomes_b.len() {
        return None;
    }
    let mut both = 0u64;
    let mut neither = 0u64;
    let mut only_a = 0u64;
    let mut only_b = 0u64;
    for (&a, &b) in outcomes_a.iter().zip(outcomes_b.iter()) {
        match (a, b) {
            (true, true) => both += 1,
            (false, false) => neither += 1,
            (true, false) => only_a += 1,
            (false, true) => only_b += 1,
        }
    }
    let disc = (only_a + only_b) as f64;
    let (chi2_corrected, p_value) = if disc == 0.0 {
        (0.0, 1.0)
    } else {
        let diff = ((only_a as f64) - (only_b as f64)).abs();
        let num = (diff - 1.0).max(0.0);
        let chi2 = (num * num) / disc;
        let p = erfc_approx((chi2 * 0.5).sqrt());
        (chi2, p)
    };
    Some(McNemarResult {
        both,
        neither,
        only_a,
        only_b,
        chi2_corrected,
        p_value,
    })
}

/// Añade una fila a un archivo CSV, escribiendo la cabecera solo si el archivo está vacío o no existe.
pub fn append_csv_row(path: &Path, header: &str, row: &str) -> io::Result<()> {
    let need_header = match std::fs::metadata(path) {
        Ok(meta) => meta.len() == 0,
        Err(_) => true,
    };
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    if need_header {
        writeln!(file, "{}", header)?;
    }
    writeln!(file, "{}", row)?;
    Ok(())
}
