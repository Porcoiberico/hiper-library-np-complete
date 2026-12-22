# Hiper library for NP-Complete problems

[![Crates.io](https://img.shields.io/crates/v/np-motor.svg)](https://crates.io/crates/np-motor)
[![docs.rs](https://docs.rs/np-motor/badge.svg)](https://docs.rs/np-motor)


Motor genérico y modular en **Rust** de metaheurísticas híbridas (Búsqueda Local, Tabú, Guided Local Search, VNS y Algoritmos Meméticos síncronos/asíncronos) con selección adaptativa de operadores mediante **aprendizaje por refuerzo (Q-learning compartido)**.

El proyecto separa la librería genérica (`motor`) de los binarios de validación (`app`), demostrando el mismo motor sobre **tres dominios combinatorios distintos**:

1. **N-Reinas con reinas fijas** (CSP por permutación — escalado hasta **10.000.000** de variables y alta rigidez `K/N` de hasta `0.94`).
2. **Coloreado de grafos (k-Coloring)** (CSP de asignación general `0..k`, sin permutación, con cadenas de Kempe acotadas).
3. **Problema del Viajante (TSP euclídeo)** (optimización combinatoria de coste mínimo con 2-opt, double-bridge 4-opt y cruce OX).

> **Alcance:** Al ser un motor estocástico de metaheurísticas, está diseñado para encontrar soluciones factibles o de muy bajo coste a gran escala y en poca memoria. A diferencia de un solver exacto (SAT/SMT/CP-SAT), no demuestra insatisfactibilidad ni optimalidad global.

---

## Arquitectura del workspace

```text
.
├── motor/                    # Librería genérica reutilizable
│   ├── Cargo.toml
│   ├── README.md
│   └── src/
│       ├── lib.rs            # Re-exports públicos y tests unitarios
│       ├── traits.rs         # Traits Problem y MemeticProblem
│       ├── compact.rs        # BitSet, NibbleCounters, PrefixCounts, FreeSelectIndex, CompactGls
│       ├── engine.rs         # Búsqueda local paralela y reparación
│       ├── memetic.rs        # Memético asíncrono/síncrono y cycle_crossover_u32
│       ├── tabu.rs           # Memoria Tabú
│       ├── gls.rs            # Guided Local Search
│       ├── rl.rs             # Q-learning compartido (SharedQTable, LocalAgent, encode_state)
│       ├── profile.rs        # Cartera de perfiles SearchProfile
│       ├── metrics.rs        # summarize, mcnemar_test, log_log_regression, CSV
│       ├── sys.rs            # Planificación por RAM y fijado de hilos
│       └── rng.rs            # FastRng
└── app/                      # Ejemplos y benchmarks CLI
    ├── Cargo.toml
    └── src/
        ├── main.rs           # N-Reinas (estándar memético + variante ULTRA comprimida)
        └── bin/
            ├── coloreado.rs  # Coloreado de grafos (k-Coloring)
            └── tsp.rs        # Problema del viajante (TSP con 2-opt)
```

---

## Requisitos

- **Rust** (toolchain estable con Cargo, edición 2021).

---

## Instalación y uso (`np-motor`)

Añade la librería desde [crates.io](https://crates.io/crates/np-motor):

```bash
cargo add np-motor

```toml
[dependencies]
motor = { git = "https://github.com/Porcoiberico/hiper-library-np-complete" }
```

Después implementa `Problem` (y opcionalmente `MemeticProblem`) para tu dominio y llama a `run_parallel_with_q`, `run_memetic_async_with_q` o `run_memetic_sync_with_q`.

---

## Tests y documentación

```bat
cargo test --workspace
cargo doc -p motor --no-deps --open
```

La suite unitaria de `motor` (`7/7` en verde) cubre:
- `BitSet` y `count_ones`
- `NibbleCounters` (incluyendo desbordamiento por encima de `15` y decremento hasta `0`)
- `PrefixCounts` en rangos
- `FreeSelectIndex` (mapeo exacto de índices libres)
- `cycle_crossover_u32` (preservación de permutación)
- `summarize`, `mcnemar_test` y `log_log_regression`
- `encode_state` y `SharedQTable`

---

## Ejecución de los ejemplos y benchmarks

Clona el repositorio y compila en modo `release`:

```bat
git clone https://github.com/Porcoiberico/hiper-library-np-complete.git
cd hiper-library-np-complete
cargo build --release --workspace
```

### 1. N-Reinas (`app`)

```bat
:: Escalabilidad ULTRA homogénea (K/N = 0.40) con 1 hilo y 4 hilos
cargo run -p app --release -- --mode ultra-bench --scales 100000,1000000,10000000 --ratio 0.40 --workers 1 --reps 5 --csv res_ultra_h1.csv
cargo run -p app --release -- --mode ultra-bench --scales 100000,1000000,10000000 --ratio 0.40 --workers 4 --reps 5 --csv res_ultra_h4.csv

:: Modo memético estándar (async / sync / ls) y rigidez alta
cargo run -p app --release -- --mode async --n 10000 --ratio 0.90 --workers 4
cargo run -p app --release -- --mode sync  --n 10000 --ratio 0.90 --workers 4
cargo run -p app --release -- --mode ls    --n 10000 --ratio 0.90 --workers 4

:: Comparativa A/B (RL vs Estático con test de McNemar)
cargo run -p app --release -- --mode ab --n 1000 --ratio 0.94 --reps 30 --timeout 1.0 --csv res_ab_1000_r94.csv
```

Puedes consultar todas las flags con `cargo run -p app --release -- --help`.

### 2. Coloreado de grafos (`coloreado`)

```bat
cargo run -p app --release --bin coloreado -- --mode ls    --n 500 --k 3 --avg-deg 5.0
cargo run -p app --release --bin coloreado -- --mode async --n 500 --k 3 --avg-deg 7.0 --fixed-ratio 0.50
cargo run -p app --release --bin coloreado -- --mode ab    --n 500 --k 3 --avg-deg 5.5 --reps 20 --timeout 1.0
```

### 3. TSP euclídeo (`tsp`)

```bat
cargo run -p app --release --bin tsp -- --mode ls    --n 100 --steps 20000 --workers 4
cargo run -p app --release --bin tsp -- --mode async --n 100 --workers 4
cargo run -p app --release --bin tsp -- --mode ls    --n 300 --steps 40000 --workers 4
```

---

## Resultados experimentales

Todas las pruebas siguientes se ejecutaron en modo `--release` sobre una máquina con ~6,14–6,38 GiB de RAM disponible durante las baterías.

### N-Reinas — Escalabilidad ULTRA (`K/N = 0.40`, 5 repeticiones por escala)

| Escala `N` (`K` fijas) | Hilos | Éxito | Mediana total | IQR | Generación | Búsqueda + Verify | Dominios + Select |
| ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 100.000 (40.000) | 1 | 5/5 | 0,0349 s | 0,0055 s | 0,0019 s | 0,0330 s | 0,09 MB |
| 1.000.000 (400.000) | 1 | 5/5 | 0,4322 s | 0,0217 s | 0,0247 s | 0,4046 s | 0,91 MB |
| 10.000.000 (4.000.000) | 1 | 5/5 | 9,9747 s | 2,5765 s | 0,2786 s | 9,6969 s | 9,06 MB |
| 100.000 (40.000) | 4 | 5/5 | 0,0398 s | 0,0000 s | 0,0024 s | 0,0373 s | 0,09 MB |
| 1.000.000 (400.000) | 4 | 5/5 | 0,5491 s | 0,0316 s | 0,0226 s | 0,5290 s | 0,91 MB |
| 10.000.000 (4.000.000) | 4 | 5/5 | 10,9633 s | 0,7233 s | 0,2913 s | 10,6720 s | 9,06 MB |

- **Regresión log-log (`1h`):** `O(N^1.228)` (`R² = 0.9960`)
- **Regresión log-log (`4h`):** `O(N^1.220)` (`R² = 0.9986`)
- Con `K/N = 0.40`, 1 hilo supera ligeramente a 4 hilos porque la búsqueda es tan corta que el cuello de botella pasa a ser el ancho de banda de RAM y la verificación.

### N-Reinas — Memético estándar (`async`, `K/N = 0.40`, 4 hilos, 5 repeticiones)

| Escala `N` (`K` fijas) | Éxito | Mediana total | Preproc AC-3 | Dominios + Select |
| ---: | :---: | ---: | ---: | ---: |
| 1.000 (400) | 5/5 | 0,0057 s | 0,0001 s | 0,001 MB |
| 10.000 (4.000) | 5/5 | 0,0084 s | 0,0009 s | 0,011 MB |
| 50.000 (20.000) | 5/5 | 0,0112 s | 0,0028 s | 0,055 MB |
| 100.000 (40.000) | 5/5 | 0,0228 s | 0,0093 s | 0,111 MB |

### N-Reinas — Rigidez alta y comparativa A/B (RL vs Estático)

- **ULTRA (`4h`, 5 reps):** `K/N = 0.85` → `5/5` en `10k` (`0,0032 s`) y `100k` (`0,0381 s`). `K/N = 0.90` → `5/5` en `10k` (`0,0029 s`) y `100k` (`0,0483 s`).
- **Memético (`4h`, 5 reps):** `K/N = 0.90` → `5/5` en `1k` (`0,0008 s`) y `5k` (`0,0009 s`). `K/N = 0.94` (`N=1.000`) → `3/5` (`0,0024 s` mediana, `IQR 0,7089 s`, `maxCost=1`).
- **Modos (`N=10.000`, `K/N=0.90`, `4h`):** `async` (`0,0018 s`), `sync` (`0,0012 s`) y `ls` (`0,0026 s`), todos verificados.
- **A/B (`N=1.000`, `K=940`, 30 pares, `timeout=1,00 s`):** Estático `25/30` (media éxitos `0,0217 s`) vs RL `25/30` (media éxitos `0,0146 s`), misma mediana (`0,0005 s`), `ambos=25`, `ninguno=5`, `chi2=0,0000`, `p=1,0000` (`123.766` decisiones RL).

### Coloreado de grafos (`k-Coloring`, 4 hilos)

| Prueba | Resultado | Coste final | Tiempo | Notas |
| :--- | :---: | :---: | ---: | :--- |
| `ls`, `N=500`, `K=3`, `deg=5.0` | Verificado | 0 | 0,3892–0,4260 s | 134k–145k pasos |
| `async`, `N=500`, `K=3`, `deg=7.0`, 50% fijos | Verificado | 0 | 0,0009 s | 639 pasos |
| `async` / `sync`, `N=500`, `K=3`, `deg=5.0` | No resuelto | 17 | 1,4284 / 2,1362 s | `steps_per_child` corto y cruce uniforme destructivo por simetría de colores |
| `ab`, `N=500`, `K=3`, `deg=5.5`, 20 pares (`timeout=1,00 s`) | RL **3/20** vs Est **0/20** | — | Mediana RL 0,4941 s | `solo_RL=3`, `solo_Est=0`, `chi2=1,3333`, `p=0,2482` (`587.706` decisiones RL) |

### TSP euclídeo (4 hilos, frente a baseline Nearest Neighbor)

| Prueba | Baseline NN | Coste obtenido | Mejora vs NN | Tiempo |
| :--- | ---: | ---: | ---: | ---: |
| `ls`, `N=100`, 20.000 pasos | 10.532 | 7.963 | **+24,39 %** | 0,1707 s |
| `async`, `N=100`, 200 evals | 10.532 | 8.020 | **+23,85 %** | 0,3422 s |
| `ls`, `N=300`, 40.000 pasos | 16.921 | 14.850 | **+12,24 %** | 0,3343 s |

---

## Licencia

Distribuido bajo licencia **MIT**. Consulta el archivo [LICENSE](LICENSE) para más detalles.

## Créditos y licencia

Si utilizas, adaptas o te apoyas en **Hiper library for NP-Complete problems** (`motor` o `app`) en proyectos, trabajos académicos o publicaciones, se solicita dar crédito explícito indicando:

- **Autor:** Miguel García Alcover
- **Proyecto:** Hiper library for NP-Complete problems
- **Repositorio:** https://github.com/TU_USUARIO/hiper-library-np-complete

Consulta el archivo [LICENSE](LICENSE) para ver los términos completos de uso y atribución.

