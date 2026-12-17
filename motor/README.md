# motor

Núcleo reutilizable en Rust de **Hiper library for NP-Complete problems**: motor genérico de metaheurísticas híbridas (búsqueda local, tabú, GLS, VNS y memético asíncrono/síncrono) con selección adaptativa de operadores mediante Q-learning compartido.

## Uso rápido

Implementa el trait `Problem` (y opcionalmente `MemeticProblem`) y ejecuta el motor paralelo o memético:

```rust
use motor::{
    run_parallel_with_q, EngineConfig, FastRng, Problem, SearchProfile, SharedQTable,
};

// TuStruct debe implementar `Problem` (+ `Sync`).
// let shared_q = SharedQTable::new();
// let result = run_parallel_with_q(&problema, &config, &shared_q);
```

## Módulos principales

- `traits`: contratos `Problem` y `MemeticProblem`.
- `compact`: `BitSet`, `NibbleCounters`, `PrefixCounts`, `FreeSelectIndex`, `CompactGls`.
- `engine` y `memetic`: ejecución paralela de búsqueda local y evolución memética asíncrona/síncrona (`cycle_crossover_u32`).
- `rl` y `profile`: `SharedQTable`, `LocalAgent`, `encode_state` y cartera `SearchProfile`.
- `tabu` y `gls`: memoria tabú y Guided Local Search (`TabuMemory`, `GlsMemory`).
- `metrics`: `summarize`, `mcnemar_test`, `log_log_regression` y `append_csv_row`.
- `sys` y `rng`: planificación de recursos según RAM disponible, afinidad de hilos y `FastRng`.

## Licencia

MIT — consulta el archivo `LICENSE` en la raíz del repositorio.

## Créditos y licencia

Si utilizas, adaptas o te apoyas en **Hiper library for NP-Complete problems** (`motor` o `app`) en proyectos, trabajos académicos o publicaciones, se solicita dar crédito explícito indicando:

- **Autor:** Miguel García Alcover
- **Proyecto:** Hiper library for NP-Complete problems
- **Repositorio:** https://github.com/TU_USUARIO/hiper-library-np-complete

Consulta el archivo [LICENSE](LICENSE) para ver los términos completos de uso y atribución.
