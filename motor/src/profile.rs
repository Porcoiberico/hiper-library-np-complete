/// Perfil paramétrico de búsqueda local seleccionable en tiempo de ejecución.
#[derive(Clone, Copy, Debug)]
pub struct SearchProfile {
    pub name: &'static str,
    pub directed_prob: f64,
    pub lambda_pen: f64,
    pub tabu_factor: f64,
    pub enable_compound_moves: bool,
    pub evaporate_factor: Option<f64>,
}

impl SearchProfile {
    /// Cartera estándar de 5 estrategias.
    pub fn default_portfolio() -> [SearchProfile; 5] {
        [
            SearchProfile {
                name: "ExplotacionRapida",
                directed_prob: 0.85,
                lambda_pen: 0.30,
                tabu_factor: 0.65,
                enable_compound_moves: false,
                evaporate_factor: None,
            },
            SearchProfile {
                name: "Balanceado",
                directed_prob: 0.75,
                lambda_pen: 0.80,
                tabu_factor: 1.00,
                enable_compound_moves: false,
                evaporate_factor: None,
            },
            SearchProfile {
                name: "EscapeGLS",
                directed_prob: 0.70,
                lambda_pen: 2.50,
                tabu_factor: 1.80,
                enable_compound_moves: false,
                evaporate_factor: None,
            },
            SearchProfile {
                name: "VnsCompound",
                directed_prob: 0.60,
                lambda_pen: 1.50,
                tabu_factor: 1.35,
                enable_compound_moves: true,
                evaporate_factor: None,
            },
            SearchProfile {
                name: "Diversificacion",
                directed_prob: 0.45,
                lambda_pen: 1.20,
                tabu_factor: 2.20,
                enable_compound_moves: true,
                evaporate_factor: Some(0.75),
            },
        ]
    }
}
