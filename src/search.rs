//! ABC-EDA search loop over a single connected component.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::rc::Rc;

use crate::graph::Graph;
use crate::solution::SolutionState;

pub struct Config {
    pub population_size: usize,
    pub max_trials: usize,
    pub max_iterations: usize,
    pub onlooker_bees: usize,
    pub best_n: usize,
    pub beta: f64,
    pub lmbda: f64,
    pub mu1: f64,
    pub mu2: f64,
    pub small_value: f64,
    pub penalty: f64,
}

/// Index of the minimum-fitness solution in the population.
fn argmin_fitness(pop: &[SolutionState]) -> usize {
    let mut best = 0usize;
    for i in 1..pop.len() {
        if pop[i].fitness < pop[best].fitness {
            best = i;
        }
    }
    best
}

fn init_prob_v(pop: &[SolutionState], config: &Config) -> Vec<f64> {
    let n = pop[0].graph.n;
    let mut idx: Vec<usize> = (0..pop.len()).collect();
    idx.sort_by(|&a, &b| {
        pop[a].fitness
            .partial_cmp(&pop[b].fitness)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let bn = config.best_n.min(pop.len());
    let mut count = vec![0u32; n];
    for i in 0..bn {
        for &u in pop[idx[i]].selected_nodes().iter() {
            count[u as usize] += 1;
        }
    }
    let mut pv = vec![config.small_value; n];
    for u in 0..n {
        if count[u] > 0 {
            pv[u] = count[u] as f64 / bn as f64;
        }
    }
    pv
}

fn update_prob_v(pop: &[SolutionState], prob: &mut Vec<f64>, config: &Config) {
    let n = pop[0].graph.n;
    let mut idx: Vec<usize> = (0..pop.len()).collect();
    idx.sort_by(|&a, &b| {
        pop[a].fitness
            .partial_cmp(&pop[b].fitness)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let bn = config.best_n.min(pop.len());
    let mut count = vec![0u32; n];
    for i in 0..bn {
        for &u in pop[idx[i]].selected_nodes().iter() {
            count[u as usize] += 1;
        }
    }
    for u in 0..n {
        if count[u] > 0 {
            prob[u] = (1.0 - config.lmbda) * prob[u]
                + config.lmbda * (count[u] as f64 / bn as f64);
        }
    }
}

fn emp_bee_phase(sol: &mut SolutionState, prob: &[f64], config: &Config, rng: &mut ChaCha8Rng) {
    let mut trials = 0usize;
    while trials <= config.max_trials {
        let mut mutation = sol.mutate(prob, config.beta, rng);
        mutation.repair(rng);
        mutation.improve();
        if mutation.fitness < sol.fitness {
            *sol = mutation;
            trials = 0;
        } else {
            trials += 1;
        }
    }
}

fn scout_bee_phase(
    sol: &mut SolutionState,
    best: &SolutionState,
    config: &Config,
    rng: &mut ChaCha8Rng,
) {
    if rng.gen::<f64>() < config.mu1 {
        sol.random_solution(rng);
    } else {
        sol.clear();
        for u in 0..best.graph.n {
            if best.members[u] && rng.gen::<f64>() < config.mu2 {
                sol.add(u);
            }
        }
        sol.repair(rng);
    }
}

fn onlooker_bee_phase(
    pop: &mut Vec<SolutionState>,
    prob: &[f64],
    config: &Config,
    rng: &mut ChaCha8Rng,
) {
    let pop_len = pop.len();
    for _ in 0..config.onlooker_bees {
        let index = rng.gen_range(0..pop_len);
        let mut new_sol = pop[index].mutate(prob, config.beta, rng);
        new_sol.repair(rng);
        new_sol.improve();
        if new_sol.fitness < pop[index].fitness {
            pop[index] = new_sol;
        }
    }
}

/// Solve a single component. Returns (selected node labels, log_iteration,
/// fitness).
#[allow(unused_assignments)] // best_iteration fallback initialization
pub fn solve_component(
    graph: Rc<Graph>,
    config: &Config,
    seed: u64,
) -> (Vec<String>, usize, f64) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let penalty = config.penalty;

    // Initial population.
    let mut population: Vec<SolutionState> = Vec::with_capacity(config.population_size);
    let mut s0 = SolutionState::new_empty(graph.clone(), penalty);
    s0.repair(&mut rng);
    population.push(s0);
    let mut s1 = SolutionState::from_all_nodes(graph.clone(), penalty);
    s1.improve();
    population.push(s1);
    for _ in 2..config.population_size {
        let mut s = SolutionState::new_empty(graph.clone(), penalty);
        s.random_solution(&mut rng);
        population.push(s);
    }

    let mut best_solution = population[argmin_fitness(&population)].clone();
    let mut best_iteration = best_solution.clone();
    let mut prob_vector = init_prob_v(&population, config);

    let mut iterations = 0usize;
    let mut log_iteration = 1usize;
    let mut local_iterations = config.max_iterations;
    while iterations <= local_iterations {
        iterations += 1;
        for bee in 0..config.population_size {
            emp_bee_phase(&mut population[bee], &prob_vector, config, &mut rng);
            best_iteration = population[argmin_fitness(&population)].clone();
            scout_bee_phase(&mut population[bee], &best_iteration, config, &mut rng);
        }
        onlooker_bee_phase(&mut population, &prob_vector, config, &mut rng);
        best_iteration = population[argmin_fitness(&population)].clone();
        update_prob_v(&population, &mut prob_vector, config);
        if best_iteration.fitness < best_solution.fitness {
            log_iteration = iterations;
            best_solution = best_iteration.clone();
            if iterations > local_iterations / 2 {
                local_iterations += 1;
            }
        }
    }

    let labels: Vec<String> = best_solution
        .selected_nodes()
        .iter()
        .map(|&u| best_solution.graph.labels[u as usize].clone())
        .collect();
    (labels, log_iteration, best_solution.fitness)
}
