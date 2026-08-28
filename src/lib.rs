//! PyO3 bindings: `solve_batch(graphs, config, seed, thread_count)`.
//!
//! Python keeps CSV validation, configuration, and output formatting; the full
//! search runs natively. Graphs are passed as {name: [(u, v, w), ...]} edge
//! lists. The native call solves all components of all graphs and returns one
//! result per graph.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::collections::HashMap;

mod graph;
mod search;
mod solution;

use graph::Graph;
use search::{solve_component, Config};
use solution::SolutionState;

#[pyclass]
#[derive(Clone)]
pub struct SolveResult {
    #[pyo3(get)]
    pub dominating_set: Vec<String>,
    #[pyo3(get)]
    pub doublets: Vec<Vec<String>>,
    #[pyo3(get)]
    pub isolated_nodes: Vec<String>,
    #[pyo3(get)]
    pub iterations: usize,
    #[pyo3(get)]
    pub fitness: f64,
}

/// FNV-1a hash for stable, process-independent seed derivation (std HashMap
/// uses randomized hashing and must not be used for seeding).
fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn get_usize(d: &Bound<PyDict>, k: &str) -> PyResult<usize> {
    d.get_item(k)?
        .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(k.to_string()))?
        .extract()
}

fn get_f64(d: &Bound<PyDict>, k: &str) -> PyResult<f64> {
    d.get_item(k)?
        .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(k.to_string()))?
        .extract()
}

fn parse_config(d: &Bound<PyDict>) -> PyResult<Config> {
    let population_size = get_usize(d, "population_size")?;
    let max_trials = get_usize(d, "max_trials")?;
    let max_iterations = get_usize(d, "max_iterations")?;
    let onlooker_bees = get_usize(d, "onlooker_bees")?;
    let dv = get_usize(d, "d")?;
    let beta = get_f64(d, "beta")?;
    let lmbda = get_f64(d, "lmbda")?;
    let mu1 = get_f64(d, "mu1")?;
    let mu2 = get_f64(d, "mu2")?;
    let small_value = get_f64(d, "small_value")?;
    let penalty = match d.get_item("penalty")? {
        Some(x) => x.extract()?,
        None => 0.01,
    };
    let best_n = match d.get_item("best_n")? {
        Some(x) => x.extract()?,
        None => {
            if dv == 0 {
                population_size
            } else {
                (population_size + dv / 2) / dv
            }
        }
    };
    Ok(Config {
        population_size,
        max_trials,
        max_iterations,
        onlooker_bees,
        best_n,
        beta,
        lmbda,
        mu1,
        mu2,
        small_value,
        penalty,
    })
}

/// Solve every connected component of a single graph and combine the results.
struct ComponentJob {
    name: String,
    graph: Graph,
    seed: u64,
}

struct GraphMeta {
    doublets: Vec<Vec<String>>,
    isolates: Vec<String>,
}

fn build_pool(thread_count: usize) -> PyResult<rayon::ThreadPool> {
    let mut builder = rayon::ThreadPoolBuilder::new();
    if thread_count > 0 {
        builder = builder.num_threads(thread_count);
    }
    builder
        .build()
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
}

/// Solve a batch of graphs.
///
/// graphs: {name: [(u, v, weight), ...]}
/// config: dict of algorithm parameters
/// seed: base RNG seed
/// thread_count: number of native threads (0 = use all cores)
///
/// Each connected component of every graph is an independent solve job. Jobs
/// are run through a single Rayon pool (graphs/components first). Per-job RNG
/// streams are derived deterministically, so the result is independent of
/// thread scheduling. Small batches (fewer than two jobs) run serially to avoid
/// pool overhead.
#[pyfunction]
fn solve_batch<'py>(
    graphs: &Bound<'py, PyAny>,
    config: &Bound<'py, PyAny>,
    seed: u64,
    thread_count: usize,
) -> PyResult<HashMap<String, SolveResult>> {
    let graphs_dict = graphs.downcast::<PyDict>()?;
    let config_dict = config.downcast::<PyDict>()?;
    let cfg = parse_config(config_dict)?;

    let mut parsed: Vec<(String, Vec<(String, String, f64)>)> = Vec::new();
    for (k, v) in graphs_dict.iter() {
        let name: String = k.extract()?;
        let edges: Vec<(String, String, f64)> = v.extract()?;
        parsed.push((name, edges));
    }

    // Decompose every graph into independent component jobs. Isolates and
    // doublets are recorded without solving (they contribute no vertices to
    // the final dominating set).
    let mut jobs: Vec<ComponentJob> = Vec::new();
    let mut meta: HashMap<String, GraphMeta> = HashMap::new();
    for (name, edges) in parsed {
        let graph = Graph::from_edges(edges);
        let comps = graph.components();
        let graph_seed = seed ^ fnv1a(&name);
        let mut doublets: Vec<Vec<String>> = Vec::new();
        let mut isolates: Vec<String> = Vec::new();
        for (ci, comp) in comps.iter().enumerate() {
            match comp.len() {
                1 => isolates.push(graph.labels[comp[0] as usize].clone()),
                2 => doublets.push(
                    comp.iter()
                        .map(|&i| graph.labels[i as usize].clone())
                        .collect(),
                ),
                _ => {
                    let sub = graph.subgraph(comp);
                    let comp_seed = graph_seed ^ ((ci as u64).wrapping_mul(2654435761u64));
                    jobs.push(ComponentJob { name: name.clone(), graph: sub, seed: comp_seed });
                }
            }
        }
        meta.insert(name, GraphMeta { doublets, isolates });
    }

    // Solve: serial for tiny batches, Rayon otherwise.
    let solved: Vec<(String, Vec<String>, usize, f64)> = if jobs.len() < 2 {
        jobs.into_iter()
            .map(|j| {
                let (labels, iters, fit) =
                    solve_component(std::rc::Rc::new(j.graph), &cfg, j.seed);
                (j.name, labels, iters, fit)
            })
            .collect()
    } else {
        let pool = build_pool(thread_count)?;
        pool.install(|| {
            jobs.into_par_iter()
                .map(|j| {
                    let (labels, iters, fit) =
                        solve_component(std::rc::Rc::new(j.graph), &cfg, j.seed);
                    (j.name, labels, iters, fit)
                })
                .collect()
        })
    };

    // Combine component results per graph.
    let mut out: HashMap<String, SolveResult> = HashMap::new();
    for (name, m) in meta {
        out.insert(
            name,
            SolveResult {
                dominating_set: Vec::new(),
                doublets: m.doublets,
                isolated_nodes: m.isolates,
                iterations: 0,
                fitness: 0.0,
            },
        );
    }
    for (name, labels, iters, fit) in solved {
        let r = out
            .get_mut(&name)
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(name.clone()))?;
        r.dominating_set.extend(labels);
        if iters > r.iterations {
            r.iterations = iters;
        }
        r.fitness += fit;
    }
    for r in out.values_mut() {
        r.dominating_set.sort();
    }
    Ok(out)
}

/// Verify a solution's incremental fitness against the brute computation.
/// Returns (incremental_fitness, brute_fitness, is_dominating). Used by tests.
#[pyfunction]
fn verify_fitness(
    edges: Vec<(String, String, f64)>,
    nodes: Vec<String>,
    penalty: f64,
) -> PyResult<(f64, f64, bool)> {
    let graph = Graph::from_edges(edges);
    let mut selected: Vec<u32> = Vec::new();
    for l in &nodes {
        match graph.label_to_idx.get(l) {
            Some(&i) => selected.push(i),
            None => {
                return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                    "unknown label: {l}"
                )))
            }
        }
    }
    let g = std::rc::Rc::new(graph);
    let sol = SolutionState::from_nodes(g, &selected, penalty);
    Ok((sol.fitness, sol.fitness_brute(), sol.is_dominating()))
}

/// Fuzz the incremental add/remove fitness against the brute computation.
/// Performs `ops` random add/remove steps and returns false if the incremental
/// fitness ever drifts from the brute value. Strongly validates domination
/// counts and the incremental objective.
#[pyfunction]
fn fuzz_fitness(
    edges: Vec<(String, String, f64)>,
    seed: u64,
    penalty: f64,
    ops: usize,
) -> PyResult<bool> {
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let graph = Graph::from_edges(edges);
    let g = std::rc::Rc::new(graph);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut sol = SolutionState::new_empty(g, penalty);
    let n = sol.graph.n;
    for u in 0..n {
        sol.add(u);
    }
    if (sol.fitness - sol.fitness_brute()).abs() > 1e-9 {
        return Ok(false);
    }
    for _ in 0..ops {
        if n == 0 {
            break;
        }
        if sol.selected_count == 0 {
            sol.add(rng.gen_range(0..n));
        } else if sol.selected_count == n {
            sol.remove(rng.gen_range(0..n));
        } else if rng.gen::<bool>() {
            sol.add(rng.gen_range(0..n));
        } else {
            sol.remove(rng.gen_range(0..n));
        }
        if (sol.fitness - sol.fitness_brute()).abs() > 1e-9 {
            return Ok(false);
        }
        // domination count invariant: a vertex is dominated iff dom_count>0
        let mut uncovered = 0usize;
        for v in 0..n {
            if sol.dom_count[v] == 0 {
                uncovered += 1;
            }
        }
        if uncovered != sol.uncovered_count {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Verify that improve() keeps a solution dominating and that incremental
/// fitness still agrees with brute after removals. Returns
/// (before_inc, before_brute, before_dom, after_inc, after_brute, after_dom).
#[pyfunction]
fn verify_improve(
    edges: Vec<(String, String, f64)>,
    penalty: f64,
) -> PyResult<(f64, f64, bool, f64, f64, bool)> {
    let graph = Graph::from_edges(edges);
    let g = std::rc::Rc::new(graph);
    let mut sol = SolutionState::from_all_nodes(g, penalty);
    let (bi, bb, bd) = (sol.fitness, sol.fitness_brute(), sol.is_dominating());
    sol.improve();
    let (ai, ab, ad) = (sol.fitness, sol.fitness_brute(), sol.is_dominating());
    Ok((bi, bb, bd, ai, ab, ad))
}

#[pymodule]
fn mwds_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve_batch, m)?)?;
    m.add_function(wrap_pyfunction!(verify_fitness, m)?)?;
    m.add_function(wrap_pyfunction!(fuzz_fitness, m)?)?;
    m.add_function(wrap_pyfunction!(verify_improve, m)?)?;
    m.add_class::<SolveResult>()?;
    Ok(())
}
