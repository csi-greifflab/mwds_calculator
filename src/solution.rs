//! Compact solution state with domination counts and incremental fitness.
//!
//! Membership is a bitset; `dom_count[v]` is the number of selected vertices in
//! the closed neighborhood of `v` (itself + neighbors). A vertex is dominated
//! iff `dom_count[v] >= 1`; the whole graph is dominated iff
//! `uncovered_count == 0`.
//!
//! Fitness (the preserved edge-weight objective):
//!     fitness(S) = sum of edge weights incident to >=1 selected vertex
//!                 + penalty * |S|        (penalty = 0.01)
//! Adding/removing a vertex updates only its closed neighborhood and the
//! edges it newly covers/uncoverages, so each mutation is O(deg(v)).

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::rc::Rc;

use crate::graph::Graph;

/// Max-heap item keyed by heuristic value, breaking ties by lowest index (so
/// the popped item is the argmax with the reference's lowest-label tie-break).
/// A version counter supports lazy invalidation of stale entries.
#[derive(PartialEq, Eq)]
struct HeapItem {
    val: u64, // packed bit pattern of the f64 value (see pack)
    idx: usize,
    ver: u64,
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Greater value first; on ties, lower index first.
        self.val
            .cmp(&other.val)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Pack an f64 into a u64 that preserves total order (for heap keying). NaN is
/// mapped to the smallest value so it is never chosen.
#[inline]
fn pack_f64(x: f64) -> u64 {
    if x.is_nan() {
        return 0;
    }
    let bits = x.to_bits();
    if x >= 0.0 {
        bits ^ 0x8000_0000_0000_0000
    } else {
        !bits ^ 0x8000_0000_0000_0000
    }
}

#[derive(Clone)]
pub struct SolutionState {
    pub graph: Rc<Graph>,
    pub members: Vec<bool>,
    pub dom_count: Vec<u32>,
    pub selected_count: usize,
    pub uncovered_count: usize,
    pub fitness: f64,
    pub penalty: f64,
}

impl SolutionState {
    pub fn new_empty(graph: Rc<Graph>, penalty: f64) -> Self {
        let n = graph.n;
        SolutionState {
            graph,
            members: vec![false; n],
            dom_count: vec![0; n],
            selected_count: 0,
            uncovered_count: n,
            fitness: 0.0,
            penalty,
        }
    }

    pub fn from_nodes(graph: Rc<Graph>, nodes: &[u32], penalty: f64) -> Self {
        let mut s = Self::new_empty(graph, penalty);
        for &u in nodes {
            s.add(u as usize);
        }
        s
    }

    pub fn from_all_nodes(graph: Rc<Graph>, penalty: f64) -> Self {
        let mut s = Self::new_empty(graph, penalty);
        for u in 0..s.graph.n {
            s.add(u);
        }
        s
    }

    pub fn clear(&mut self) {
        self.members.fill(false);
        self.dom_count.fill(0);
        self.selected_count = 0;
        self.uncovered_count = self.graph.n;
        self.fitness = 0.0;
    }

    #[inline]
    pub fn is_dominating(&self) -> bool {
        self.uncovered_count == 0
    }

    /// Select vertex `u`. O(deg(u)).
    pub fn add(&mut self, u: usize) {
        if self.members[u] {
            return;
        }
        self.members[u] = true;
        self.selected_count += 1;
        let mut added = self.penalty;
        if self.dom_count[u] == 0 {
            self.uncovered_count -= 1;
        }
        self.dom_count[u] += 1;
        for (v, w) in self.graph.neighbors(u) {
            if self.dom_count[v] == 0 {
                self.uncovered_count -= 1;
            }
            self.dom_count[v] += 1;
            if !self.members[v] {
                added += w;
            }
        }
        self.fitness += added;
    }

    /// Remove vertex `u`. O(deg(u)).
    pub fn remove(&mut self, u: usize) {
        if !self.members[u] {
            return;
        }
        // Edges (u,v) with v not selected were charged to u; remove them.
        let mut sub = self.penalty;
        for (v, w) in self.graph.neighbors(u) {
            if !self.members[v] {
                sub += w;
            }
        }
        self.fitness -= sub;
        self.members[u] = false;
        self.selected_count -= 1;
        self.dom_count[u] -= 1;
        if self.dom_count[u] == 0 {
            self.uncovered_count += 1;
        }
        for (v, _) in self.graph.neighbors(u) {
            self.dom_count[v] -= 1;
            if self.dom_count[v] == 0 {
                self.uncovered_count += 1;
            }
        }
    }

    /// Brute-force fitness (each edge counted once), for verifying the
    /// incremental update. O(E).
    pub fn fitness_brute(&self) -> f64 {
        let mut total = 0.0;
        for u in 0..self.graph.n {
            for (v, w) in self.graph.neighbors(u) {
                if v > u && (self.members[u] || self.members[v]) {
                    total += w;
                }
            }
        }
        total + self.penalty * self.selected_count as f64
    }

    pub fn selected_nodes(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.selected_count);
        for u in 0..self.graph.n {
            if self.members[u] {
                out.push(u as u32);
            }
        }
        out
    }

    /// Is `u` removable while staying dominating? True iff every vertex in the
    /// closed neighborhood of `u` has domination count >= 2.
    #[inline]
    pub fn removable(&self, u: usize) -> bool {
        if self.dom_count[u] < 2 {
            return false;
        }
        for (v, _) in self.graph.neighbors(u) {
            if self.dom_count[v] < 2 {
                return false;
            }
        }
        true
    }

    /// Greedy repair: add the best heuristic node until dominating.
    ///
    /// Incremental (plan algorithmic change #3): per-candidate gain `wsondn[c]`
    /// (sum of weighted degrees of c's currently-undominated neighbors) is
    /// computed once in O(E) and updated only along the closed neighborhood of
    /// each added vertex. A max-heap per heuristic (with lazy invalidation via a
    /// version counter) yields the argmax in O(log V), so repair is
    /// O(E + k log V) instead of k repeated graph-wide passes. The heuristic
    /// values and the lowest-index tie-break are identical to per-step
    /// recomputation, so the result matches the reference repair exactly.
    pub fn repair(&mut self, rng: &mut ChaCha8Rng) {
        let n = self.graph.n;
        // wsondn[c] and a version counter for lazy heap invalidation.
        let mut wsondn = vec![0f64; n];
        let mut ver = vec![0u64; n];
        let mut heaps: [BinaryHeap<HeapItem>; 3] = [
            BinaryHeap::new(),
            BinaryHeap::new(),
            BinaryHeap::new(),
        ];
        for c in 0..n {
            let mut s = 0.0;
            for (v, _) in self.graph.neighbors(c) {
                if self.dom_count[v] == 0 {
                    s += self.graph.weighted_degree[v];
                }
            }
            wsondn[c] = s;
            let deg = self.graph.degree[c] as f64;
            let wd = self.graph.weighted_degree[c];
            let v0 = if wd > 0.0 { deg / wd } else { 0.0 };
            let v1 = if wd > 0.0 { s / wd } else { 0.0 };
            let v2 = if wd > 0.0 { (s * deg) / wd } else { 0.0 };
            heaps[0].push(HeapItem { val: pack_f64(v0), idx: c, ver: 0 });
            heaps[1].push(HeapItem { val: pack_f64(v1), idx: c, ver: 0 });
            heaps[2].push(HeapItem { val: pack_f64(v2), idx: c, ver: 0 });
        }

        while !self.is_dominating() {
            let h = rng.gen_range(0u32..3u32) as usize;
            // Pop the best non-stale candidate for the chosen heuristic.
            let best = loop {
                match heaps[h].pop() {
                    None => break usize::MAX,
                    Some(item) => {
                        let c = item.idx;
                        if self.members[c] {
                            continue;
                        }
                        // h1 (index 0) is static; h2/h3 use version invalidation.
                        if h != 0 && ver[c] != item.ver {
                            continue;
                        }
                        break c;
                    }
                }
            };
            if best == usize::MAX {
                // Defensive fallback: no heap candidate (should not happen before
                // dominating). Fall back to any undominated non-selected vertex.
                let mut fb = usize::MAX;
                for c in 0..n {
                    if !self.members[c] && self.dom_count[c] == 0 {
                        fb = c;
                        break;
                    }
                }
                if fb == usize::MAX {
                    break;
                }
                self.add(fb);
                continue;
            }

            // Vertices that become dominated by adding `best` (dom_count 0->1).
            let mut newly_dominated: Vec<usize> = Vec::new();
            if self.dom_count[best] == 0 {
                newly_dominated.push(best);
            }
            for (v, _) in self.graph.neighbors(best) {
                if self.dom_count[v] == 0 {
                    newly_dominated.push(v);
                }
            }
            self.add(best);
            // Each newly-dominated v no longer contributes to its neighbors' wsondn.
            for v in newly_dominated {
                let wdv = self.graph.weighted_degree[v];
                for (c, _) in self.graph.neighbors(v) {
                    wsondn[c] -= wdv;
                    ver[c] += 1;
                    let deg = self.graph.degree[c] as f64;
                    let wd = self.graph.weighted_degree[c];
                    if wd > 0.0 {
                        heaps[1].push(HeapItem {
                            val: pack_f64(wsondn[c] / wd),
                            idx: c,
                            ver: ver[c],
                        });
                        heaps[2].push(HeapItem {
                            val: pack_f64((wsondn[c] * deg) / wd),
                            idx: c,
                            ver: ver[c],
                        });
                    }
                }
            }
        }
    }

    /// Sorted one-pass removal of redundant vertices. A selected vertex is
    /// removable when its whole closed neighborhood has domination count >= 2;
    /// removals only reduce removability, so candidates are sorted once by the
    /// removal heuristic (weighted degree / degree, descending) and checked
    /// once. This is equivalent to the reference's recompute-and-pick-max but
    /// O(V log V + E) instead of O(V*(V+E)).
    pub fn improve(&mut self) {
        let mut cands: Vec<(usize, f64)> = (0..self.graph.n)
            .filter(|&v| self.members[v])
            .map(|v| {
                let deg = self.graph.degree[v] as f64;
                let wd = self.graph.weighted_degree[v];
                let h = if deg > 0.0 { wd / deg } else { 0.0 };
                (v, h)
            })
            .collect();
        // Descending heuristic; ties broken by ascending index (lowest label).
        cands.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        for (v, _) in cands {
            if self.removable(v) {
                self.remove(v);
            }
        }
    }

    /// Build a neighboring solution. Parent nodes are always retained; extra
    /// nodes are added with probability beta * probability_vector[node].
    /// Returns the mutated node set as a fresh SolutionState.
    pub fn mutate(&self, prob_vector: &[f64], beta: f64, rng: &mut ChaCha8Rng) -> SolutionState {
        let mut nodes: Vec<u32> = Vec::new();
        for node in 0..self.graph.n {
            let r1: f64 = rng.gen();
            if r1 < beta {
                let r2: f64 = rng.gen();
                if r2 < prob_vector[node] {
                    nodes.push(node as u32);
                } else if self.members[node] {
                    nodes.push(node as u32);
                }
            } else if self.members[node] {
                nodes.push(node as u32);
            }
        }
        SolutionState::from_nodes(self.graph.clone(), &nodes, self.penalty)
    }

    /// Random feasible solution: add random vertices until dominating.
    pub fn random_solution(&mut self, rng: &mut ChaCha8Rng) {
        self.clear();
        let n = self.graph.n;
        while !self.is_dominating() {
            let u = rng.gen_range(0..n);
            self.add(u);
        }
    }
}
