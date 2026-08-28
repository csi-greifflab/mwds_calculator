//! Immutable CSR graph with dense label<->index mapping and component
//! decomposition. Edges are undirected; self-loops are dropped and parallel
//! edges collapsed (last weight wins), matching NetworkX's behavior.

use std::collections::HashMap;

pub struct Graph {
    pub n: usize,
    pub labels: Vec<String>,
    pub label_to_idx: HashMap<String, u32>,
    pub offsets: Vec<u32>,
    pub neighbors: Vec<u32>,
    pub weights: Vec<f64>,
    pub degree: Vec<u32>,
    pub weighted_degree: Vec<f64>,
}

impl Graph {
    /// Build a graph from a raw edge list. Self-loops are removed and parallel
    /// edges collapsed keeping the last weight seen (input order).
    pub fn from_edges(raw: Vec<(String, String, f64)>) -> Graph {
        let mut edge_map: HashMap<(String, String), f64> = HashMap::new();
        for (u, v, w) in &raw {
            if u == v {
                continue;
            }
            let key = if u <= v { (u.clone(), v.clone()) } else { (v.clone(), u.clone()) };
            edge_map.insert(key, *w);
        }

        // Collect labels from ALL edges (including self-loop-only vertices, which
        // become degree-0 isolates), matching NetworkX's node retention.
        let mut labels: Vec<String> = Vec::new();
        for (a, b, _) in &raw {
            labels.push(a.clone());
            labels.push(b.clone());
        }
        labels.sort();
        labels.dedup();

        let mut label_to_idx: HashMap<String, u32> = HashMap::with_capacity(labels.len());
        for (i, l) in labels.iter().enumerate() {
            label_to_idx.insert(l.clone(), i as u32);
        }
        let n = labels.len();

        let mut adj: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
        for ((a, b), w) in &edge_map {
            let ua = label_to_idx[a];
            let ub = label_to_idx[b];
            adj[ua as usize].push((ub, *w));
            adj[ub as usize].push((ua, *w));
        }
        Self::build(n, labels, label_to_idx, adj)
    }

    /// Build a subgraph induced by `comp` (global node indices), re-indexed to
    /// a local 0..k namespace. `comp` should be sorted ascending.
    pub fn subgraph(&self, comp: &[u32]) -> Graph {
        let n = comp.len();
        let mut local_idx = vec![u32::MAX; self.n];
        for (i, &g) in comp.iter().enumerate() {
            local_idx[g as usize] = i as u32;
        }
        let labels: Vec<String> = comp.iter().map(|&g| self.labels[g as usize].clone()).collect();
        let mut label_to_idx: HashMap<String, u32> = HashMap::with_capacity(n);
        for (i, l) in labels.iter().enumerate() {
            label_to_idx.insert(l.clone(), i as u32);
        }
        let mut adj: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
        for &g in comp {
            let u = local_idx[g as usize];
            for (v, w) in self.neighbors(g as usize) {
                let lv = local_idx[v];
                if lv != u32::MAX {
                    adj[u as usize].push((lv, w));
                }
            }
        }
        Self::build(n, labels, label_to_idx, adj)
    }

    fn build(
        n: usize,
        labels: Vec<String>,
        label_to_idx: HashMap<String, u32>,
        mut adj: Vec<Vec<(u32, f64)>>,
    ) -> Graph {
        // Deterministic CSR: sort each adjacency list by neighbor index.
        for a in adj.iter_mut() {
            a.sort_by_key(|(v, _)| *v);
        }
        let mut offsets = Vec::with_capacity(n + 1);
        let mut neighbors = Vec::new();
        let mut weights = Vec::new();
        let mut degree = Vec::with_capacity(n);
        let mut weighted_degree = Vec::with_capacity(n);
        let mut off = 0u32;
        for a in 0..n {
            offsets.push(off);
            let mut wd = 0.0;
            for &(v, w) in &adj[a] {
                neighbors.push(v);
                weights.push(w);
                wd += w;
            }
            degree.push(adj[a].len() as u32);
            weighted_degree.push(wd);
            off += adj[a].len() as u32;
        }
        offsets.push(off);
        Graph { n, labels, label_to_idx, offsets, neighbors, weights, degree, weighted_degree }
    }

    /// Iterate the neighbors of `u` as (neighbor_index, edge_weight).
    #[inline]
    pub fn neighbors(&self, u: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let start = self.offsets[u] as usize;
        let end = self.offsets[u + 1] as usize;
        self.neighbors[start..end]
            .iter()
            .zip(self.weights[start..end].iter())
            .map(|(&v, &w)| (v as usize, w))
    }

    /// Connected components as vectors of global node indices, each sorted and
    /// ordered by their smallest member for determinism.
    pub fn components(&self) -> Vec<Vec<u32>> {
        let mut visited = vec![false; self.n];
        let mut comps: Vec<Vec<u32>> = Vec::new();
        for start in 0..self.n {
            if visited[start] {
                continue;
            }
            let mut stack = vec![start];
            let mut comp: Vec<u32> = Vec::new();
            while let Some(u) = stack.pop() {
                if visited[u] {
                    continue;
                }
                visited[u] = true;
                comp.push(u as u32);
                for (v, _) in self.neighbors(u) {
                    if !visited[v] {
                        stack.push(v);
                    }
                }
            }
            comp.sort();
            comps.push(comp);
        }
        comps.sort_by(|a, b| a[0].cmp(&b[0]));
        comps
    }
}
