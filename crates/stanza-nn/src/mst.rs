//! Pure-Rust standard-library Chu-Liu/Edmonds Maximum Spanning Arborescence (MST)
//! and Universal Dependencies single-root dependency tree decoder.
//!
//! Matches `stanza/models/common/chuliu_edmonds.py` axis convention (`scores[dep][head]`,
//! index `0` = virtual `ROOT`) with iterative Tarjan SCC cycle detection and contraction.

// DD:DQ-124 — Implements pure-std Chu-Liu/Edmonds MST and single-root decoder with deterministic tie-breaking.

use stanza_infra::{Result, StanzaError};

use crate::device::{ComputeDevice, DType};
use crate::tensor::Tensor;

/// Finds the maximum spanning arborescence rooted at `0` for an `n x n` score matrix
/// where `scores[dep][head]` is the score of assigning `head` as the governor of `dep`.
///
/// Returns a vector `heads` of length `n` (`heads[0] == 0`, `heads[dep]` in `0..n`)
/// guaranteed to be acyclic. Rejects empty, non-square, or `NaN`-containing matrices with `E404`.
pub fn chuliu_edmonds(scores: &[Vec<f64>]) -> Result<Vec<usize>> {
    // DD:DQ-124 — Iterative Tarjan cycle detection and contraction prevents call-stack overflow on long sentences.
    validate_score_matrix(scores)?;
    let n = scores.len();
    if n == 1 {
        return Ok(vec![0]);
    }
    let work = scores.to_vec();
    Ok(chuliu_edmonds_inner(work))
}

/// Finds the maximum spanning arborescence rooted at `0` with **exactly one** direct child of `0`
/// (Universal Dependencies single-root constraint, `DQ-40`).
///
/// Uses Stanojević & Cohen (2021) root-column reweighting generalized with
/// `spread = (max_finite - min_finite).abs() + 1.0` so that:
/// - For negative log-probability matrices it matches upstream `chuliu_edmonds_one_root` identically.
/// - For arbitrary-sign finite matrices (including non-negative scores) single-root optimality
///   remains strictly preserved without mutating `scores`.
pub fn chuliu_edmonds_one_root(scores: &[Vec<f64>]) -> Result<Vec<usize>> {
    // DD:DQ-124 — Enforces single-root constraint via spread-based root-column penalty on a cloned f64 matrix.
    validate_score_matrix(scores)?;
    let n = scores.len();
    if n == 1 {
        return Ok(vec![0]);
    }

    let mut work = scores.to_vec();
    let mut min_finite = f64::INFINITY;
    let mut max_finite = f64::NEG_INFINITY;
    for (dep, row) in work.iter().enumerate().skip(1) {
        for (head, &val) in row.iter().enumerate() {
            if dep == head {
                continue;
            }
            if val.is_finite() {
                if val < min_finite {
                    min_finite = val;
                }
                if val > max_finite {
                    max_finite = val;
                }
            }
        }
    }

    if min_finite.is_finite() && max_finite.is_finite() {
        let spread = (max_finite - min_finite).abs() + 1.0;
        let penalty = spread * (n as f64);
        for row in work.iter_mut().skip(1) {
            if row[0].is_finite() {
                row[0] -= penalty;
            }
        }
    }

    let tree = chuliu_edmonds_inner(work);
    let root_children = tree[1..].iter().filter(|&&h| h == 0).count();
    if root_children != 1 {
        return Err(StanzaError::layer(format!(
            "chuliu_edmonds_one_root could not form a valid single-root tree (found {root_children} roots)"
        )));
    }
    Ok(tree)
}

/// Convenience wrapper running [`chuliu_edmonds`] on a 2-D square floating-point [`Tensor`].
pub fn chuliu_edmonds_tensor(scores: &Tensor) -> Result<Vec<usize>> {
    let matrix = tensor_to_square_matrix(scores, "chuliu_edmonds_tensor")?;
    chuliu_edmonds(&matrix)
}

/// Convenience wrapper running [`chuliu_edmonds_one_root`] on a 2-D square floating-point [`Tensor`].
pub fn chuliu_edmonds_one_root_tensor(scores: &Tensor) -> Result<Vec<usize>> {
    let matrix = tensor_to_square_matrix(scores, "chuliu_edmonds_one_root_tensor")?;
    chuliu_edmonds_one_root(&matrix)
}

fn tensor_to_square_matrix(scores: &Tensor, fn_name: &str) -> Result<Vec<Vec<f64>>> {
    let dims = scores.dims();
    if dims.len() != 2 || dims[0] == 0 || dims[0] != dims[1] {
        return Err(StanzaError::layer(format!(
            "{fn_name} expects a non-empty square 2-D tensor [n, n], got shape {}",
            scores.shape()
        )));
    }
    if !scores.dtype().is_float() {
        return Err(StanzaError::layer(format!(
            "{fn_name} expects a floating-point tensor, got {}",
            scores.dtype()
        )));
    }
    let n = dims[0];
    let flat = scores
        .to_device(&ComputeDevice::cpu())?
        .to_dtype(DType::F64)?
        .to_vec_f64()?;
    let mut matrix = Vec::with_capacity(n);
    for r in 0..n {
        matrix.push(flat[r * n..(r + 1) * n].to_vec());
    }
    Ok(matrix)
}

fn validate_score_matrix(scores: &[Vec<f64>]) -> Result<()> {
    let n = scores.len();
    if n == 0 {
        return Err(StanzaError::layer(
            "Chu-Liu/Edmonds score matrix must not be empty",
        ));
    }
    for (r, row) in scores.iter().enumerate() {
        if row.len() != n {
            return Err(StanzaError::layer(format!(
                "Chu-Liu/Edmonds score matrix must be square: row {r} has length {}, expected {n}",
                row.len()
            )));
        }
        for (c, &val) in row.iter().enumerate() {
            if val.is_nan() {
                return Err(StanzaError::layer(format!(
                    "Chu-Liu/Edmonds score matrix contains NaN at [{r}][{c}]"
                )));
            }
        }
    }
    Ok(())
}

fn prepare_scores(scores: &mut [Vec<f64>]) {
    let n = scores.len();
    for (i, row) in scores.iter_mut().enumerate().take(n) {
        row[i] = f64::NEG_INFINITY;
    }
    for val in &mut scores[0] {
        *val = f64::NEG_INFINITY;
    }
    scores[0][0] = 0.0;
}

fn argmax_rows(scores: &[Vec<f64>]) -> Vec<usize> {
    scores
        .iter()
        .map(|row| {
            let mut best_idx = 0usize;
            let mut best_val = row[0];
            for (idx, &val) in row.iter().enumerate().skip(1) {
                if val > best_val {
                    best_val = val;
                    best_idx = idx;
                }
            }
            best_idx
        })
        .collect()
}

/// Iterative Tarjan SCC algorithm returning boolean masks for all cycles of length > 1.
fn tarjan_cycles(tree: &[usize]) -> Vec<Vec<bool>> {
    let n = tree.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (dep, &head) in tree.iter().enumerate() {
        children[head].push(dep);
    }

    let mut indices = vec![None::<usize>; n];
    let mut lowlinks = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::with_capacity(n);
    let mut next_index = 0usize;
    let mut cycles: Vec<Vec<bool>> = Vec::new();

    for start in 0..n {
        if indices[start].is_some() {
            continue;
        }
        // Frame: (node, child_cursor)
        let mut call_stack: Vec<(usize, usize)> = vec![(start, 0)];
        indices[start] = Some(next_index);
        lowlinks[start] = next_index;
        next_index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;

        while let Some((node, cursor)) = call_stack.pop() {
            if cursor < children[node].len() {
                let child = children[node][cursor];
                call_stack.push((node, cursor + 1));
                if indices[child].is_none() {
                    indices[child] = Some(next_index);
                    lowlinks[child] = next_index;
                    next_index += 1;
                    tarjan_stack.push(child);
                    on_stack[child] = true;
                    call_stack.push((child, 0));
                } else if on_stack[child]
                    && let Some(child_idx) = indices[child]
                {
                    lowlinks[node] = lowlinks[node].min(child_idx);
                }
            } else {
                // Finished all children of `node`.
                if let Some((parent, _)) = call_stack.last().copied() {
                    lowlinks[parent] = lowlinks[parent].min(lowlinks[node]);
                }
                if indices[node] == Some(lowlinks[node]) {
                    let mut mask = vec![false; n];
                    let mut count = 0usize;
                    while let Some(member) = tarjan_stack.pop() {
                        on_stack[member] = false;
                        mask[member] = true;
                        count += 1;
                        if member == node {
                            break;
                        }
                    }
                    if count > 1 {
                        cycles.push(mask);
                    }
                }
            }
        }
    }
    cycles
}

struct ContractionFrame {
    tree: Vec<usize>,
    cycle_locs: Vec<usize>,
    noncycle_locs: Vec<usize>,
    metanode_heads: Vec<usize>,
    metanode_deps: Vec<usize>,
}

fn contract_cycle(
    tree: &[usize],
    cycle: &[bool],
    scores: &[Vec<f64>],
) -> (Vec<Vec<f64>>, ContractionFrame) {
    let mut cycle_locs = Vec::new();
    let mut noncycle_locs = Vec::new();
    for (idx, &in_cycle) in cycle.iter().enumerate() {
        if in_cycle {
            cycle_locs.push(idx);
        } else {
            noncycle_locs.push(idx);
        }
    }
    let m = noncycle_locs.len();

    let cycle_scores: Vec<f64> = cycle_locs.iter().map(|&u| scores[u][tree[u]]).collect();
    let cycle_total: f64 = cycle_scores.iter().sum();

    // Best cycle node to attach to each non-cycle head `j` in 0..m.
    let mut metanode_heads = vec![0usize; m];
    let mut metanode_head_best_scores = vec![f64::NEG_INFINITY; m];
    for (j_pos, &nc_head) in noncycle_locs.iter().enumerate() {
        let mut best_c = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (i_pos, &c_node) in cycle_locs.iter().enumerate() {
            let cand = scores[c_node][nc_head] - cycle_scores[i_pos] + cycle_total;
            if i_pos == 0 || cand > best_val {
                best_val = cand;
                best_c = i_pos;
            }
        }
        metanode_heads[j_pos] = best_c;
        metanode_head_best_scores[j_pos] = best_val;
    }

    // Best cycle head for each non-cycle dependent `i` in 0..m.
    let mut metanode_deps = vec![0usize; m];
    let mut metanode_dep_best_scores = vec![f64::NEG_INFINITY; m];
    for (i_pos, &nc_dep) in noncycle_locs.iter().enumerate() {
        let mut best_c = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (j_pos, &c_head) in cycle_locs.iter().enumerate() {
            let cand = scores[nc_dep][c_head];
            if j_pos == 0 || cand > best_val {
                best_val = cand;
                best_c = j_pos;
            }
        }
        metanode_deps[i_pos] = best_c;
        metanode_dep_best_scores[i_pos] = best_val;
    }

    // Build contracted (m + 1) x (m + 1) score matrix where index `m` is the supernode.
    let mut subscores = vec![vec![0.0f64; m + 1]; m + 1];
    for (r, &nc_dep) in noncycle_locs.iter().enumerate() {
        for (col, &nc_head) in noncycle_locs.iter().enumerate() {
            subscores[r][col] = scores[nc_dep][nc_head];
        }
        subscores[r][m] = metanode_dep_best_scores[r];
    }
    for (col, &val) in metanode_head_best_scores.iter().enumerate().take(m) {
        subscores[m][col] = val;
    }
    subscores[m][m] = 0.0;

    let frame = ContractionFrame {
        tree: tree.to_vec(),
        cycle_locs,
        noncycle_locs,
        metanode_heads,
        metanode_deps,
    };
    (subscores, frame)
}

fn expand_contracted_tree(frame: &ContractionFrame, contracted_tree: &[usize]) -> Vec<usize> {
    let m = frame.noncycle_locs.len();
    let cycle_head_pos = contracted_tree[m];
    let mut new_tree = vec![0usize; frame.tree.len()];

    for (pos, &nc_node) in frame.noncycle_locs.iter().enumerate() {
        let head_pos = contracted_tree[pos];
        if head_pos < m {
            new_tree[nc_node] = frame.noncycle_locs[head_pos];
        } else {
            new_tree[nc_node] = frame.cycle_locs[frame.metanode_deps[pos]];
        }
    }

    for &c_node in &frame.cycle_locs {
        new_tree[c_node] = frame.tree[c_node];
    }

    let cycle_root_pos = frame.metanode_heads[cycle_head_pos];
    new_tree[frame.cycle_locs[cycle_root_pos]] = frame.noncycle_locs[cycle_head_pos];
    new_tree
}

fn chuliu_edmonds_inner(mut scores: Vec<Vec<f64>>) -> Vec<usize> {
    let mut stack: Vec<ContractionFrame> = Vec::new();
    prepare_scores(&mut scores);
    let mut tree = argmax_rows(&scores);
    let mut cycles = tarjan_cycles(&tree);

    while let Some(cycle) = cycles.pop() {
        let (subscores, frame) = contract_cycle(&tree, &cycle, &scores);
        stack.push(frame);
        scores = subscores;
        prepare_scores(&mut scores);
        tree = argmax_rows(&scores);
        cycles = tarjan_cycles(&tree);
    }

    while let Some(frame) = stack.pop() {
        tree = expand_contracted_tree(&frame, &tree);
    }
    tree
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::DeterministicRng;

    /// Brute-force enumeration of all valid spanning arborescences rooted at `0` for `n <= 6`.
    fn brute_force_best_tree(scores: &[Vec<f64>], one_root: bool) -> (Vec<usize>, f64) {
        let n = scores.len();
        let mut best_score = f64::NEG_INFINITY;
        let mut best_tree = vec![0usize; n];
        let total = n.pow((n - 1) as u32);

        for code in 0..total {
            let mut heads = vec![0usize; n];
            let mut rem = code;
            let mut valid = true;
            let mut root_edges = 0usize;
            for (dep, slot) in heads.iter_mut().enumerate().skip(1) {
                let h = rem % n;
                rem /= n;
                if h == dep {
                    valid = false;
                    break;
                }
                if h == 0 {
                    root_edges += 1;
                }
                *slot = h;
            }
            if !valid || (one_root && root_edges != 1) {
                continue;
            }
            // Check acyclicity: every node must reach 0 in <= n-1 steps.
            let mut acyclic = true;
            for start in 1..n {
                let mut cur = start;
                let mut steps = 0usize;
                while cur != 0 && steps < n {
                    cur = heads[cur];
                    steps += 1;
                }
                if cur != 0 {
                    acyclic = false;
                    break;
                }
            }
            if !acyclic {
                continue;
            }
            let total_score: f64 = (1..n).map(|d| scores[d][heads[d]]).sum();
            if total_score > best_score {
                best_score = total_score;
                best_tree = heads;
            }
        }
        (best_tree, best_score)
    }

    #[test]
    fn chuliu_edmonds_and_one_root_match_exhaustive_tree_search_across_signs_and_cycles() {
        let mut rng = DeterministicRng::from_u64(2026);
        for case_idx in 0..16 {
            let n = 4 + (case_idx % 2); // n = 4 or 5
            let mut scores = vec![vec![0.0f64; n]; n];
            for row in &mut scores {
                for cell in row.iter_mut() {
                    // Mix negative log-prob matrices (even cases) and arbitrary positive/negative matrices (odd cases).
                    let v = if case_idx % 2 == 0 {
                        -rng.next_f64() * 5.0 - 0.01
                    } else {
                        rng.next_f64() * 10.0 - 2.0
                    };
                    *cell = v;
                }
            }
            // Force a cycle in greedy argmax on several cases: 1 -> 2 -> 3 -> 1.
            if case_idx < 8 {
                scores[1][2] = 50.0;
                scores[2][3] = 50.0;
                scores[3][1] = 50.0;
            }

            let got_mst = chuliu_edmonds(&scores).unwrap();
            let (_bf_mst, bf_mst_score) = brute_force_best_tree(&scores, false);
            let got_mst_score: f64 = (1..n).map(|d| scores[d][got_mst[d]]).sum();
            assert!(
                (got_mst_score - bf_mst_score).abs() < 1e-9,
                "MST mismatch on case {case_idx}: got {got_mst_score} ({got_mst:?}) vs bf {bf_mst_score}"
            );
            assert!(tarjan_cycles(&got_mst).is_empty());

            let got_one = chuliu_edmonds_one_root(&scores).unwrap();
            let (_bf_one, bf_one_score) = brute_force_best_tree(&scores, true);
            let got_one_score: f64 = (1..n).map(|d| scores[d][got_one[d]]).sum();
            assert_eq!(got_one[1..].iter().filter(|&&h| h == 0).count(), 1);
            assert!(tarjan_cycles(&got_one).is_empty());
            assert!(
                (got_one_score - bf_one_score).abs() < 1e-9,
                "One-root MST mismatch on case {case_idx}: got {got_one_score} ({got_one:?}) vs bf {bf_one_score}"
            );
        }
    }

    #[test]
    fn chuliu_edmonds_tensor_wrapper_and_validation() {
        let dev = ComputeDevice::cpu();
        let data = [
            0.0f32, -10.0, -10.0, -10.0, // root row (ignored)
            -0.5, 0.0, -0.2, -1.0, // dep 1 prefers head 2
            -0.4, -0.1, 0.0, -2.0, // dep 2 prefers head 1 (cycle!)
            -0.3, -1.5, -0.2, 0.0, // dep 3 prefers head 2
        ];
        let t = Tensor::from_slice_f32(&data, [4, 4], &dev).unwrap();
        let tree = chuliu_edmonds_one_root_tensor(&t).unwrap();
        assert_eq!(tree[0], 0);
        assert_eq!(tree[1..].iter().filter(|&&h| h == 0).count(), 1);
        assert!(tarjan_cycles(&tree).is_empty());

        // Validation errors -> E404.
        assert_eq!(chuliu_edmonds(&[]).unwrap_err().code(), "E404");
        assert_eq!(
            chuliu_edmonds(&[vec![0.0, 1.0]]).unwrap_err().code(),
            "E404"
        );
        assert_eq!(
            chuliu_edmonds(&[vec![0.0, f64::NAN], vec![1.0, 0.0]])
                .unwrap_err()
                .code(),
            "E404"
        );
        let non_square = Tensor::zeros([2, 3], DType::F32, &dev).unwrap();
        assert_eq!(
            chuliu_edmonds_tensor(&non_square).unwrap_err().code(),
            "E404"
        );
    }
}
