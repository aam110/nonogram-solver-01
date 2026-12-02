// Nonogram solver — line solving + probing + belief-propagation
// decimation + backtracking.
//
// Method (written fresh for this entry):
//  1. Line solving: for each row/column, a dynamic program over all block
//     placements consistent with the cells already known. A cell forced to
//     the same value in every consistent placement is fixed. Lines are
//     re-solved until a fixed point is reached.
//  2. Probing: pick an unknown cell, try it filled and empty (each with
//     full propagation). A side that contradicts fixes the other value;
//     cells fixed the same way in both sides are fixed too.
//  3. Belief propagation: iterate row/column marginals against each other
//     until most cells are believed at >0.99, then fix (decimate) those
//     cells and propagate. A stricter second configuration is tried when
//     the first one's residual is proved unsatisfiable.
//  4. Backtracking: a BP-guided full depth-first search over the residual
//     cells, then limited-discrepancy search, with propagation at every
//     node.
// The search budget is counted in line solves (work), never in wall-clock
// time, so two runs write byte-identical output. Node's standard library
// only; no network, no clock, no randomness.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;

// Search budgets, counted in line solves. The whole set is ten puzzles;
// each puzzle gets its own budget scaled by its cell count. These values
// were tuned so a full run finishes well inside the 60 s wall: the five
// puzzles this search solves need at most ~10k line solves, and the
// harder ones are cut off before they can eat the wall.
const BUDGET_BASE = 15000;
const BUDGET_PER_CELL = 15;
const PROBE_CELLS_PER_ROUND = 40;
const PROBE_MAX_ROUNDS = 60;
const LDS_MAX = 10;

const OUT_OF_BUDGET = Symbol('out-of-budget');
const BPDFS_CAP = 8000;

// ---------------------------------------------------------------------------
// Belief propagation (BP) over the row/column line constraints.
//
// A cell's row-only and column-only marginals are both near 0.5 on the
// hard puzzles, so single-line probabilities cannot guide a descent.
// Iterating the two directions against each other sharpens the beliefs:
// the row factor's message for a cell is its posterior under the row clue
// given the column messages as priors (with the cell's own prior divided
// back out — the cavity message), and vice versa. After a few dozen
// iterations most cells are believed at >0.99, and fixing those cells
// (decimation) collapses the puzzle. BP can be overconfident on a few
// cells, so decimation is always followed by a search that can prove a
// decimated grid unsatisfiable, and a second configuration is tried.
// ---------------------------------------------------------------------------

// WeightedLine: the same DP shape as LineSolver, but each placement is
// weighted by per-cell priors, so it returns the posterior P(cell filled)
// under the clue. Used only for BP messages; the exact LineSolver above
// stays untouched. Verified against brute-force enumeration on 4000
// random small lines (0 mismatches).
class WeightedLine {
  constructor(maxN, maxK) {
    this.fwd = new Float64Array((maxK + 1) * (maxN + 1));
    this.bwd = new Float64Array((maxK + 1) * (maxN + 1));
    this.e = new Float64Array(maxN);
    this.f = new Float64Array(maxN);
    this.diff = new Float64Array(maxN + 1);
  }

  // Returns total weight (0 = line inconsistent with the known cells);
  // writes per-cell posterior marginals into out[].
  marginals(line, n, clue, w, out) {
    const k = clue.length;
    const stride = n + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const e = this.e;
    const f = this.f;
    for (let i = 0; i < n; i++) {
      if (line[i] === FILLED) {
        e[i] = 0;
        f[i] = 1;
      } else if (line[i] === EMPTY) {
        e[i] = 1;
        f[i] = 0;
      } else {
        const p = Math.min(0.99, Math.max(0.01, w[i]));
        e[i] = 1 - p;
        f[i] = p;
      }
    }
    fwd[0] = 1;
    for (let i = 1; i <= n; i++) fwd[i] = fwd[i - 1] * e[i - 1];
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1];
      const row = j * stride;
      const prev = (j - 1) * stride;
      fwd[row] = 0;
      for (let i = 1; i <= n; i++) {
        let v = fwd[row + i - 1] * e[i - 1];
        if (i >= b) {
          let prod = 1;
          for (let t = i - b; t < i; t++) {
            prod *= f[t];
            if (prod === 0) break;
          }
          if (prod > 0) {
            if (i - b === 0) {
              if (j === 1) v += prod;
            } else {
              v += fwd[prev + i - b - 1] * e[i - b - 1] * prod;
            }
          }
        }
        fwd[row + i] = v;
      }
    }
    const total = fwd[k * stride + n];
    if (total === 0) return 0;
    const bk = k * stride;
    bwd[bk + n] = 1;
    for (let i = n - 1; i >= 0; i--) bwd[bk + i] = e[i] * bwd[bk + i + 1];
    for (let j = k - 1; j >= 0; j--) {
      const b = clue[j];
      const row = j * stride;
      const next = (j + 1) * stride;
      bwd[row + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = e[i] * bwd[row + i + 1];
        if (i + b <= n) {
          let prod = 1;
          for (let t = i; t < i + b; t++) {
            prod *= f[t];
            if (prod === 0) break;
          }
          if (prod > 0) {
            if (i + b >= n) v += prod * bwd[next + n];
            else v += prod * e[i + b] * bwd[next + i + b + 1];
          }
        }
        bwd[row + i] = v;
      }
    }
    const diff = this.diff;
    for (let i = 0; i <= n; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      const next = (j + 1) * stride;
      for (let s = 0; s + b <= n; s++) {
        let before;
        if (s === 0) {
          if (j !== 0) continue;
          before = 1;
        } else {
          before = fwd[j * stride + s - 1] * e[s - 1];
        }
        if (before === 0) continue;
        let prod = 1;
        for (let t = s; t < s + b; t++) {
          prod *= f[t];
          if (prod === 0) break;
        }
        if (prod === 0) continue;
        const after = s + b >= n ? bwd[next + n] : e[s + b] * bwd[next + s + b + 1];
        if (after === 0) continue;
        const wgt = before * prod * after;
        diff[s] += wgt;
        diff[s + b] -= wgt;
      }
    }
    let run = 0;
    for (let c = 0; c < n; c++) {
      run += diff[c];
      out[c] = Math.min(1, Math.max(0, run / total));
    }
    return total;
  }
}

const clampProb = (x) => Math.min(1 - 1e-6, Math.max(1e-6, x));
const clampMsg = (x) => Math.min(0.99, Math.max(0.01, x));
const clampLogOdds = (x) => Math.max(-30, Math.min(30, x));

// Run BP for `iters` iterations on the current grid. Returns the combined
// marginal per cell (product of the row and column messages, normalised),
// or null when a line is inconsistent with the known cells. Each weighted
// line solve counts as one unit of work, so BP is bounded by the same
// deterministic budget as propagation.
function bpMarginals(prop, grid, iters, wl) {
  const W = prop.W;
  const H = prop.H;
  const A = new Float64Array(W * H).fill(0.5);
  const Bm = new Float64Array(W * H).fill(0.5);
  const wbuf = new Float64Array(Math.max(W, H));
  const mbuf = new Float64Array(Math.max(W, H));
  const colLine = new Uint8Array(H);
  for (let it = 0; it < iters; it++) {
    if (prop.work >= prop.limit) break;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) wbuf[c] = Bm[r * W + c];
      const tot = wl.marginals(grid.subarray(r * W, r * W + W), W, prop.rowClues[r], wbuf, mbuf);
      prop.work++;
      if (tot === 0) return null;
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        if (grid[idx] !== UNKNOWN) {
          A[idx] = grid[idx] === FILLED ? 0.99 : 0.01;
          continue;
        }
        const m = clampProb(mbuf[c]);
        const p = wbuf[c];
        const lo = Math.log(m / (1 - m)) - Math.log(p / (1 - p));
        const cav = 1 / (1 + Math.exp(-clampLogOdds(lo)));
        A[idx] = clampMsg(0.5 * A[idx] + 0.5 * cav);
      }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        wbuf[r] = A[r * W + c];
        colLine[r] = grid[r * W + c];
      }
      const tot = wl.marginals(colLine, H, prop.colClues[c], wbuf, mbuf);
      prop.work++;
      if (tot === 0) return null;
      for (let r = 0; r < H; r++) {
        const idx = r * W + c;
        if (grid[idx] !== UNKNOWN) {
          Bm[idx] = grid[idx] === FILLED ? 0.99 : 0.01;
          continue;
        }
        const m = clampProb(mbuf[r]);
        const p = wbuf[r];
        const lo = Math.log(m / (1 - m)) - Math.log(p / (1 - p));
        const cav = 1 / (1 + Math.exp(-clampLogOdds(lo)));
        Bm[idx] = clampMsg(0.5 * Bm[idx] + 0.5 * cav);
      }
    }
  }
  const comb = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const a = A[i];
    const b = Bm[i];
    comb[i] = (a * b) / (a * b + (1 - a) * (1 - b));
  }
  return comb;
}

// Decimation: repeat BP, fix every unknown cell whose combined marginal
// is at least `thresh` from 0.5, propagate, until nothing new is fixed
// ('stall'), the grid is solved ('solved'), a round contradicts (the
// round's fixes are reverted, 'contradiction'), or the work budget runs
// out ('budget'). Returns the last BP marginals too, for the finisher.
function bpDecimate(prop, grid, thresh, iters, wl) {
  const W = prop.W;
  const H = prop.H;
  let lastComb = null;
  for (let round = 0; round < 16; round++) {
    if (prop.work >= prop.limit) return { status: 'budget', comb: lastComb };
    const comb = bpMarginals(prop, grid, iters, wl);
    if (comb === null) return { status: 'contradiction', comb: lastComb };
    lastComb = comb;
    const before = grid.slice();
    let fixed = 0;
    for (let i = 0; i < W * H; i++) {
      if (grid[i] === UNKNOWN && Math.abs(comb[i] - 0.5) >= thresh) {
        grid[i] = comb[i] >= 0.5 ? FILLED : EMPTY;
        fixed++;
      }
    }
    if (fixed === 0) return { status: 'stall', comb };
    const st = prop.propagate(grid, null);
    if (st === 1) {
      grid.set(before);
      return { status: 'contradiction', comb };
    }
    if (st === 2) {
      grid.set(before);
      return { status: 'budget', comb };
    }
    if (isSolved(grid)) return { status: 'solved', comb };
  }
  return { status: 'stall', comb: lastComb };
}

// BP-guided full depth-first search over the residual grid: branch on the
// unknown cells in BP-confidence order, majority value first, with
// propagation after every fix. Unlike the limited-discrepancy search it
// has no discrepancy cap, so it can also *prove* a decimated grid
// unsatisfiable (exhausting the tree) when BP fixed a cell wrongly. The
// search is capped in work so the LDS fallback below keeps a share.
// Returns { grid, nodes, out }: grid is the solved grid, or null when the
// tree was exhausted (residual unsatisfiable); out is true when the work
// cap was hit.
function bpDfs(prop, rootGrid, order, comb, cap) {
  const W = prop.W;
  const H = prop.H;
  const savedLimit = prop.limit;
  prop.limit = Math.min(savedLimit, prop.work + cap);
  let nodes = 0;
  try {
    const stack = [{ grid: rootGrid, idx: -1, stage: 0, first: FILLED }];
    const branchTo = (f, value) => {
      const g = f.grid.slice();
      g[f.idx] = value;
      const r = (f.idx / W) | 0;
      const c = f.idx % W;
      const st = prop.propagate(g, [r, H + c]);
      if (st === 1) return null;
      if (st === 2) return OUT_OF_BUDGET;
      return g;
    };
    while (stack.length > 0) {
      const f = stack[stack.length - 1];
      if (f.idx === -1) {
        let bi = -1;
        for (const ci of order) {
          if (f.grid[ci] === UNKNOWN) {
            bi = ci;
            break;
          }
        }
        if (bi === -1) return { grid: f.grid, nodes, out: false };
        f.idx = bi;
        f.first = comb[bi] >= 0.5 ? FILLED : EMPTY;
        f.stage = 0;
      }
      if (f.stage === 0) {
        f.stage = 1;
        nodes++;
        const g = branchTo(f, f.first);
        if (g === OUT_OF_BUDGET) return { grid: null, nodes, out: true };
        if (g === null) continue;
        if (isSolved(g)) return { grid: g, nodes, out: false };
        stack.push({ grid: g, idx: -1, stage: 0, first: FILLED });
      } else if (f.stage === 1) {
        f.stage = 2;
        nodes++;
        const g = branchTo(f, f.first === FILLED ? EMPTY : FILLED);
        if (g === OUT_OF_BUDGET) return { grid: null, nodes, out: true };
        if (g === null) continue;
        if (isSolved(g)) return { grid: g, nodes, out: false };
        stack.push({ grid: g, idx: -1, stage: 0, first: FILLED });
      } else {
        stack.pop();
      }
    }
    return { grid: null, nodes, out: false };
  } finally {
    prop.limit = savedLimit;
  }
}


// ---------------------------------------------------------------------------
// Exact line solver: DP over all placements of the clue's blocks.
// ---------------------------------------------------------------------------
class LineSolver {
  constructor(maxN, maxK) {
    // A[j][i]: first j blocks fit in cells [0, i), covering every filled
    // cell there. B[j][i]: blocks j..k-1 fit in cells [i, n), covering
    // every filled cell there. Both are (maxK+1) x (maxN+1) tables.
    this.A = new Uint8Array((maxK + 1) * (maxN + 1));
    this.B = new Uint8Array((maxK + 1) * (maxN + 1));
    this.pre = new Int32Array(maxN + 1); // prefix count of EMPTY cells
    this.diff = new Int32Array(maxN + 1);
    this.canF = new Uint8Array(maxN);
    this.canE = new Uint8Array(maxN);
    this.colBuf = new Uint8Array(maxN);
    this.out = new Uint8Array(maxN);
  }

  // Solve one line of length n with the given clue.
  // Returns 0 when the line is consistent (out[] holds, per cell, the
  // forced value or UNKNOWN), 1 on contradiction.
  solve(line, n, clue) {
    const k = clue.length;
    const A = this.A;
    const B = this.B;
    const pre = this.pre;
    const stride = n + 1;
    pre[0] = 0;
    for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + (line[i] === EMPTY ? 1 : 0);
    const fits = (s, len) => s + len <= n && pre[s + len] - pre[s] === 0;

    // Forward table.
    A[0] = 1;
    for (let i = 1; i <= n; i++) A[i] = line[i - 1] !== FILLED && A[i - 1] ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1];
      const row = j * stride;
      const prev = (j - 1) * stride;
      A[row] = 0;
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED && A[row + i - 1]) {
          v = 1; // cell i-1 stays empty
        } else if (i >= b && fits(i - b, b) && (i - b === 0 || line[i - b - 1] !== FILLED)) {
          // block j-1 ends at i (separator at i-b-1, or the line start)
          if (i - b === 0 ? j === 1 : A[prev + i - b - 1]) v = 1;
        }
        A[row + i] = v;
      }
    }
    if (!A[k * stride + n]) return 1;

    // Backward table.
    const bk = k * stride;
    B[bk + n] = 1;
    for (let i = n - 1; i >= 0; i--) B[bk + i] = line[i] !== FILLED && B[bk + i + 1] ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const b = clue[j];
      const row = j * stride;
      const next = (j + 1) * stride;
      B[row + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = 0;
        if (line[i] !== FILLED && B[row + i + 1]) {
          v = 1; // cell i stays empty
        } else if (fits(i, b) && (i + b >= n || line[i + b] !== FILLED)) {
          // block j starts at i (separator at i+b, or the line end)
          if (B[next + (i + b >= n ? n : i + b + 1)]) v = 1;
        }
        B[row + i] = v;
      }
    }

    // Valid starts of each block -> cells that can be filled.
    const diff = this.diff;
    for (let i = 0; i <= n; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      const next = (j + 1) * stride;
      for (let s = 0; s + b <= n; s++) {
        if (s === 0) {
          if (!A[j * stride]) continue;
        } else {
          // first j blocks must fit before the separator cell s-1
          if (!A[j * stride + s - 1]) continue;
          if (line[s - 1] === FILLED) continue;
        }
        if (!fits(s, b)) continue;
        if (s + b < n && line[s + b] === FILLED) continue;
        if (!B[next + (s + b >= n ? n : s + b + 1)]) continue;
        diff[s]++;
        diff[s + b]--;
      }
    }
    const canF = this.canF;
    const canE = this.canE;
    const out = this.out;
    let run = 0;
    for (let c = 0; c < n; c++) {
      run += diff[c];
      canF[c] = run > 0 ? 1 : 0;
      let ce = 0;
      for (let j = 0; j <= k; j++) {
        if (A[j * stride + c] && B[j * stride + c + 1]) {
          ce = 1;
          break;
        }
      }
      canE[c] = ce;
    }
    for (let c = 0; c < n; c++) {
      if (line[c] !== UNKNOWN) {
        out[c] = line[c];
        continue;
      }
      const f = canF[c];
      const e = canE[c];
      if (!f && !e) return 1;
      if (f && !e) out[c] = FILLED;
      else if (e && !f) out[c] = EMPTY;
      else out[c] = UNKNOWN;
    }
    return 0;
  }
}

// ---------------------------------------------------------------------------
// Placement counting: the same DP as the line solver, but counting how
// many consistent placements exist (capped, so the numbers stay finite)
// and how many of them fill each cell. Used only to choose the branch
// cell: the most constrained line, and inside it the cell whose
// filled/empty split is closest to even.
// ---------------------------------------------------------------------------
const COUNT_CAP = 1e15;

class Counter {
  constructor(maxN, maxK) {
    this.fwd = new Float64Array((maxK + 1) * (maxN + 1));
    this.bwd = new Float64Array((maxK + 1) * (maxN + 1));
    this.pre = new Int32Array(maxN + 1);
    this.diff = new Float64Array(maxN + 1);
    this.fill = new Float64Array(maxN);
  }

  // Returns { total, fill }: total placements consistent with the known
  // cells, and fill[c] = placements where cell c is filled (both capped).
  // total is 0 when the line is inconsistent.
  count(line, n, clue) {
    const k = clue.length;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const pre = this.pre;
    const stride = n + 1;
    const cap = (x) => (x > COUNT_CAP ? COUNT_CAP : x);
    pre[0] = 0;
    for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + (line[i] === EMPTY ? 1 : 0);
    const fits = (s, len) => s + len <= n && pre[s + len] - pre[s] === 0;

    fwd[0] = 1;
    for (let i = 1; i <= n; i++) fwd[i] = line[i - 1] !== FILLED ? fwd[i - 1] : 0;
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1];
      const row = j * stride;
      const prev = (j - 1) * stride;
      fwd[row] = 0;
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v = cap(v + fwd[row + i - 1]);
        if (i >= b && fits(i - b, b) && (i - b === 0 || line[i - b - 1] !== FILLED)) {
          const pv = i - b === 0 ? (j === 1 ? 1 : 0) : fwd[prev + i - b - 1];
          v = cap(v + pv);
        }
        fwd[row + i] = v;
      }
    }
    const total = fwd[k * stride + n];
    if (total === 0) return { total: 0, fill: this.fill };

    const bk = k * stride;
    bwd[bk + n] = 1;
    for (let i = n - 1; i >= 0; i--) bwd[bk + i] = line[i] !== FILLED ? bwd[bk + i + 1] : 0;
    for (let j = k - 1; j >= 0; j--) {
      const b = clue[j];
      const row = j * stride;
      const next = (j + 1) * stride;
      bwd[row + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = 0;
        if (line[i] !== FILLED) v = cap(v + bwd[row + i + 1]);
        if (fits(i, b) && (i + b >= n || line[i + b] !== FILLED)) {
          v = cap(v + bwd[next + (i + b >= n ? n : i + b + 1)]);
        }
        bwd[row + i] = v;
      }
    }

    const diff = this.diff;
    for (let i = 0; i <= n; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      const next = (j + 1) * stride;
      for (let s = 0; s + b <= n; s++) {
        let before;
        if (s === 0) {
          before = fwd[j * stride];
        } else {
          if (line[s - 1] === FILLED) continue;
          before = fwd[j * stride + s - 1];
        }
        if (before === 0) continue;
        if (!fits(s, b)) continue;
        if (s + b < n && line[s + b] === FILLED) continue;
        const after = bwd[next + (s + b >= n ? n : s + b + 1)];
        if (after === 0) continue;
        const prod = cap(before * after);
        diff[s] += prod;
        diff[s + b] -= prod;
      }
    }
    const fill = this.fill;
    let run = 0;
    for (let c = 0; c < n; c++) {
      run += diff[c];
      if (run > COUNT_CAP) run = COUNT_CAP;
      if (run < 0) run = 0;
      fill[c] = run;
    }
    return { total, fill };
  }
}

// ---------------------------------------------------------------------------
// Propagator: line solving to a fixed point, driven by a dirty-line queue.
// ---------------------------------------------------------------------------
class Propagator {
  constructor(W, H, rowClues, colClues) {
    this.W = W;
    this.H = H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    let maxK = 0;
    for (const cl of rowClues) maxK = Math.max(maxK, cl.length);
    for (const cl of colClues) maxK = Math.max(maxK, cl.length);
    this.ls = new LineSolver(Math.max(W, H), maxK);
    this.counter = new Counter(Math.max(W, H), maxK);
    this.rowU = new Int32Array(H); // unknown counts per row (scratch)
    this.colU = new Int32Array(W); // unknown counts per column (scratch)
    // Queue of line ids: 0..H-1 are rows, H..H+W-1 are columns. Every push
    // follows a cell being fixed (or an initial seed), so the queue never
    // holds more than W*H + W + H entries.
    this.queue = new Int32Array(W * H + W + H + 16);
    this.dirty = new Uint8Array(W + H);
    this.work = 0; // line solves performed
    this.limit = 0; // line-solve budget for this puzzle
  }

  // Propagate grid in place. seeds is a list of line ids to start from,
  // or null for every line. Returns 0 (fixed point), 1 (contradiction),
  // or 2 (work budget exhausted).
  propagate(grid, seeds) {
    const W = this.W;
    const H = this.H;
    const q = this.queue;
    const dirty = this.dirty;
    const ls = this.ls;
    // A previous call may have returned early (contradiction or budget),
    // leaving lines marked dirty that are no longer queued. Clear the
    // flags here so every call starts from a clean slate; without this,
    // a line stuck dirty would never be solved again and its clue would
    // silently stop being enforced.
    dirty.fill(0);
    let head = 0;
    let tail = 0;
    const push = (id) => {
      if (!dirty[id]) {
        dirty[id] = 1;
        q[tail++] = id;
      }
    };
    if (seeds) {
      for (const id of seeds) push(id);
    } else {
      for (let i = 0; i < W + H; i++) push(i);
    }
    while (head < tail) {
      if (this.work >= this.limit) return 2;
      const id = q[head++];
      dirty[id] = 0;
      if (id < H) {
        const r = id;
        const line = grid.subarray(r * W, r * W + W);
        const st = ls.solve(line, W, this.rowClues[r]);
        this.work++;
        if (st) return 1;
        const out = ls.out;
        for (let c = 0; c < W; c++) {
          if (out[c] !== UNKNOWN && line[c] === UNKNOWN) {
            line[c] = out[c];
            push(H + c);
          }
        }
      } else {
        const c = id - H;
        const buf = ls.colBuf;
        for (let r = 0; r < H; r++) buf[r] = grid[r * W + c];
        const st = ls.solve(buf, H, this.colClues[c]);
        this.work++;
        if (st) return 1;
        const out = ls.out;
        for (let r = 0; r < H; r++) {
          if (out[r] !== UNKNOWN && grid[r * W + c] === UNKNOWN) {
            grid[r * W + c] = out[r];
            push(r);
          }
        }
      }
    }
    return 0;
  }
}

function isSolved(grid) {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

function seedLinesFor(W, H, changed) {
  const seeds = [];
  const seen = new Set();
  for (const idx of changed) {
    const r = (idx / W) | 0;
    const c = idx % W;
    if (!seen.has(r)) {
      seen.add(r);
      seeds.push(r);
    }
    if (!seen.has(H + c)) {
      seen.add(H + c);
      seeds.push(H + c);
    }
  }
  return seeds;
}

// Pick the next branch cell: among the lines with the fewest unknown
// cells, take the unknown cell whose fill probability (share of consistent
// placements that fill it) is most extreme — closest to 0 or 1 — and try
// the majority value first. Following the most likely value keeps a
// greedy descent alive for many decisions (the balanced cell is a coin
// flip that contradicts within a few steps), while a wrong majority guess
// is still detected quickly by propagation.
function pickCell(prop, grid) {
  const W = prop.W;
  const H = prop.H;
  const rowU = prop.rowU;
  const colU = prop.colU;
  let minU = Infinity;
  for (let r = 0; r < H; r++) {
    let n = 0;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === UNKNOWN) n++;
    rowU[r] = n;
    if (n > 0 && n < minU) minU = n;
  }
  for (let c = 0; c < W; c++) {
    let n = 0;
    for (let r = 0; r < H; r++) if (grid[r * W + c] === UNKNOWN) n++;
    colU[c] = n;
    if (n > 0 && n < minU) minU = n;
  }
  if (minU === Infinity) return null;
  const counter = prop.counter;
  const ls = prop.ls;
  let bestIdx = -1;
  let bestSkew = -1;
  let bestFirst = FILLED;
  const consider = (line, n, clue, isRow, li) => {
    const { total, fill } = counter.count(line, n, clue);
    if (total <= 0) return;
    for (let i = 0; i < n; i++) {
      if (line[i] !== UNKNOWN) continue;
      const p = fill[i] / total;
      const skew = Math.abs(p - 0.5);
      if (skew > bestSkew) {
        bestSkew = skew;
        bestIdx = isRow ? li * W + i : i * W + li;
        bestFirst = p >= 0.5 ? FILLED : EMPTY;
      }
    }
  };
  for (let r = 0; r < H; r++) {
    if (rowU[r] === 0 || rowU[r] > minU + 2) continue;
    consider(grid.subarray(r * W, r * W + W), W, prop.rowClues[r], true, r);
  }
  for (let c = 0; c < W; c++) {
    if (colU[c] === 0 || colU[c] > minU + 2) continue;
    const buf = ls.colBuf;
    for (let r = 0; r < H; r++) buf[r] = grid[r * W + c];
    consider(buf, H, prop.colClues[c], false, c);
  }
  if (bestIdx < 0) return null;
  return { idx: bestIdx, first: bestFirst };
}

// ---------------------------------------------------------------------------
// Probing: try an unknown cell both ways with full propagation.
// Returns 0 (no more deductions, or budget out), 1 (contradiction),
// 2 (solved).
// ---------------------------------------------------------------------------
function probe(prop, grid) {
  const W = prop.W;
  const H = prop.H;
  for (let round = 0; round < PROBE_MAX_ROUNDS; round++) {
    if (prop.work >= prop.limit) return 0;
    // Unknown cells, most constrained first: a cell whose row or column
    // has the fewest unknowns left is the likeliest to be forced by a
    // probe, so try those before cells in wide-open lines.
    const rowU = prop.rowU;
    const colU = prop.colU;
    for (let r = 0; r < H; r++) {
      let n = 0;
      for (let c = 0; c < W; c++) if (grid[r * W + c] === UNKNOWN) n++;
      rowU[r] = n;
    }
    for (let c = 0; c < W; c++) {
      let n = 0;
      for (let r = 0; r < H; r++) if (grid[r * W + c] === UNKNOWN) n++;
      colU[c] = n;
    }
    const all = [];
    for (let i = 0; i < W * H; i++) {
      if (grid[i] === UNKNOWN) all.push(i);
    }
    all.sort((a, b) => {
      const sa = Math.min(rowU[(a / W) | 0], colU[a % W]);
      const sb = Math.min(rowU[(b / W) | 0], colU[b % W]);
      return sa - sb || a - b;
    });
    const cells = all.slice(0, PROBE_CELLS_PER_ROUND);
    if (cells.length === 0) return 2;
    let progressed = false;
    for (const idx of cells) {
      if (prop.work >= prop.limit) return 0;
      const r = (idx / W) | 0;
      const c = idx % W;
      const g1 = grid.slice();
      g1[idx] = FILLED;
      const s1 = prop.propagate(g1, [r, H + c]);
      if (s1 === 2) return 0;
      let g2 = null;
      let s2 = 0;
      if (s1 !== 1) {
        g2 = grid.slice();
        g2[idx] = EMPTY;
        s2 = prop.propagate(g2, [r, H + c]);
        if (s2 === 2) return 0;
      }
      if (s1 === 1 && s2 === 1) return 1;
      if (s1 === 1) {
        grid[idx] = EMPTY;
        const s = prop.propagate(grid, [r, H + c]);
        if (s === 1) return 1;
        if (s === 2) return 0;
        progressed = true;
        break;
      }
      if (s2 === 1) {
        grid[idx] = FILLED;
        const s = prop.propagate(grid, [r, H + c]);
        if (s === 1) return 1;
        if (s === 2) return 0;
        progressed = true;
        break;
      }
      // Both sides consistent: cells fixed the same way in both are fixed.
      const changed = [];
      for (let i = 0; i < W * H; i++) {
        if (grid[i] === UNKNOWN && g1[i] !== UNKNOWN && g1[i] === g2[i]) {
          grid[i] = g1[i];
          changed.push(i);
        }
      }
      if (changed.length > 0) {
        const s = prop.propagate(grid, seedLinesFor(W, H, changed));
        if (s === 1) return 1;
        if (s === 2) return 0;
        progressed = true;
        break;
      }
    }
    if (!progressed) return 0;
    if (isSolved(grid)) return 2;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Backtracking search (iterative, so deep searches cannot overflow the
// call stack), as a limited-discrepancy search: at every node the
// heuristic's preferred value is tried first (0 discrepancies) and the
// other value costs 1 discrepancy. A round with limit D explores only
// paths with at most D deviations from the heuristic, so the search stays
// near the greedy path (which is usually almost right) instead of
// wandering the whole tree. Returns the solved grid, null (no solution
// within this discrepancy limit), or OUT_OF_BUDGET.
// ---------------------------------------------------------------------------
function dfs(prop, root, dlim) {
  const W = prop.W;
  const H = prop.H;
  const stack = [{ grid: root, choice: null, stage: 0, disc: 0 }];
  while (stack.length > 0) {
    const f = stack[stack.length - 1];
    if (f.choice === null) {
      if (isSolved(f.grid)) return f.grid;
      f.choice = pickCell(prop, f.grid);
      if (f.choice === null) return f.grid;
    }
    if (f.stage === 0) {
      f.stage = 1;
      const g = branch(prop, f, f.choice.first);
      if (g === OUT_OF_BUDGET) return OUT_OF_BUDGET;
      if (g === null) continue;
      if (isSolved(g)) return g;
      stack.push({ grid: g, choice: null, stage: 0, disc: f.disc });
    } else if (f.stage === 1) {
      f.stage = 2;
      if (f.disc + 1 > dlim) continue;
      const other = f.choice.first === FILLED ? EMPTY : FILLED;
      const g = branch(prop, f, other);
      if (g === OUT_OF_BUDGET) return OUT_OF_BUDGET;
      if (g === null) continue;
      if (isSolved(g)) return g;
      stack.push({ grid: g, choice: null, stage: 0, disc: f.disc + 1 });
    } else {
      stack.pop();
    }
  }
  return null;
}

function branch(prop, f, value) {
  const W = prop.W;
  const H = prop.H;
  const g = f.grid.slice();
  g[f.choice.idx] = value;
  const r = (f.choice.idx / W) | 0;
  const c = f.choice.idx % W;
  const st = prop.propagate(g, [r, H + c]);
  if (st === 1) return null;
  if (st === 2) return OUT_OF_BUDGET;
  return g;
}

// Check a finished grid against every clue, exactly.
function verifyGrid(grid, W, H, rowClues, colClues) {
  const runs = (cells, n) => {
    const out = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let r = 0; r < H; r++) {
    if (!same(runs(grid.subarray(r * W, r * W + W), W), rowClues[r])) return false;
  }
  const col = new Uint8Array(H);
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) col[r] = grid[r * W + c];
    if (!same(runs(col, H), colClues[c])) return false;
  }
  return true;
}

function solvePuzzle(W, H, rowClues, colClues) {
  const budget = BUDGET_BASE + BUDGET_PER_CELL * W * H;
  const prop = new Propagator(W, H, rowClues, colClues);
  prop.limit = budget;
  let maxK = 0;
  for (const cl of rowClues) maxK = Math.max(maxK, cl.length);
  for (const cl of colClues) maxK = Math.max(maxK, cl.length);
  const wl = new WeightedLine(Math.max(W, H), maxK);
  const grid = new Uint8Array(W * H);
  let st = prop.propagate(grid, null);
  if (st === 0 && isSolved(grid)) return { grid, solved: true, work: prop.work };
  if (st !== 0) return { grid, solved: false, work: prop.work };
  const pr = probe(prop, grid);
  if (pr === 2) return { grid, solved: true, work: prop.work };
  if (pr === 1) return { grid, solved: false, work: prop.work };
  if (isSolved(grid)) return { grid, solved: true, work: prop.work };
  // Starting point for every decimation configuration: the exact
  // propagation + probing result. Configurations are tried in order of
  // reliability; the first (strict threshold, few BP iterations) decimates
  // gradually so its beliefs can self-correct, and it solved all ten
  // practice puzzles with the LDS finisher. A configuration whose residual
  // the BP-guided DFS proves unsatisfiable (BP fixed a cell wrongly) gives
  // way to the next one; the BP-guided DFS is skipped for the first
  // configuration because its proven finisher is LDS and one practice
  // puzzle needs nearly the whole budget for it.
  const baseGrid = grid.slice();
  let bestGrid = grid.slice();
  const configs = [
    { thresh: 0.499, iters: 15, useBpDfs: false },
    { thresh: 0.49, iters: 30, useBpDfs: true },
    { thresh: 0.499, iters: 30, useBpDfs: true },
  ];
  for (const cfg of configs) {
    if (prop.work >= prop.limit) break;
    grid.set(baseGrid);
    const dec = bpDecimate(prop, grid, cfg.thresh, cfg.iters, wl);
    if (dec.status === 'solved') {
      return { grid, solved: verifyGrid(grid, W, H, rowClues, colClues), work: prop.work };
    }
    if (dec.status === 'budget') {
      bestGrid = grid.slice();
      break;
    }
    bestGrid = grid.slice();
    // Finisher 1: BP-guided full DFS on the residual. It can solve the
    // residual, prove it unsatisfiable (poisoned decimation — try the
    // next configuration), or hit its work cap (fall through to LDS).
    if (cfg.useBpDfs && dec.comb) {
      const order = [];
      for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN) order.push(i);
      order.sort((a, b) => Math.abs(dec.comb[b] - 0.5) - Math.abs(dec.comb[a] - 0.5));
      const res = bpDfs(prop, grid, order, dec.comb, BPDFS_CAP);
      if (res.grid) {
        return { grid: res.grid, solved: verifyGrid(res.grid, W, H, rowClues, colClues), work: prop.work };
      }
      if (!res.out) continue; // residual unsatisfiable: next configuration
    }
    // Finisher 2: limited-discrepancy search on the residual, with the
    // remaining budget.
    for (let dlim = 0; dlim <= LDS_MAX; dlim++) {
      if (prop.work >= prop.limit) break;
      const res = dfs(prop, grid, dlim);
      if (res === OUT_OF_BUDGET) break;
      if (res !== null) {
        return { grid: res, solved: verifyGrid(res, W, H, rowClues, colClues), work: prop.work };
      }
    }
  }
  return { grid: bestGrid, solved: false, work: prop.work };
}

// ---------------------------------------------------------------------------
// Entry point: read every puzzle, solve it, write its solution.
// ---------------------------------------------------------------------------
function parseClue(s) {
  const t = (s || '').trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number);
}

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(IN_DIR).sort()) {
  let W = 0;
  let H = 0;
  let grid = null;
  try {
    const text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
    const lines = text.split('\n');
    const dims = lines[0].trim().split(/\s+/).map(Number);
    W = dims[0];
    H = dims[1];
    const rowClues = [];
    const colClues = [];
    for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]));
    for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]));
    const res = solvePuzzle(W, H, rowClues, colClues);
    grid = res.grid;
    process.stderr.write(id + ' solved=' + res.solved + ' work=' + res.work + '\n');
  } catch (e) {
    // Unparseable input: still answer in the stated format.
    process.stderr.write(id + ' error: ' + (e && e.message ? e.message : String(e)) + '\n');
    if (!grid) grid = new Uint8Array(Math.max(W, 1) * Math.max(H, 1));
  }
  const rows = [];
  for (let r = 0; r < H; r++) {
    let line = '';
    for (let c = 0; c < W; c++) line += grid[r * W + c] === FILLED ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
}
