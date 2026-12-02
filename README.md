# nonogram-solver-01

[![competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/aam110/nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/aam110/nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for the [make.fun bounty "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202). It reads every puzzle in a set and writes a grid satisfying all row and column clues.

## Approach

1. **Exact line solving.** For each row and column, a dynamic program over all block placements consistent with the cells already known. A cell forced to the same value in every consistent placement is fixed. Lines are re-solved through a dirty-line queue until a fixed point is reached.
2. **Probing.** An unknown cell is tried both ways, each with full propagation. A side that contradicts fixes the other value; cells fixed the same way in both sides are fixed too.
3. **Belief propagation + decimation.** Row and column marginals are iterated against each other (each line's posterior under the other direction's messages as priors, with the cell's own prior divided back out), which sharpens most cells to >0.99 belief; those cells are fixed and propagation runs again, over several rounds, with a strict threshold and few iterations per round so the beliefs can self-correct instead of locking in an early error. A stricter second configuration is tried if the first one's residual is proved unsatisfiable.
4. **Backtracking.** A BP-guided full depth-first search over the residual cells, then limited-discrepancy search over the remaining unknown cells, with propagation at every node. The branch cell is the unknown cell whose fill probability — counted over all consistent placements of its line — is most extreme, with the majority value tried first.
5. **Deterministic budgets.** The search budget is counted in line solves (work), never in wall-clock time, so two runs write byte-identical output. Node's standard library only; no network, no clock, no randomness.

On the practice set it solves 10 of 10 puzzles (1,000,000 points) in about 10 seconds, against the house baseline's 2 of 10 (200,000).

## Run

```sh
node main.ts
```

It reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`), creating the output directories itself. Node 22 or later.
