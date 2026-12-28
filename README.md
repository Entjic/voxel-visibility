# Voxel visibility challenge

**Which blocks of an object can be seen from outside, and which come into view when it is blown apart?** An open benchmark:
64 cases, a checker, and five algorithms to beat.

## The problem

An object made of up to half a million blocks stands in the open. Some of its blocks can be seen from somewhere outside,
the rest are buried. When an explosion removes 200 blocks, which others have just come into view?

The question comes from a multiplayer block game. Whatever the server sends, a client can record, so it should send only
blocks that a player could see and leave the interior out. Two mistakes are possible, and they are not equally bad: showing
a hidden block gives away the interior for good, while missing a visible one is a cosmetic flaw. During a fight the answer
has to be updated 20 times a second, next to everything else the server does.

The viewer can be anywhere, so this is not rendering: a block counts as visible if *any* straight line from outside
reaches it. Blocks need not be full cubes. Slabs, stairs and fences block only part of their cell.

## Formalization

**Input.** A box $B=[0,X]\times[0,Y]\times[0,Z]$ divided into unit cells $C$. Each cell $c$ holds a closed occluder
$S_c\subseteq c$: empty, the full cube, or a union of a few axis-parallel boxes. Let $S=\bigcup_c S_c$.

**Visibility.** A cell is visible if a ray starting inside it escapes, where its own occluder does not count:

```math
V(S)=\lbrace c\in C : \exists\, q\in\mathrm{int}(c),\ \omega\neq 0 \text{ with } \lbrace q+t\omega : t\ge 0\rbrace\cap(S\setminus S_c)=\emptyset\rbrace
```

**Dynamics.** Batches $R_1,R_2,\dots$ of cells change, giving $S_0,S_1,\dots$; most changes are removals. Shown
cells cannot be taken back, so the set to maintain is

```math
A_0=V(S_0),\qquad A_t=(A_{t-1}\setminus R_t)\cup V(S_t).
```

**Exposure.** Occluders are closed, so the free lines through a cell form an open set, and a visible cell is seen along a
set of lines of positive measure. To measure it, draw a *family* $\varphi$: a dominant axis and sign, two slopes in
$[-1,1]$ and an offset in $[0,1)^2$, all uniform. It stands for all integer translates of one line. Then

```math
\mu(c)=\Pr_\varphi[\text{some line of } \varphi \text{ reaches } c \text{ unblocked}],\qquad c\in V(S)\iff\mu(c)>0.
```

**Task.** Given $\varepsilon$ (here $10^{-3}$), maintain a set that

1. contains no cell outside $A_t$, and
2. contains every cell of $A_t$ with exposure at least $\varepsilon$,

with as little work as possible per batch.

Three facts carry the algorithms:

- **One free line is a certificate.** Requirement 1 is met by showing a cell only when such a line is known.
- **Sampling bounds the misses.** With $m$ independent families, $\Pr[c \text{ missed}]\le e^{-m\mu(c)}$. Covering all $N$
  cells in $T$ states fixed in advance with probability $1-\delta$ takes $m\ge\varepsilon^{-1}\ln(NT/\delta)$: about 16,400
  for $N=1.3\cdot10^5$, $T=1$, $\delta=0.01$.
- **Removals are monotone.** They never block a line, so only lines through a removed cell can reveal anything new.

## The challenge

Maintain the visible set as fast as possible. An entry is **valid** if, over all cases,

- no cell it shows is proven invisible, and
- it misses at most 100 per million of the cells with $\mu\ge10^{-3}$ that are still visible at the end of a salvo.

Valid entries are ranked by **speedup**: the time `resolve` needs for all updates of a case divided by the time the entry
needs, as geometric mean over the 64 cases. Both are CPU time summed over all threads on the same machine, so more cores do
not help. Preparation and the initial solve are reported but not ranked; together they should stay below ten seconds.

Cells that come into view and disappear again within a salvo are counted separately and do not affect validity.
By the definition above they belong in $A_t$; in practice nobody had time to look.

### Leaderboard

|  | algorithm | speedup | missed per million | brief ones missed | worst step | worst flush | peak memory | leaks | failed cases |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 1 | [`frontier`](algos/frontier.py) | 44.1× | 0 | 9.6% | 110.3 ms | 1428.9 ms | 93 MB | 0 | 0 |
| 2 | [`lines`](algos/lines.py) | 24.8× | 17 | 2.7% | 168.4 ms | 94.5 ms | 246 MB | 0 | 0 |
| 3 | [`sweep`](algos/sweep.py) | 21.7× | 11 | 8.8% | 5.3 ms | 93.4 ms | 28 MB | 0 | 0 |
| 4 | [`resolve`](algos/resolve.py) | 1.0× | 0 | 0.3% | 259.7 ms | 0.0 ms | 9 MB | 0 | 0 |
| – | [`beams`](algos/beams.py) | 41.9× | 186 | 12.9% | 73.3 ms | 321.5 ms | 46 MB | 0 | 0 |

Measured on an Apple M1 with three seeds per case. Per case, workload and object: [RESULTS.md](RESULTS.md). `beams` misses
too much to be ranked. Of all cells shown in these runs, ten could be neither confirmed nor refuted.

What there is to beat:

- `frontier` breaks down on a thin wall around an empty inside. One small hole there makes almost every inner cell a
  candidate: `shell/breach` takes it 7.3 s, `resolve` 1.2 s and `sweep` 7 ms.
- `lines` is the fastest entry when cells vanish one by one, but placing cells is expensive: it is slower than `resolve` in 7 of
  the 14 `repair` cases.
- `sweep` has no bad case, and overtakes `frontier` on generated hulls from about 66,000 cells, but it is slow on small jobs.

### Cases

A case is an object and a workload, for example `rodan/salvo`.

| objects | |
|---|---|
| `dark-apocalypse`, `ghost-leviathan`, `rodan`, `vine-ridden-golem` | machines built by players, 12,000 to 129,000 cells, up to 100 block shapes |
| `hull-*` | generated machines with decks and compartments, 4,000 to 524,000 cells |
| `solid`, `shell` | nothing but cubes; a thin wall around an almost empty inside |
| `foam`, `rubble` | random cubes; random unions of boxes |
| `louvres` | nested walls of slats, seen through only at grazing angles |
| `shafts`, `maze` | chambers behind long one-cell shafts; winding corridors, where most candidates are hidden |

| workloads | |
|---|---|
| `salvo` | six salvos of 96 explosions, spread over eight steps each |
| `burst` | one explosion that removes a large part at once |
| `breach` | twelve single cells, far apart |
| `drill` | tunnels that advance one cell per step |
| `decay` | random cells vanish, mostly deep inside |
| `doors` | openings that close again after a few steps |
| `repair` | explosions, after which most cells are put back |

The player-built objects are included with their builders' permission; explosions and everything else are drawn from a
seed. `--instance 7` draws them anew. Submissions are ranked on an instance chosen after they arrive, so tuning to the
published cases does not pay.

### Submitting

1. Add `algos/<name>.py` with a class `Algo`, plus sources in any language `native.py` can be taught to build:

   ```python
   Algo(dims, shapes, shape_id, seed)   # shape_id[x + X * (z + Z * y)] indexes shapes, a list of box lists
   init()                               # bool per cell: visible at the start
   step(cells, new_shapes)              # applies one batch, returns the cells that came into view
   flush()                              # optional, after each salvo: finishes deferred work
   memory()                             # bytes
   witness(cell)                        # optional: (x, y, z, dx, dy, dz), a free line leaving the cell
   ```

   Shape 0 is empty and shape 1 the full cube. `witness` is not timed; it settles cells the checker cannot confirm itself.
2. Add the name to `NAMES` in `harness.py` and run `python -m pytest`, which tries it on small scenes with known answers.
3. Run `python harness.py <name> resolve --suite full --out results.json --report results.md`.
4. Open a pull request with the leaderboard row you got, your CPU, and a paragraph on the idea. Exact and approximate
   methods are both welcome, and so are cases that break an existing entry.

## Algorithms so far

| | idea |
|---|---|
| [`frontier`](algos/frontier.c) | The cell a free line crosses just before $c$ is itself visible and see-through. So only unseen cells next to such a cell are tested, first with the lines that revealed the neighbour, then with a fixed sample of lines merged into a prefix tree. A blocked cell cuts off the whole subtree behind it. |
| [`lines`](algos/lines.c) | Every sampled line waits at the cell that stops it. Removing the cell sends its lines onwards; they never move back. To bound memory, each cell keeps at most 2048 lines. |
| [`beams`](algos/beams.c) | A flood fill per direction class over-approximates where light can get. Candidates it leaves are decided by branch and bound on boxes in 4D line space: discard a box once it is proven blocked, stop at the first free line, otherwise split. |
| [`sweep`](algos/sweep.c) | The translates in a family cross cell boundaries in lockstep, so one bitmap moves them all at once. After a change, only translates that can touch a changed cell are swept. |
| [`resolve`](algos/resolve.c) | For comparison: sweep 2,000 new families through the whole box in every step. |

The first four do a cheap pass in every step and a thorough one (`flush`) after each salvo.

## Running it

Needs Python 3.10, NumPy, pytest and a C compiler (Clang or GCC; set `CC` to choose). Kernels are compiled on first use.

```sh
pip install -r requirements.txt
python -m pytest
python harness.py                                  # quick suite, all algorithms
python harness.py frontier --case 'maze/*' --suite full
python harness.py --suite full --out results.json  # takes a good hour; can be interrupted and resumed
```

The checker, [`reference.c`](reference.c), is a plain ray caster that shares no code with the algorithms. It estimates $\mu$
from 60,000 random families. If an algorithm shows a cell the reference has not seen, a targeted search looks for a free line
and a flood fill tries to prove that none exists. Cells that neither can settle are listed as unresolved.

## Open questions

- Is there an exact algorithm that is fast enough? All of these sample lines somewhere and can miss a cell of tiny exposure.
- `lines` does at most one full solve of work over any sequence of removals, but only with unlimited memory. Can the bound
  be kept without storing every line?
- Can the bitmap parallelism of `sweep` be combined with the pruning of `frontier`? No entry is best everywhere.

## License

[MIT](LICENSE)
