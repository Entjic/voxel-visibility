# Dynamic visibility from outside a voxel object

An object made of up to about 130,000 blocks stands in the open. Which of its blocks can be seen from somewhere outside?
And when an explosion removes 200 of them, which blocks have just come into view?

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

**Dynamics.** Batches $R_1,R_2,\dots$ of cells change, giving $S_0,S_1,\dots$; almost all changes are removals. Shown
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

## Algorithms

| | idea |
|---|---|
| [`frontier`](algos/frontier.c) | The cell a free line crosses just before $c$ is itself visible and see-through. So only unseen cells next to such a cell are tested, first with the lines that revealed the neighbour, then with a fixed sample of lines merged into a prefix tree. A blocked cell cuts off the whole subtree behind it. |
| [`lines`](algos/lines.c) | Every sampled line waits at the cell that stops it. Removing the cell sends its lines onwards; they never move back. To bound memory, each cell keeps at most 2048 lines. |
| [`beams`](algos/beams.c) | A flood fill per direction class over-approximates where light can get. Candidates it leaves are decided by branch and bound on boxes in 4D line space: discard a box once it is proven blocked, stop at the first free line, otherwise split. |
| [`sweep`](algos/sweep.c) | The translates in a family cross cell boundaries in lockstep, so one bitmap moves them all at once. After a change, only translates that can touch a changed cell are swept. |
| [`resolve`](algos/resolve.c) | For comparison: sweep 2,000 new families through the whole box in every step. |

The first four do a cheap pass in every step and a thorough one (`flush`) after each salvo.

## Results

Apple M1, one thread, `python harness.py --seed 1 --repeat 5`. Scenes are generated compartmented hulls, about 55% full
cubes and 8% partial shapes, hit by six salvos of 96 explosions spread over ten steps each. CPU time in ms, `salvos` being
the sum over all six.

| scene | | init | salvos | worst step | worst flush | memory | missed, $\mu\ge10^{-3}$ | missed, $10^{-4}\le\mu<10^{-3}$ |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| 23×23×23 | `frontier` | 2 | **19** | 1.3 | 3 | 7 MB | **0** | 8.7% |
| 4,613 removed | `lines` | 91 | 104 | 0.9 | 22 | 20 MB | 2 | 10.9% |
| | `beams` | 5 | 51 | 1.4 | 8 | 3 MB | **0** | 16.9% |
| | `sweep` | 49 | 80 | 0.4 | 12 | 3 MB | **0** | 10.0% |
| | `resolve` | 291 | 901 | 15.4 | – | 0.3 MB | **0** | 5.5% |
| 45×32×35 | `frontier` | 9 | **128** | 1.9 | 19 | 13 MB | **0** | 10.6% |
| 9,284 removed | `lines` | 239 | 132 | 1.0 | 22 | 48 MB | **0** | 14.7% |
| | `beams` | 14 | 209 | 2.9 | 28 | 7 MB | 9 | 20.5% |
| | `sweep` | 100 | **128** | 0.7 | 21 | 4 MB | 2 | 15.5% |
| | `resolve` | 815 | 2488 | 51.8 | – | 1 MB | **0** | 4.5% |
| 67×41×47 | `frontier` | 73 | 269 | 3.0 | 43 | 27 MB | **0** | 11.8% |
| 10,724 removed | `lines` | 595 | 217 | 3.2 | 32 | 91 MB | 2 | 12.1% |
| | `beams` | 60 | 331 | 6.8 | 38 | 14 MB | 33 | 21.5% |
| | `sweep` | 237 | **190** | 1.5 | 32 | 6 MB | 8 | 13.3% |
| | `resolve` | 1587 | 4786 | 89.6 | – | 3 MB | **0** | 3.7% |

Misses are summed over the initial state and the six states after a salvo, so one cell can count up to seven times. The
number of cells to find at $\mu\ge10^{-3}$ is 19,024, 56,444 and 103,821. For every cell shown, a free line was found.

- `frontier` is the only incremental method that found everything above $\varepsilon$. `sweep` is faster on the largest
  scene, at the price of a few misses.
- `sweep`, with $m=8192$, sits just at the edge of the sampling bound. `lines` can lose cells behind a small hole in a
  large wall, because the memory limit discards the lines that would have found it.
- Below $10^{-4}$ all methods miss roughly a third to three quarters of the cells.
- The scenes contain removals only. Placed blocks are covered by small tests, not by this benchmark.

## Running it

Needs Python 3, NumPy, pytest and a C compiler (Clang or GCC; set `CC` to choose). Kernels are compiled on first use.

```sh
pip install -r requirements.txt
python harness.py                               # everything; about 15 minutes, mostly scoring
python harness.py frontier sweep --scene small
python -m pytest
```

A new algorithm is a file `algos/<name>.py` with a class `Algo`:

```python
Algo(dims, shapes, shape_id, seed)   # shape_id[x + X * (z + Z * y)] indexes shapes, a list of box lists
init()                               # bool per cell: visible at the start
step(cells, new_shapes)              # applies one batch, returns the cells that came into view
flush()                              # optional: finishes deferred work
memory()                             # bytes
```

[`reference.c`](reference.c) is a plain ray caster that shares no code with the algorithms. [`scoring.py`](scoring.py)
checks each cell shown against it. If the reference has not seen the cell, a targeted search looks for a free line, and a
flood fill tries to prove that none exists.

## Open questions

- Is there an exact algorithm that is fast enough? All of these sample lines somewhere and can miss a cell of tiny exposure.
- `lines` does at most one full solve of work over any sequence of removals, but only with unlimited memory. Can the bound
  be kept without storing every line?
- Can the bitmap parallelism of `sweep` be combined with the pruning of `frontier`?
