"""Compares what an algorithm showed with the reference: missed cells by exposure, and leaks."""
import numpy as np

import reference

DEEP_BUDGET = 40_000_000
DEEP_CELLS_PER_STATE = 60

BUCKETS = [("mu>=1e-2", 1e-2, np.inf), ("1e-3..1e-2", 1e-3, 1e-2), ("1e-4..1e-3", 1e-4, 1e-3), ("<1e-4", 0, 1e-4)]


class Truth:
    """Reference exposure per salvo under the cumulative rule: a cell keeps its largest exposure since it last changed."""

    def __init__(self, scene, families=reference.FAMILIES, cache=True):
        self.scene, self.families, self.cache = scene, families, cache
        self.removals_only = all((new == 0).all() for salvo in scene.salvos for _, new in salvo)
        grid = scene.shape_id.copy()
        self.grids = [grid.copy()]
        required, air = self._mu(grid), np.zeros(scene.cells, bool)
        self.required, self.scored = [required.copy()], [scene.scored.copy()]
        self.salvo_end = [0]
        changed = np.zeros(scene.cells, bool)
        self.changed_since_start_of_salvo = [changed.copy()]
        for salvo in scene.salvos:
            changed[:] = False
            for t, (cells, new) in enumerate(salvo):
                grid[cells] = new
                air[cells] = new == 0
                required[cells] = 0
                changed[cells] = True
                self.grids.append(grid.copy())
                if (len(cells) and not self.removals_only) or t == len(salvo) - 1:
                    required = np.maximum(required, self._mu(grid))
            self.salvo_end.append(len(self.grids) - 1)
            self.required.append(required.copy())
            self.scored.append(scene.scored & ~air)
            self.changed_since_start_of_salvo.append(changed.copy())

    def _mu(self, grid):
        return reference.exposure(self.scene.dims, self.scene.shapes, grid, self.families, self.cache) / self.families

    def seen_at(self, clock, salvo):
        """Cells the reference certifies at that tick; before the end of a removal-only salvo, the previous end counts."""
        if clock == self.salvo_end[salvo]:
            return self.required[salvo] > 0
        if self.removals_only:
            return (self.required[salvo - 1] > 0) & ~self.changed_since_start_of_salvo[salvo]
        return self._mu(self.grids[clock]) > 0


def _bucketed(mu, select):
    return {label: int((select & (mu >= lo) & (mu < hi) & (mu > 0)).sum()) for label, lo, hi in BUCKETS}


def score(scene, masks, borns=None, truth=None, budget=reference.SEARCH_BUDGET, deep=True, witness=None):
    truth = truth or Truth(scene)
    out = []
    for salvo, shown in enumerate(masks):
        mu, scored = truth.required[salvo], truth.scored[salvo]
        required = scored & (mu > 0)
        missed = required & ~shown
        fresh = required if salvo == 0 else required & (
            (truth.required[salvo - 1] == 0) | truth.changed_since_start_of_salvo[salvo])
        row = dict(shown=int((shown & scored).sum()), required=int(required.sum()), missed=int(missed.sum()),
                   missed_by_mu=_bucketed(mu, missed), required_by_mu=_bucketed(mu, required),
                   missed_exposure=float(mu[missed].sum() / max(mu[required].sum(), 1e-300)),
                   newly_visible=int(fresh.sum()), newly_visible_missed=int((fresh & missed).sum()))
        row.update(_leaks(scene, truth, masks, borns, salvo, budget, deep, witness))
        out.append(row)
    return out


def _leaks(scene, truth, masks, borns, salvo, budget, deep, witness):
    end = truth.salvo_end[salvo]
    shown, scored = masks[salvo], truth.scored[salvo]
    if borns is not None:
        born = borns[salvo]
        appeared = shown & scored & (born > (truth.salvo_end[salvo - 1] if salvo else -1))
    else:
        born = np.full(scene.cells, end)
        appeared = shown & scored & (~masks[salvo - 1] if salvo else True)
    tally = dict(appeared=int(appeared.sum()), suspects=0, confirmed_visible=0, early=0, unresolved=0, proven_invisible=0,
                 unresolved_cells=[], proven_cells=[])
    end_seen = truth.required[salvo] > 0
    deep_left = DEEP_CELLS_PER_STATE if deep else 0
    for clock in np.unique(born[appeared]):
        clock = int(clock)
        group = appeared & (born == clock)
        cells = np.flatnonzero(group & ~truth.seen_at(clock, salvo))
        if not len(cells):
            continue
        beyond = ~end_seen[cells]
        tally["suspects"] += int(beyond.sum())
        proven = reference.sealed(scene.dims, scene.shapes, truth.grids[clock])[cells]
        found = np.zeros(len(cells), bool)
        found[~proven] = _find(scene, truth.grids[clock], cells[~proven], budget, deep_left, witness)
        deep_left -= int((~proven & ~found).sum()) if deep else 0
        tally["confirmed_visible"] += int((found & beyond).sum())
        tally["early"] += int((~found & ~proven & ~beyond).sum())
        tally["proven_invisible"] += int(proven.sum())
        tally["unresolved"] += int((~found & ~proven & beyond).sum())
        tally["proven_cells"] += [int(c) for c in cells[proven]]
        tally["unresolved_cells"] += [int(c) for c in cells[~found & ~proven & beyond]]
    return tally


def _find(scene, grid, cells, budget, deep_left, witness):
    where = scene.dims, scene.shapes, grid
    found = np.zeros(len(cells), bool)
    if witness:
        found = np.array([reference.certifies(*where, int(c), witness(int(c))) for c in cells], bool)
    todo = np.flatnonzero(~found)
    found[todo] = reference.search(*where, cells[todo], budget)
    todo = np.flatnonzero(~found)[:max(deep_left, 0)]
    found[todo] = reference.search(*where, cells[todo], DEEP_BUDGET)
    return found
