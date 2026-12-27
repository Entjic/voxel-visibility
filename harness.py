"""Times algorithms on the generated scenes and scores them against the reference."""
import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np

import scenes
import scoring

NAMES = ["frontier", "lines", "beams", "sweep", "resolve"]


def load_algo(name):
    return importlib.import_module(f"algos.{name}").Algo


def billed(call, *args):
    start = time.process_time()
    result = call(*args)
    return result, (time.process_time() - start) * 1e3


def execute(Algo, scene, seed=0):
    """masks[i] is the shown set after salvo i (0 = initial); born[c] is the tick in which c was last reported."""
    algo, prepare = billed(lambda: Algo(scene.dims, scene.shapes, scene.shape_id.copy(), seed=seed))
    seen, init = billed(algo.init)
    shown, born = seen.copy(), np.where(seen, 0, -1).astype(np.int32)
    masks, borns = [shown.copy()], [born.copy()]
    ticks, flushes, clock = [], [], 0

    def record(found):
        found = found[~shown[found]]
        shown[found], born[found] = True, clock

    for salvo in scene.salvos:
        for cells, new_shapes in salvo:
            clock += 1
            found, ms = billed(algo.step, cells.copy(), new_shapes.copy())
            shown[cells], born[cells] = False, -1
            record(found)
            ticks.append(ms)
        if hasattr(algo, "flush"):
            found, ms = billed(algo.flush)
            record(found)
            flushes.append(ms)
        masks.append(shown.copy())
        borns.append(born.copy())
    timing = dict(prepare_ms=prepare, init_ms=init, salvos_ms=sum(ticks) + sum(flushes), worst_tick_ms=max(ticks, default=0),
                  worst_flush_ms=max(flushes, default=0), memory_mb=algo.memory() / 2**20)
    return timing, masks, borns, getattr(algo, "witness", None)


def measure(Algo, scene, seed, repeat):
    execute(Algo, scenes.load("small", salvos=1), seed)
    runs = [execute(Algo, scene, seed) for _ in range(repeat)]
    timing = sorted((run[0] for run in runs), key=lambda t: t["salvos_ms"])[repeat // 2]
    return timing, *runs[-1][1:]


def summary(rows):
    total = lambda key, bucket: sum(row[key][bucket] for row in rows)
    count = lambda *buckets: "/".join(str(sum(total(key, b) for b in buckets)) for key in ("missed_by_mu", "required_by_mu"))
    return dict(clearly_visible=count("mu>=1e-2", "1e-3..1e-2"), faint=count("1e-4..1e-3"), marginal=count("<1e-4"),
                unresolved=sum(r["unresolved"] + r["early"] for r in rows), leaks=sum(r["proven_invisible"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algo", nargs="*", help=f"default: {' '.join(NAMES)}")
    parser.add_argument("--scene", action="append", choices=scenes.SIZES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=3, help="timed runs; the median is reported")
    parser.add_argument("--no-score", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    out = {}
    for name in args.scene or scenes.SIZES:
        scene = scenes.load(name)
        truth = None if args.no_score else scoring.Truth(scene)
        print(f"\n{name} {'x'.join(map(str, scene.dims))}, {sum(len(c) for s in scene.salvos for c, _ in s)} cells removed")
        print(f"{'':10}{'prepare':>8}{'init':>7}{'salvos':>8}{'tick':>7}{'flush':>7}{'MB':>6}  |"
              f"{'mu>=1e-3':>12}{'1e-4..1e-3':>12}{'<1e-4':>12}{'unresolved':>11}{'leaks':>6}")
        for algo in args.algo or NAMES:
            t, masks, borns, witness = measure(load_algo(algo), scene, args.seed, args.repeat)
            line = (f"{algo:10}{t['prepare_ms']:8.0f}{t['init_ms']:7.0f}{t['salvos_ms']:8.1f}{t['worst_tick_ms']:7.2f}"
                    f"{t['worst_flush_ms']:7.1f}{t['memory_mb']:6.0f}  |")
            out[f"{name}/{algo}"] = entry = dict(timing=t)
            if truth:
                entry["states"] = scoring.score(scene, masks, borns, truth=truth, witness=witness)
                s = entry["score"] = summary(entry["states"])
                line += (f"{s['clearly_visible']:>12}{s['faint']:>12}{s['marginal']:>12}{s['unresolved']:>11}{s['leaks']:>6}")
            print(line, flush=True)
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
