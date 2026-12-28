"""Prints results, ranks the algorithms and writes both as Markdown."""
import numpy as np

REFERENCE = "resolve"
MISS_LIMIT = 1e-4
FAINT, MARGINAL = "1e-4..1e-3", "<1e-4"


def _percent(part, whole):
    return f"{100 * part / max(whole, 1):.1f}%"


def _columns(e):
    timing = [f"{e['init_ms']:.0f}", f"{e['update_ms']:.1f}", f"{e['worst_step_ms']:.2f}", f"{e['worst_flush_ms']:.1f}",
              f"{e['memory_mb']:.1f}"]
    if "missed" not in e:
        return timing
    return timing + [f"{e['lasting_missed']}/{e['lasting']}", f"{e['brief_missed']}/{e['brief']}",
                     *(_percent(e["missed"][b], e["required"][b]) for b in (FAINT, MARGINAL)),
                     _percent(e["late"], e["late"] + e["prompt"]), str(e["unresolved"]), str(e["leaks"])]


HEAD = ["init ms", "update ms", "worst step", "worst flush", "MB", "missed", "missed, brief", FAINT, MARGINAL, "found late",
        "unresolved", "leaks"]


def show(name, case):
    print(f"\n{name}  {'x'.join(map(str, case['dims']))}, {case['changes']} changes")
    rows = [["", *HEAD], *([algo, *_columns(e)] for algo, e in case["algos"].items())]
    rows[0] = rows[0][:len(rows[1])]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(w) if i == 0 else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths))), flush=True)


def ranking(results):
    """Speedup is the geometric mean, over all cases, of the reference algorithm's update time divided by the entry's."""
    names = {algo for case in results.values() for algo in case["algos"]}
    out = []
    for algo in names:
        pairs = [(case["algos"][algo], case["algos"][REFERENCE]) for case in results.values()
                 if algo in case["algos"] and REFERENCE in case["algos"]]
        entries = [e for e, _ in pairs]
        total = lambda key: sum(e[key] for e in entries)
        row = dict(algo=algo, speedup=float(np.exp(np.mean([np.log(r["update_ms"] / max(e["update_ms"], 1e-3)) for e, r in pairs]))),
                   worst_step=max(e["worst_step_ms"] for e in entries), worst_flush=max(e["worst_flush_ms"] for e in entries),
                   memory=max(e["memory_mb"] for e in entries), missed=total("lasting_missed") / max(total("lasting"), 1),
                   brief=total("brief_missed") / max(total("brief"), 1), leaks=total("leaks"), unresolved=total("unresolved"))
        row["failed"] = len(results) - len(pairs)
        row["valid"] = not row["failed"] and row["leaks"] == 0 and row["missed"] <= MISS_LIMIT
        out.append(row)
    return sorted(out, key=lambda r: (not r["valid"], -r["speedup"]))


def table(head, rows):
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] + ["--:"] * (len(head) - 1), *rows]) + "\n"


def leaderboard(results):
    ranks = ranking(results)
    place = iter(range(1, len(ranks) + 1))
    return table(["", "algorithm", "speedup", "missed per million", "brief ones missed", "worst step", "worst flush", "peak memory",
                  "leaks", "failed cases"],
                 [[str(next(place)) if r["valid"] else "–", f"[`{r['algo']}`](algos/{r['algo']}.py)", f"{r['speedup']:.1f}×",
                   f"{1e6 * r['missed']:.0f}", f"{100 * r['brief']:.1f}%", f"{r['worst_step']:.1f} ms", f"{r['worst_flush']:.1f} ms",
                   f"{r['memory']:.0f} MB", str(r["leaks"]), str(r["failed"])] for r in ranks])


def _mean(values):
    return float(np.exp(np.mean(np.log(np.maximum(values, 1e-3)))))


def markdown(results):
    algos = [r["algo"] for r in ranking(results)]
    out = ["# Results\n", "Written by `harness.py --report`. Times are CPU milliseconds on one thread, medians over the seeds. "
           "Misses count every state and seed.\n", leaderboard(results)]
    for title, part in (("workload", 1), ("object", 0)):
        groups = {}
        for name in results:
            groups.setdefault(name.split("/")[part], []).append(name)

        def rows(cell):
            return [[g, str(len(names)), *(cell(es) if (es := [results[n]["algos"][a] for n in names if a in results[n]["algos"]]) else "–" for a in algos)] for g, names in groups.items()]

        out += [f"\n## By {title}\n", "Update time, geometric mean over the cases:\n",
                table([title, "cases", *algos], rows(lambda es: f"{_mean([e['update_ms'] for e in es]):.1f}")),
                "\nMissed per million lasting cells:\n",
                table([title, "cases", *algos],
                      rows(lambda es: f"{1e6 * sum(e['lasting_missed'] for e in es) / max(sum(e['lasting'] for e in es), 1):.0f}"))]
    out += ["\n## All cases\n",
            table(["case", "algorithm", *HEAD], [[name if i == 0 else "", a, *_columns(case["algos"][a])]
                                                 for name, case in results.items() for i, a in enumerate(a for a in algos if a in case["algos"])])]
    return "\n".join(out)
