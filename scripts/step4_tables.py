"""Step 4: tables over the seeds of the radar detector, from the files of a scored run.

Reads summary/systems.csv (point estimates of every system and seed) and raw/replicates/*.npz (the
resampled values; the same resamples of scenes for every system of a population) and writes, by the
rules of docs/STEP4_PLAN.md:

  seed_systems.csv       each system: mean over the seeds, 95 % interval over scenes of that mean,
                         lowest and highest seed, standard deviation across seeds
  seed_comparisons.csv   each comparison: mean difference, interval, how many seeds agree in sign,
                         verdict (interval on one side of zero and every seed on that side), material or not
  two_part_test.csv      the two-part test of the fusion of three sensors, with Step 3's wording
  expectations.csv       E1 to E8 of the plan against what was measured

Usage: python scripts/step4_tables.py --run RUN_DIR --seeds 0 1 2 3 4
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HEAD = ["mAP", "NDS", "mATE", "mASE", "mAOE", "mAVE", "mAAE", "mAP_present", "mAVE_present", "mATE_present"]
HIGHER = lambda k: k in ("mAP", "NDS", "mAP_present") or k.startswith("AP_")
VEHICLES = {"car", "truck", "bus", "trailer", "construction_vehicle"}


def material(metric, diff, base):
    if metric in ("mAP", "NDS", "mAP_present"):
        return abs(diff) >= 0.01
    if metric in ("mAVE", "mAVE_present", "mATE", "mATE_present"):
        return abs(diff) >= 0.02 and base not in (0, None) and abs(diff) / abs(base) >= 0.05
    return ""


def write(path, rows):
    if not rows:
        return 0
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def bh(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.nonzero(~np.isnan(p))[0]
    if len(ok):
        order = ok[np.argsort(p[ok])]
        adj = p[order] * len(ok) / np.arange(1, len(ok) + 1)
        out[order] = np.minimum(1.0, np.minimum.accumulate(adj[::-1])[::-1])
    return out


def build(run_dir, seeds):
    import step4_run as s4
    from bootstrap_ci import interval, p_two_sided
    fixed, seeded = s4.system_names(seeds)
    point = {}
    for r in csv.DictReader(open(os.path.join(run_dir, "summary", "systems.csv"), newline="")):
        point[(r["population"], r["range"], r["system"], r["metric"])] = float(r["estimate"]) if r["estimate"] not in ("", "nan") else np.nan
    sys_rows, cmp_rows = [], []
    for path in sorted(glob.glob(os.path.join(run_dir, "raw", "replicates", "*.npz"))):
        pid = os.path.basename(path)[:-4]
        pop, rng = pid.split("__")
        if pop.startswith("check_"):
            continue
        z = np.load(path)
        reps, keys = z["reps"].astype(float), [str(k) for k in z["keys"]]
        idx = {str(n): i for i, n in enumerate(z["systems"])}
        scenes = len(z["scenes"])

        def members(name):
            return [f"{name}@s{s}" for s in seeds] if name in seeded else [name]

        def values(name, k):
            """(point estimate of each member, resampled values of the members' mean)."""
            mem = [m for m in members(name) if m in idx]
            if not mem:
                return None, None
            pt = np.array([point[(pop, rng, m, keys[k])] for m in mem])
            return pt, np.mean([reps[:, idx[m], k] for m in mem], axis=0)

        for name in fixed + seeded:
            for k, key in enumerate(keys):
                if key not in HEAD and not (name == "clean/RD" or pop == "val_all" and key.startswith("AP_")):
                    continue
                pt, rp = values(name, k)
                if pt is None:
                    continue
                lo, hi = interval(rp)
                sys_rows.append(dict(population=pop, range=rng, scenes=scenes, system=name, seeds=len(pt) if name in seeded else "", metric=key,
                                     mean=float(np.mean(pt)), ci_low=lo, ci_high=hi,
                                     seed_min=float(np.min(pt)) if name in seeded else "", seed_max=float(np.max(pt)) if name in seeded else "",
                                     seed_sd=float(np.std(pt, ddof=1)) if name in seeded and len(pt) > 1 else ""))
        if pop == "train_sample":
            continue

        def compare(a, b, group, c=None, d=None):
            for k, key in enumerate(keys):
                if key not in HEAD:
                    continue
                terms = [values(n, k) for n in (a, b, c, d) if n is not None]
                if any(t[0] is None for t in terms):
                    return
                n = max(len(t[0]) for t in terms)
                full = [np.broadcast_to(t[0], n) for t in terms]
                per_seed = full[0] - full[1] - ((full[2] - full[3]) if c else 0.0)
                d_rep = terms[0][1] - terms[1][1] - ((terms[2][1] - terms[3][1]) if c else 0.0)
                d_hat = float(np.mean(per_seed))
                lo, hi = interval(d_rep)
                good = 1.0 if HIGHER(key) else -1.0
                up, down = bool(np.all(per_seed * good > 0)), bool(np.all(per_seed * good < 0))
                if lo * good > 0 and hi * good > 0 and up:
                    verdict = "gain"
                elif lo * good < 0 and hi * good < 0 and down:
                    verdict = "loss"
                else:
                    verdict = "no difference shown"
                base = float(np.mean(full[1])) if not c else np.nan
                cmp_rows.append(dict(population=pop, range=rng, scenes=scenes, group=group,
                                     comparison=f"{a} minus {b}" if not c else f"({a} minus {b}) minus ({c} minus {d})", metric=key,
                                     seeds=n if n > 1 else "", base=base, value=float(np.mean(full[0])) if not c else np.nan,
                                     diff=d_hat, ci_low=lo, ci_high=hi, seed_diff_min=float(per_seed.min()), seed_diff_max=float(per_seed.max()),
                                     seeds_better=int(np.sum(per_seed * good > 0)), seeds_worse=int(np.sum(per_seed * good < 0)),
                                     verdict=verdict, material=material(key, d_hat, base) if not c else material(key, d_hat, 1e9) if key in ("mAP", "NDS", "mAP_present") else "",
                                     p=p_two_sided(d_hat, d_rep)))

        for a, b, group in s4.comparisons(seeded):
            compare(a, b, group)
        for a, b, c, d, group in s4.differences():
            compare(a, b, group, c, d)
    for r, adj in zip(cmp_rows, bh([r["p"] for r in cmp_rows])):
        r["p_adjusted"] = adj
        r["adjustment"] = f"Benjamini-Hochberg, {len(cmp_rows)} exploratory comparisons"
    out = os.path.join(run_dir, "summary")
    n1 = write(os.path.join(out, "seed_systems.csv"), sys_rows)
    n2 = write(os.path.join(out, "seed_comparisons.csv"), cmp_rows)

    # ---- the two-part test
    two = []
    for r in cmp_rows:
        if not r["group"].startswith("part") or r["population"] != "val_all":
            continue
        if r["metric"] not in (("mAP", "NDS") if r["range"] == "min0_max0" else ("mAP_present",)):
            continue
        part = 1 if r["group"] == "part1" else 2
        v = r["verdict"]
        word = {"gain": "beats it", "loss": "worse", "no difference shown": "no difference shown"}[v] if part == 1 else \
            {"gain": "better", "loss": "worse", "no difference shown": "no loss shown"}[v]
        a, b = r["comparison"].split(" minus ")
        two.append(dict(part=part, case=r["group"].replace("part2-", "").replace("part1", "all sensors"), rule={"P": "priority", "W": "weighted boxes fusion"}[a.split("/")[1][0]],
                        fused_system=a, reference=b, range=r["range"], metric=r["metric"], fused=r["value"], reference_value=r["base"],
                        diff=r["diff"], ci_low=r["ci_low"], ci_high=r["ci_high"], seeds_better=r["seeds_better"], seeds_worse=r["seeds_worse"],
                        material=r["material"], verdict=word))
    two.sort(key=lambda x: (x["range"], x["rule"], x["part"], x["case"], x["reference"], x["metric"]))
    n3 = write(os.path.join(out, "two_part_test.csv"), two)

    # ---- the expectations
    C = {(r["population"], r["range"], r["comparison"], r["metric"]): r for r in cmp_rows}
    S = {(r["population"], r["range"], r["system"], r["metric"]): r for r in sys_rows}
    full = ("val_all", "min0_max0")
    exp = []

    def cmp(a, b, metric):
        return C.get((*full, f"{a} minus {b}", metric))

    def say(r):
        return f"{r['metric']} {r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}], seeds better/worse {r['seeds_better']}/{r['seeds_worse']}, {r['verdict']}" \
               + (", material" if r["material"] is True else ", small" if r["material"] is False else "")

    def gain_mat(r):
        return r["verdict"] == "gain" and r["material"] is True

    rd = S.get((*full, "clean/RD", "mAP"))
    if rd:
        ap = {k[3][3:]: v["mean"] for k, v in S.items() if k[:3] == (*full, "clean/RD") and k[3].startswith("AP_")}
        best = max(ap, key=ap.get) if ap else ""
        exp.append(dict(id="E1", rule="", expectation="RD alone below 0.10 mAP; best class a vehicle class",
                        measured=f"mAP {rd['mean']:.4f} [{rd['ci_low']:.4f}, {rd['ci_high']:.4f}], seeds {rd['seed_min']:.4f} to {rd['seed_max']:.4f}; "
                                 f"best class {best} (AP {ap.get(best, float('nan')):.4f})",
                        holds=bool(rd["mean"] < 0.10 and best in VEHICLES)))
    for r_ in "PW":
        rule = {"P": "priority", "W": "weighted boxes fusion"}[r_]
        rows = [cmp(f"clean/{r_}:L+C+RD", "clean/P:L+C", m) for m in ("mAP", "NDS")]
        if all(rows):
            exp.append(dict(id="E2", rule=rule, expectation="(L+C+RD) - (L+C): no material gain in mAP or NDS", measured="; ".join(map(say, rows)),
                            holds=not any(gain_mat(x) for x in rows)))
        rows = [cmp(f"clean/{r_}:L+RD", "clean/L", m) for m in ("mAP", "NDS", "mAVE")]
        if all(rows):
            exp.append(dict(id="E3", rule=rule, expectation="(L+RD) - L: no material gain in mAP, NDS or mAVE", measured="; ".join(map(say, rows)),
                            holds=not any(gain_mat(x) for x in rows)))
        rows = [cmp(f"clean/{r_}:C+RD", "clean/C", m) for m in ("NDS", "mAVE", "mAP", "mATE")]
        if all(rows):
            exp.append(dict(id="E4", rule=rule, expectation="(C+RD) - C: material gain in NDS and in mAVE (the LiDAR-removed case)",
                            measured="; ".join(map(say, rows)), holds=gain_mat(rows[0]) and gain_mat(rows[1])))
        rows = [cmp(f"clean/{r_}:C+RD", "clean/C+Rv", m) for m in ("mAVE", "mATE", "NDS")]
        if all(rows):
            exp.append(dict(id="E5", rule=rule, expectation="(C+RD) - (C+Rv): the detector not materially better than the cue in mAVE",
                            measured="; ".join(map(say, rows)), holds=not gain_mat(rows[0])))
        b = "P:L+C" if r_ == "P" else "W:L+C"
        rows = [C.get((*full, f"(sw1/{r_}:L+C+RD minus sw1/{b}) minus (clean/{r_}:L+C+RD minus clean/{b})", m)) for m in ("mAP", "NDS", "mAVE")]
        if all(rows):
            exp.append(dict(id="E6", rule=rule, expectation="on a single LiDAR sweep RD adds more to the triple than with all sensors",
                            measured="; ".join(map(say, rows)),
                            holds=any(x["verdict"] == "gain" for x in rows) and not any(x["verdict"] == "loss" for x in rows)))
        rows = [cmp("nolidar/BF", f"clean/{r_}:C+RD", "mAP")]
        if all(rows):
            exp.append(dict(id="E8", rule=rule, expectation="with the LiDAR removed, C+RD far above BEVFusion (BEVFusion minus C+RD)",
                            measured="; ".join(map(say, rows)), holds=rows[0]["verdict"] == "loss" and rows[0]["material"] is True))
    for x in ("L+RD", "L+C+RD"):
        r = cmp(f"clean/W:{x}", f"clean/P:{x}", "mAP")
        if r:
            exp.append(dict(id="E7", rule=x, expectation="weighted boxes fusion below the priority rule in mAP", measured=say(r), holds=r["verdict"] == "loss"))
    exp.sort(key=lambda e: (e["id"], e["rule"]))
    n4 = write(os.path.join(out, "expectations.csv"), exp)
    return dict(seed_systems=n1, seed_comparisons=n2, two_part_test=n3, expectations=n4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seeds", nargs="*", default=["0", "1", "2", "3", "4"])
    a = ap.parse_args()
    print(json.dumps(build(a.run, [int(s) for s in a.seeds])))
