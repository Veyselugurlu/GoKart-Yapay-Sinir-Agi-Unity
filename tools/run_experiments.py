"""
Runs every experiment with the standalone build (Builds/GoKartANN/GoKartANN.exe, menu Tools > Go-Kart > 2. Windows build).
Seed s is used both for the teacher that collects the data and for the network's starting weights.

  python tools/run_experiments.py [--seeds 10] [--workers 4]

Steps (finished runs are skipped, so the script can be restarted):
  1. collect  clean3 = 3 laps, rec3 = 3 laps with recovery manoeuvres, clean1 = 1 lap
  2. train    5 conditions x seeds, 500 epochs
  3. test     every trained network drives in a new session from 4 normal and 8 hard starts
Raw files: docs/week11/data/raw/ (not in git). Tables: docs/week11/data/{collect,train,tests}.csv, epochs.csv
"""
import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXE = Path("Builds/GoKartANN/GoKartANN.exe")
DATA = Path("docs/week11/data")
RAW = DATA / "raw"

DATASETS = {"clean3": ["-laps", "3", "-recovery", "0"],
            "rec3": ["-laps", "3", "-recovery", "1"],
            "clean1": ["-laps", "1", "-recovery", "0"]}

# condition -> (dataset, extra train/test switches)
CONDITIONS = {
    "v2_clean3": ("clean3", []),
    "v2_rec3": ("rec3", []),
    "v2_clean1": ("clean1", []),
    "legacy_data": ("clean3", ["-legacyData", "1"]),
    "legacy_ann": ("clean3", ["-legacyAnn", "1"]),
    "v2_turns_only": ("clean3", ["-dropStraight", "1"]),
}
# Control: networks of an existing condition tested again at half throttle (the earlier rounding halves the throttle)
TEST_ONLY = {"v2_clean3_half": ("v2_clean3", ["-throttleScale", "0.5"])}
LABELS = {
    "v2_clean3": "v2, temiz veri (3 tur)",
    "v2_rec3": "v2, toparlanma verisi (3 tur)",
    "v2_clean1": "v2, temiz veri (1 tur)",
    "legacy_data": "eski veri hazırlama",
    "legacy_ann": "eski ağırlık güncellemesi",
    "v2_clean3_half": "v2, temiz veri (3 tur), yarı gaz",
    "v2_turns_only": "v2, yalnızca dönüş satırları",
}

# (name, start fraction of the lap, sideways offset, yaw)
STARTS = [(f"normal_{i}", i / 4, 0, 0) for i in range(4)]
STARTS += [(f"hard_{i}", (2 * i + 1) / 16, 12 if i % 2 == 0 else -12, 30 if i % 2 == 0 else -30) for i in range(8)]


def run(args, log):
    cmd = [str(EXE), "-batchmode", "-nographics", *args, "-logFile", str(log)]
    subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3600)


def collect(seed, name):
    out = RAW / f"collect_{name}_s{seed}.csv"
    if not out.exists():
        run(["-mode", "collect", "-seed", str(seed), *DATASETS[name],
             "-data", str(RAW / f"data_{name}_s{seed}.csv"), "-out", str(out)], RAW / f"collect_{name}_s{seed}.log")
    return out


def train(seed, cond):
    dataset, extra = CONDITIONS[cond]
    out = RAW / f"epochs_{cond}_s{seed}.csv"
    if not out.exists():
        run(["-mode", "train", "-seed", str(seed), "-epochs", "500", *extra,
             "-data", str(RAW / f"data_{dataset}_s{seed}.csv"), "-weights", str(RAW / f"weights_{cond}_s{seed}.txt"),
             "-out", str(out)], RAW / f"train_{cond}_s{seed}.log")
    return out


def test(seed, cond, start):
    name, frac, offset, yaw = start
    if cond in TEST_ONLY:
        trained, extra = TEST_ONLY[cond]
    else:
        trained = cond
        extra = ["-legacyData", "1"] if "-legacyData" in CONDITIONS[cond][1] else []  # trained on old-style inputs
    out = RAW / f"test_{cond}_s{seed}_{name}.csv"
    if not out.exists():
        run(["-mode", "test", *extra,
             "-weights", str(RAW / f"weights_{trained}_s{seed}.txt"),
             "-startAt", str(frac), "-startOffset", str(offset), "-startYaw", str(yaw),
             "-seconds", "600", "-laps", "3", "-out", str(out), "-path", str(RAW / f"path_{cond}_s{seed}_{name}.csv")],
            RAW / f"test_{cond}_s{seed}_{name}.log")
    return out


def read_last(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))[-1]


def train_log_info(cond, seed):
    log = (RAW / f"train_{cond}_s{seed}.log").read_text(encoding="utf-8", errors="replace")
    line = next((l for l in log.splitlines() if l.startswith("EXPERIMENT train")), "")
    samples = line.split("samples=")[1].split()[0] if "samples=" in line else ""
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    seeds = range(1, a.seeds + 1)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(lambda job: collect(*job), [(s, d) for s in seeds for d in DATASETS]))
        print("collect done", flush=True)
        list(pool.map(lambda job: train(*job), [(s, c) for s in seeds for c in CONDITIONS]))
        print("train done", flush=True)
        list(pool.map(lambda job: test(*job), [(s, c, st) for s in seeds for c in [*CONDITIONS, *TEST_ONLY] for st in STARTS]))
        print("test done", flush=True)

    with open(DATA / "collect.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "seed", "laps", "seconds", "recorded_rows", "swerves", "off_road_steps"])
        for d in DATASETS:
            for s in seeds:
                r = read_last(RAW / f"collect_{d}_s{s}.csv")
                w.writerow([d, s, r["laps"], r["seconds"], r["recorded_rows"], r["swerves"], r["off_road_steps"]])

    with open(DATA / "epochs.csv", "w", newline="", encoding="utf-8") as f, open(DATA / "train.csv", "w", newline="", encoding="utf-8") as g:
        w, wt = csv.writer(f), csv.writer(g)
        w.writerow(["condition", "seed", "epoch", "mse", "alpha"])
        wt.writerow(["condition", "label", "seed", "training_rows", "best_mse", "best_epoch"])
        for c in CONDITIONS:
            for s in seeds:
                rows = list(csv.DictReader(open(RAW / f"epochs_{c}_s{s}.csv", encoding="utf-8")))
                for r in rows:
                    w.writerow([c, s, r["epoch"], r["mse"], r["alpha"]])
                best = min(rows, key=lambda r: float(r["mse"]))
                wt.writerow([c, LABELS[c], s, train_log_info(c, s), best["mse"], best["epoch"]])

    with open(DATA / "tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "label", "seed", "start", "start_kind", "end", "laps", "seconds", "mean_abs_steer", "mean_throttle"])
        for c in [*CONDITIONS, *TEST_ONLY]:
            for s in seeds:
                for st in STARTS:
                    r = read_last(RAW / f"test_{c}_s{s}_{st[0]}.csv")
                    w.writerow([c, LABELS[c], s, st[0], st[0].split("_")[0], r.get("end"), r.get("laps"), r.get("seconds"),
                                r.get("mean_abs_steer"), r.get("mean_throttle")])
    print("tables written")


if __name__ == "__main__":
    main()
