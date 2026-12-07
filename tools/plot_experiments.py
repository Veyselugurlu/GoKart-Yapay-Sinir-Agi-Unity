"""
Figures and summary for the report from docs/week11/data (written by run_experiments.py).
  python tools/plot_experiments.py
Needs TrainingData/terrain_heights.csv for the track map (menu Tools > Go-Kart > Export terrain heights).
"""
import csv
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path("docs/week11/data")
RAW = DATA / "raw"
OUT = Path("docs/week11/images")
OUT.mkdir(parents=True, exist_ok=True)

ORDER = ["v2_clean3", "v2_rec3", "v2_clean1", "legacy_data", "legacy_ann", "v2_clean3_half", "v2_turns_only"]
TRAINED = {"v2_clean3_half": "v2_clean3"}  # test-only control: same networks, half throttle
COLORS = {"v2_clean3": "#2a6fdb", "v2_rec3": "#1a9e5c", "v2_clean1": "#7fb3ff", "legacy_data": "#e07b00",
          "legacy_ann": "#d1495b", "v2_clean3_half": "#8a63d2", "v2_turns_only": "#0f8b8d"}
plt.rcParams.update({"font.size": 10})


def rows(name):
    with open(DATA / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ms(values):
    values = list(values)
    return [round(st.mean(values), 4), round(st.stdev(values), 4) if len(values) > 1 else 0.0]


def main():
    train, tests, epochs, collect = rows("train.csv"), rows("tests.csv"), rows("epochs.csv"), rows("collect.csv")
    labels = {r["condition"]: r["label"] for r in tests}
    seeds = sorted({int(r["seed"]) for r in train})
    summary = {"seeds": len(seeds), "conditions": {}, "datasets": {}}

    # ---- datasets: size and steering mix
    for d in ["clean3", "rec3", "clean1"]:
        straight = left = right = 0
        for s in seeds:
            with open(RAW / f"data_{d}_s{s}.csv", encoding="utf-8") as f:
                next(f)
                for line in f:
                    steer = float(line.rsplit(",", 1)[1])
                    straight += steer == 0
                    left += steer < 0
                    right += steer > 0
        total = straight + left + right
        c = [r for r in collect if r["dataset"] == d]
        summary["datasets"][d] = {
            "rows_per_run": ms(float(r["recorded_rows"]) for r in c),
            "seconds_per_run": ms(float(r["seconds"]) for r in c),
            "swerves_per_run": ms(float(r["swerves"]) for r in c),
            "teacher_off_road_steps": sum(int(r["off_road_steps"]) for r in c),
            "share_pct": {"straight": round(100 * straight / total, 1), "left": round(100 * left / total, 1), "right": round(100 * right / total, 1)},
        }

    # ---- per condition
    for c in ORDER:
        tr = [r for r in train if r["condition"] == TRAINED.get(c, c)]
        te = [r for r in tests if r["condition"] == c]
        entry = {"label": labels[c],
                 "training_rows": ms(float(r["training_rows"]) for r in tr),
                 "best_mse": ms(float(r["best_mse"]) for r in tr),
                 "best_epoch": ms(float(r["best_epoch"]) for r in tr),
                 "seconds_for_3_laps": ms(float(r["seconds"]) for r in te if r["end"] == "laps_done") if any(r["end"] == "laps_done" for r in te) else None,
                 "mean_throttle": round(st.mean(float(r["mean_throttle"]) for r in te), 3)}
        for kind in ["normal", "hard"]:
            k = [r for r in te if r["start_kind"] == kind]
            per_seed = [st.mean(float(r["end"] == "laps_done") for r in k if int(r["seed"]) == s) * 100 for s in seeds]
            entry[kind] = {
                "tests": len(k),
                "success_pct": round(100 * sum(r["end"] == "laps_done" for r in k) / len(k), 1),
                "success_pct_per_seed": ms(per_seed),
                "mean_laps": ms(min(3.0, max(0.0, float(r["laps"]))) for r in k),
                "ends": dict(Counter(r["end"] for r in k)),
                "seeds_all_success": sum(1 for v in per_seed if v == 100),
            }
        summary["conditions"][c] = entry

    # ---- figure: success rate
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    x = np.arange(len(ORDER))
    for off, kind, alpha, name in [(-0.2, "normal", 1.0, "normal başlangıç (4 nokta)"), (0.2, "hard", 0.5, "zor başlangıç (8 nokta, ±12 birim, ±30°)")]:
        means = [summary["conditions"][c][kind]["success_pct"] for c in ORDER]
        ax.bar(x + off, means, 0.4, color=[COLORS[c] for c in ORDER], alpha=alpha, label=name, edgecolor="#333", linewidth=0.5)
        for xi, c in zip(x + off, ORDER):
            per = [st.mean(float(r["end"] == "laps_done") for r in tests if r["condition"] == c and r["start_kind"] == kind and int(r["seed"]) == s) * 100 for s in seeds]
            ax.scatter(np.full(len(per), xi) + np.linspace(-0.12, 0.12, len(per)), per, s=9, color="#222", zorder=3)
        for xi, mv in zip(x + off, means):
            ax.text(xi, min(mv + 3, 104), f"{mv:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[c].replace(", ", ",\n").replace(" hazırlama", "\nhazırlama").replace(" güncellemesi", "\ngüncellemesi") for c in ORDER], fontsize=9)
    ax.set_ylabel("3 turu tamamlayan testler (%)")
    ax.set_ylim(0, 110)
    ax.set_title(f"Sürüş testi: yoldan çıkmadan 3 tur ({len(seeds)} seed, noktalar: seed başına oran; koyu: normal, açık: zor başlangıç)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "success.png", dpi=140)
    plt.close(fig)

    # ---- figure: MSE curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    by = defaultdict(lambda: defaultdict(list))
    for r in epochs:
        by[r["condition"]][int(r["epoch"])].append(float(r["mse"]))
    for ax, conds, title in [(axes[0], ["v2_clean3", "v2_rec3", "v2_clean1", "legacy_ann", "v2_turns_only"], "Hedefler [-1, 1] aralığında"),
                             (axes[1], ["legacy_data"], "Eski veri hazırlama: hedefler [0, 1] aralığında")]:
        for c in conds:
            ep = sorted(by[c])
            m = np.array([np.mean(by[c][e]) for e in ep])
            sd = np.array([np.std(by[c][e]) for e in ep])
            ax.plot(ep, m, color=COLORS[c], lw=1.8, label=labels[c])
            ax.fill_between(ep, m - sd, m + sd, color=COLORS[c], alpha=0.15)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE (o epoch'ta ölçülen)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Eğitim hatası ({len(seeds)} seed ortalaması, gölge: ±1 std)")
    fig.tight_layout()
    fig.savefig(OUT / "mse_curves.png", dpi=140)
    plt.close(fig)

    # ---- figure: training MSE vs driving
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for c in ["v2_clean3", "v2_rec3", "v2_clean1", "legacy_ann", "v2_turns_only"]:
        xs, ys = [], []
        for s in seeds:
            mse = float(next(r["best_mse"] for r in train if r["condition"] == c and int(r["seed"]) == s))
            laps = st.mean(min(3.0, max(0.0, float(r["laps"]))) for r in tests if r["condition"] == c and int(r["seed"]) == s and r["start_kind"] == "hard")
            xs.append(mse); ys.append(laps)
        ax.scatter(xs, ys, color=COLORS[c], label=labels[c], s=28)
    ax.set_xlabel("En iyi eğitim MSE'si")
    ax.set_ylabel("Zor başlangıçlarda ortalama tur (en çok 3)")
    ax.set_title("Düşük eğitim hatası iyi sürüş demek mi? (her nokta bir seed)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "mse_vs_laps.png", dpi=140)
    plt.close(fig)

    # ---- figure: steering mix of the data
    fig, ax = plt.subplots(figsize=(8, 3.4))
    names = {"clean3": "temiz, 3 tur", "rec3": "toparlanma, 3 tur", "clean1": "temiz, 1 tur"}
    left_edge = np.zeros(3)
    for part, color, tr in [("left", "#e07b00", "sola (-1)"), ("straight", "#9aa5b1", "düz (0)"), ("right", "#2a6fdb", "sağa (+1)")]:
        vals = np.array([summary["datasets"][d]["share_pct"][part] for d in names])
        ax.barh(list(names.values()), vals, left=left_edge, color=color, label=tr)
        for i, (l, v) in enumerate(zip(left_edge, vals)):
            ax.text(l + v / 2, i, f"%{v:.0f}", ha="center", va="center", fontsize=9, color="white" if part != "straight" else "black")
        left_edge += vals
    ax.set_xlabel("Kayıtlardaki direksiyon komutlarının payı (%)")
    ax.set_xlim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=9)
    ax.set_title("Toplanan verinin dağılımı (10 seed toplamı)")
    fig.tight_layout()
    fig.savefig(OUT / "data_distribution.png", dpi=140)
    plt.close(fig)

    # ---- figure: track map with paths
    heights = Path("TrainingData/terrain_heights.csv")
    if heights.exists():
        h = np.loadtxt(heights, delimiter=",")
        ext = [-252.6, -252.6 + 500, -228, -228 + 500]
        cl = np.loadtxt("Assets/GoKart/Resources/centerline.csv", delimiter=",", skiprows=1)
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        for ax, c in zip(axes, ["v2_clean3", "v2_rec3"]):
            ax.imshow(h < 1, origin="lower", extent=ext, cmap="Greys_r", alpha=0.35)
            ax.plot(cl[:, 0], cl[:, 1], color="#999", lw=0.8, ls="--")
            for name in [f"hard_{i}" for i in range(8)]:
                p = RAW / f"path_{c}_s1_{name}.csv"
                if not p.exists():
                    continue
                d = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
                end = next(r["end"] for r in tests if r["condition"] == c and r["seed"] == "1" and r["start"] == name)
                ax.plot(d[:, 1], d[:, 2], lw=1.1, color="#1a9e5c" if end == "laps_done" else "#d1495b")
                ax.plot(d[0, 1], d[0, 2], "o", ms=4, color="black")
                if end != "laps_done":
                    ax.plot(d[-1, 1], d[-1, 2], "x", ms=8, mew=2, color="#d1495b")
            ax.set_title(f"{labels[c]}, seed 1\nyeşil: 3 tur tamam, kırmızı: yoldan çıktı (x), nokta: başlangıç", fontsize=9)
            ax.set_aspect("equal")
            ax.set_xlim(ext[0] + 40, ext[1] - 30)
            ax.set_ylim(ext[2] + 40, ext[3] - 30)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle("Zor başlangıçlardan sürüş izleri (yolun kenarında, 30° yanlış yönde)")
        fig.tight_layout()
        fig.savefig(OUT / "track_paths.png", dpi=130)
        plt.close(fig)

    (DATA / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
