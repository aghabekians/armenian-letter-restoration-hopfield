"""Run the letter restoration demo and noise resistance experiment."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from hopfield import HopfieldNetwork, add_noise, hamming_distance
from patterns import IMAGE_SHAPE, load_patterns


NOISE_LEVELS = [0, 5, 10, 15, 20, 25, 30, 40, 50]
COLORS = ["#146C94", "#D97706", "#0F766E", "#7445A1", "#BE456B", "#52657A"]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_demo(network, patterns, noise, rng):
    examples = {}
    for letter, original in patterns.items():
        noisy = add_noise(original, noise, rng)
        restored, energies = network.restore(noisy)
        examples[letter] = (original, noisy, restored, energies)
    return examples


def evaluate(network, patterns, trials, rng):
    summary = []
    details = []

    for noise in NOISE_LEVELS:
        correct = 0
        for letter, original in patterns.items():
            recovered = 0
            for _ in range(trials):
                noisy = add_noise(original, noise, rng)
                restored, _ = network.restore(noisy)
                if np.array_equal(original, restored):
                    recovered += 1
            correct += recovered
            details.append({
                "noise_percent": noise,
                "letter": letter,
                "correct": recovered,
                "trials": trials,
                "recovery_percent": round(100 * recovered / trials, 2),
            })

        total = trials * len(patterns)
        summary.append({
            "noise_percent": noise,
            "flipped_pixels": round(np.prod(IMAGE_SHAPE) * noise / 100),
            "correct": correct,
            "trials": total,
            "recovery_percent": round(100 * correct / total, 2),
        })
    return summary, details


def save_figures(plt, examples, summary, noise, output_dir):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#344054",
        "text.color": "#172B4D",
        "axes.edgecolor": "#D0D5DD",
    })

    fig, axes = plt.subplots(len(examples), 3, figsize=(7.8, 10.5), squeeze=False)
    fig.suptitle(f"Armenian letter restoration | {noise:g}% noise",
                 fontsize=16, fontweight="bold", y=0.98)

    for i, (letter, (original, noisy, restored, _)) in enumerate(examples.items()):
        for j, image in enumerate((original, noisy, restored)):
            ax = axes[i, j]
            ax.imshow(image.reshape(IMAGE_SHAPE), cmap="gray_r",
                      vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#D0D5DD")

        axes[i, 0].set_ylabel(letter, rotation=0, fontsize=18,
                              labelpad=22, va="center")
        axes[i, 2].set_xlabel(
            f"Errors: {hamming_distance(original, noisy)} → "
            f"{hamming_distance(original, restored)}", fontsize=9
        )

    for ax, title in zip(axes[0], ["Original", "Noisy", "Restored"]):
        ax.set_title(title, fontweight="bold", pad=10)

    fig.subplots_adjust(left=0.12, right=0.96, top=0.91, bottom=0.04,
                        wspace=0.2, hspace=0.4)
    fig.savefig(output_dir / "letter_restoration.png", dpi=160,
                facecolor="white")

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for (letter, (_, _, _, energies)), color in zip(examples.items(), COLORS):
        ax.plot(range(len(energies)), energies, marker="o", color=color,
                linewidth=2, label=letter)
    ax.set_title(f"Energy during restoration ({noise:g}% noise)",
                 loc="left", fontweight="bold")
    ax.set(xlabel="Completed sweeps", ylabel="Network energy")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(axis="y", color="#E4E7EC")
    ax.legend(ncol=3, loc="best", frameon=False)
    fig.savefig(output_dir / "energy_convergence.png", dpi=170,
                facecolor="white")

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    x = [row["noise_percent"] for row in summary]
    y = [row["recovery_percent"] for row in summary]
    ax.plot(x, y, marker="o", color="#146C94", linewidth=2.5)
    ax.fill_between(x, y, color="#146C94", alpha=0.09)
    for i in [0, 4, 6, 7, 8]:
        offset = (10, 9) if i in (7, 8) else (0, 9)
        ax.annotate(f"{y[i]:g}%", (x[i], y[i]),
                    xytext=offset, textcoords="offset points",
                    ha="left" if i in (7, 8) else "center",
                    color="#146C94", fontsize=9)
    ax.set_title("Exact recovery vs. corrupted pixels",
                 loc="left", fontweight="bold")
    ax.set(xlabel="Noise (%)", ylabel="Exact recovery (%)",
           xlim=(-2, 55), ylim=(-5, 111), xticks=x, yticks=range(0, 101, 20))
    ax.grid(axis="y", color="#E4E7EC")
    fig.savefig(output_dir / "noise_robustness.png", dpi=170,
                facecolor="white")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", type=float, default=20,
                        help="Noise percentage for the visual demo (default: 20)")
    parser.add_argument("--trials", type=int, default=100,
                        help="Trials per letter and noise level (default: 100)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--show", action="store_true",
                        help="Display plots as well as saving them")
    args = parser.parse_args()
    if not 0 <= args.noise <= 100:
        parser.error("--noise must be between 0 and 100")
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    return args


def main():
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    patterns = load_patterns()
    network = HopfieldNetwork().fit(list(patterns.values()))

    # Preserve the original experiment's random sequence: demo first, then evaluation.
    examples = run_demo(network, patterns, args.noise, rng)
    demo_rows = []
    for letter, (original, noisy, restored, energies) in examples.items():
        before = hamming_distance(original, noisy)
        after = hamming_distance(original, restored)
        print(f"{letter}: Hamming distance {before} -> {after}")
        for sweep, energy in enumerate(energies):
            demo_rows.append({
                "letter": letter, "sweep": sweep, "energy": energy,
                "hamming_before": before, "hamming_after": after,
            })

    summary, details = evaluate(network, patterns, args.trials, rng)
    print("\nNoise (%) | Exact recovery (%)")
    for row in summary:
        print(f"{row['noise_percent']:9} | {row['recovery_percent']:6.2f} "
              f"({row['correct']}/{row['trials']})")

    write_csv(args.output_dir / "recovery_results.csv", summary)
    write_csv(args.output_dir / "per_letter_results.csv", details)
    write_csv(args.output_dir / "demo_energy.csv", demo_rows)

    config = {
        "seed": args.seed,
        "demo_noise_percent": args.noise,
        "noise_levels_percent": NOISE_LEVELS,
        "trials_per_letter": args.trials,
        "number_of_patterns": len(patterns),
        "image_shape": list(IMAGE_SHAPE),
        "update_order": "sequential",
        "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
    }
    (args.output_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    save_figures(plt, examples, summary, args.noise, args.output_dir)
    print(f"\nResults saved to {args.output_dir.resolve()}")

    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
