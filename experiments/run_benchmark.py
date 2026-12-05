import argparse
import csv
from functools import partial
import json
from pathlib import Path
import platform
from statistics import median
import tempfile
from time import perf_counter

import matplotlib
import numpy as np
import scipy

from separable_deblurring.model import blur_kernels, observation_grid, relative_error, sensitivity, synthetic_image
from separable_deblurring.solvers import householder_solve, library_lu, library_qr, regularized_qr, solve_image


CONFIG = Path(__file__).resolve().parent / "configs" / "benchmark.json"
DIRECT_METHODS = {"library_lu": library_lu, "library_qr": library_qr, "custom_householder_qr": householder_solve}


def prepare(spec, family, settings):
    image = synthetic_image(spec["size"], spec["scene"])
    left, right = blur_kernels(len(image), family, settings["symmetric_radius"])
    blurry = left @ image @ right
    spectrum, sensitive = sensitivity(left, right)
    observations = list(observation_grid(blurry, sensitive, settings["relative_amplitudes"], settings["random_seed"]))
    return image, left, right, blurry, spectrum, observations


def evaluate(case, name, solve, family):
    image, left, right, blurry, _, observations = case
    rows, panels = [], {}
    for direction, amplitude, observed in observations:
        _, recovered = solve_image(solve, observed, left, right)
        if direction == "clean":
            clean = recovered
        rows.append({
            "kernel": family,
            "method": name,
            "direction": direction,
            "relative_amplitude": amplitude,
            "realized_amplitude": relative_error(observed, blurry),
            "relative_forward_error": relative_error(recovered, image),
            "relative_data_residual": relative_error(left @ recovered @ right, observed),
            "relative_solution_change": relative_error(recovered, clean),
        })
        panels[direction, amplitude] = (observed, recovered)
    return rows, panels


def calibrate(case, settings):
    records = []
    for parameter in (0, *settings["lambda_grid"]):
        solve = partial(regularized_qr, parameter=parameter)
        result, _ = evaluate(case, "calibration", solve, "symmetric")
        records.append({"lambda": parameter, "worst_forward_error": max(row["relative_forward_error"] for row in result)})
    return min(records[1:], key=lambda record: (record["worst_forward_error"], record["lambda"]))["lambda"], records


def clean_results(cases):
    rows = []
    for family, (image, left, right, blurry, _, _) in cases.items():
        for name, solve in DIRECT_METHODS.items():
            _, recovered = solve_image(solve, blurry, left, right)
            elapsed = []
            for _ in range(5):
                start = perf_counter()
                solve_image(solve, blurry, left, right)
                elapsed.append(perf_counter() - start)
            rows.append({"kernel": family, "method": name,
                         "relative_forward_error": relative_error(recovered, image),
                         "relative_data_residual": relative_error(left @ recovered @ right, blurry),
                         "median_elapsed_seconds": median(elapsed)})
    return rows


def validation_results(cases, selected, amplitude):
    regularized = partial(regularized_qr, parameter=selected)
    rows, panels, checks = [], {}, {}
    for family, case in cases.items():
        direct, direct_images = evaluate(case, "direct", householder_solve, family)
        stabilized, stabilized_images = evaluate(case, "regularized", regularized, family)
        rows.extend(direct + stabilized)
        observed, recovered = direct_images["sensitive", amplitude]
        panels[family] = case[0], observed, recovered, stabilized_images["sensitive", amplitude][1]
        final = direct[-1]
        _, clean = solve_image(householder_solve, case[3], case[1], case[2])
        predicted = final["realized_amplitude"] * np.linalg.norm(case[3]) * case[4]["maximum_absolute_gain"] / np.linalg.norm(clean)
        disagreement = abs(final["relative_solution_change"] / predicted - 1)
        if disagreement > 1e-5:
            raise ValueError(f"Sensitive-direction gain check failed for {family}.")
        checks[family] = {**case[4], "gain_prediction_relative_disagreement": float(disagreement)}
    return rows, panels, checks


def plot_results(directory, rows, panels, settings):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8), sharey=True)
    ticks = ["Clean", *(f"{level:.0e}" for level in settings["relative_amplitudes"])]
    for axis, family in zip(axes, panels):
        for method, line in (("direct", "--"), ("regularized", "-")):
            for direction, color, marker in (("random", "#146580", "o"), ("sensitive", "#963d20", "s")):
                values = [row["relative_forward_error"] for row in rows
                          if row["kernel"] == family and row["method"] == method and row["direction"] in ("clean", direction)]
                axis.semilogy(range(len(values)), values, color=color, linestyle=line, marker=marker,
                              label=f"{method.title()}, {direction}")
        axis.set_title(f"{family.title()} blur")
        axis.set_xticks(range(len(ticks)), ticks)
        axis.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Relative Frobenius forward error")
    fig.suptitle("Equal-norm perturbations on the same synthetic image", fontsize=13)
    fig.supxlabel("Relative perturbation amplitude", y=.14)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .016))
    fig.subplots_adjust(left=.115, right=.97, top=.82, bottom=.25, wspace=.16)
    fig.savefig(directory / "perturbations.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(8.2, 4.4))
    fig.subplots_adjust(left=.13, right=.98, top=.83, bottom=.06, wspace=.1, hspace=.13)
    for row, (family, images) in zip(axes, panels.items()):
        for axis, image in zip(row, images):
            axis.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axis.set_axis_off()
        position = row[0].get_position()
        fig.text(.012, position.y0 + position.height / 2, family.title(), ha="left", va="center")
    for axis, title in zip(axes[0], ("Ground truth", "Observation", "Direct solve", "Regularized solve")):
        axis.set_title(title)
    fig.suptitle(f"Sensitive-direction reconstructions at amplitude {settings['display_amplitude']:.0e}", fontsize=12)
    fig.savefig(directory / "reconstructions.png", dpi=170)
    plt.close(fig)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Run the synthetic separable deblurring benchmark.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory. Already exists: {args.output}")
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    amplitudes = settings["relative_amplitudes"]
    if (not amplitudes or amplitudes != sorted(set(amplitudes)) or not all(a > 0 for a in amplitudes)
            or settings["display_amplitude"] not in amplitudes or not settings["lambda_grid"]
            or not all(value > 0 for value in settings["lambda_grid"])):
        parser.error("Use positive, ordered amplitudes, a matching display amplitude, and positive lambda candidates.")
    calibration = prepare(settings["calibration"], "symmetric", settings)
    selected, candidates = calibrate(calibration, settings)
    cases = {family: prepare(settings["validation"], family, settings) for family in ("symmetric", "motion")}
    clean = clean_results(cases)
    rows, panels, spectra = validation_results(cases, selected, settings["display_amplitude"])
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        pending = Path(temporary) / "results"
        pending.mkdir()
        write_csv(pending / "noise_free.csv", clean)
        write_csv(pending / "perturbations.csv", rows)
        write_csv(pending / "calibration.csv", candidates)
        diagnostics = {
            "settings": settings, "selected_lambda": selected, "spectra": spectra,
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": scipy.__version__, "matplotlib": matplotlib.__version__, "system": platform.system()},
        }
        (pending / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        plot_results(pending, rows, panels, settings)
        pending.rename(output)
    print(f"Selected lambda = {selected:g}; saved {len(clean)} clean and {len(rows)} perturbation rows to {output}")


if __name__ == "__main__":
    main()
