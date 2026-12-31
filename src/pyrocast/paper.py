"""
Reproduction of the two Pyrocast papers.

- Tazi et al. (2022), "Pyrocast: a Machine Learning Pipeline to Forecast
  Pyrocumulonimbus (PyroCb) Clouds", arXiv:2211.13052: Table 1 (event CV),
  Table 3 (spatial CV) and Figure 1 (AUC by NRL state).
- Díaz Salas-Porras et al. (2022), "Identifying the Causes of Pyrocumulonimbus
  (PyroCb)", arXiv:2211.08883: greedy ICP (Figure 2), its validation (Figure 3),
  exhaustive ICP and ICP on HSIC clusters (Appendix A.2, Figure 4).

configs/paper/rf.yaml, cnn.yaml and icp.yaml run every experiment, and
`pyrocast-paper-report` collects their results next to the published numbers.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from pyrocast.utils.data.cube_matching import NRL_STATE_NAMES

W3 = ["cape", "blh", "r650"]
# name: (inputs, era5_variables)
INPUT_SETS = {
    "gs": ("geostationary", None),
    "w3": ("era5", W3),
    "gs+w3": ("both", W3),
    "w19": ("era5", None),
    "gs+w19": ("both", None),
}
MODES = ["detection", "forecast_oracle", "forecast"]
MODE_NAMES = {
    "detection": "Detection",
    "forecast_oracle": "Forecast with oracle",
    "forecast": "Forecast",
}
SCHEMES = {"event": "event_cv", "spatial": "spatial_cv"}
# input sets of each model in the paper's tables
MODELS = {
    "rf": list(INPUT_SETS),
    "cnn": ["gs", "w3", "gs+w3"],
    "aecnn": ["gs", "w3", "gs+w3"],
}
MODEL_NAMES = {"rf": "RF", "cnn": "CNN", "aecnn": "AE-CNN"}

# Table 1 (event CV) and Table 3 (spatial CV) of arXiv:2211.13052, as
# {scheme: {(mode, model): [(mean, std) per input set of the model]}}.
PYROCAST_TABLES = {
    "event": {
        ("detection", "rf"): [(0.96, 0.00), (0.84, 0.04), (0.96, 0.01), (0.90, 0.04), (0.96, 0.01)],
        ("detection", "cnn"): [(0.88, 0.19), (0.69, 0.06), (0.89, 0.14)],
        ("detection", "aecnn"): [(0.97, 0.01), (0.72, 0.05), (0.94, 0.01)],
        ("forecast_oracle", "rf"): [(0.84, 0.03), (0.83, 0.06), (0.88, 0.04), (0.89, 0.05), (0.90, 0.04)],
        ("forecast_oracle", "cnn"): [(0.55, 0.06), (0.67, 0.06), (0.66, 0.10)],
        ("forecast_oracle", "aecnn"): [(0.62, 0.06), (0.72, 0.06), (0.72, 0.04)],
        ("forecast", "rf"): [(0.84, 0.03), (0.82, 0.05), (0.87, 0.03), (0.88, 0.05), (0.90, 0.04)],
        ("forecast", "cnn"): [(0.55, 0.06), (0.73, 0.03), (0.71, 0.05)],
        ("forecast", "aecnn"): [(0.62, 0.06), (0.72, 0.03), (0.75, 0.05)],
    },
    "spatial": {
        ("detection", "rf"): [(0.94, 0.02), (0.76, 0.03), (0.93, 0.03), (0.93, 0.04), (0.93, 0.04)],
        ("detection", "cnn"): [(0.95, 0.01), (0.65, 0.07), (0.87, 0.16)],
        ("detection", "aecnn"): [(0.97, 0.01), (0.67, 0.14), (0.91, 0.01)],
        ("forecast_oracle", "rf"): [(0.70, 0.08), (0.75, 0.05), (0.76, 0.05), (0.79, 0.07), (0.80, 0.06)],
        ("forecast_oracle", "cnn"): [(0.52, 0.03), (0.65, 0.06), (0.63, 0.08)],
        ("forecast_oracle", "aecnn"): [(0.58, 0.05), (0.59, 0.05), (0.68, 0.06)],
        ("forecast", "rf"): [(0.70, 0.08), (0.70, 0.06), (0.73, 0.08), (0.74, 0.05), (0.77, 0.06)],
        ("forecast", "cnn"): [(0.52, 0.03), (0.63, 0.08), (0.64, 0.09)],
        ("forecast", "aecnn"): [(0.58, 0.05), (0.66, 0.06), (0.68, 0.09)],
    },
}  # fmt: skip

# Results of arXiv:2211.08883 (text, and the p-values and AUCs of Figure 2 from
# the original notebook, src/pyrocast/icp/original_icp_neurips_notebook.ipynb).
ICP_REFERENCE = {
    "greedy_order": [
        "v10", "cin", "ch3", "uv250", "ch2", "ch5", "slhf", "r750", "fg10",
        "r650", "u", "ch4", "cvh", "typeL", "typeH", "cvl", "w", "blh",
        "uv10", "z", "ch1", "u10", "sshf", "r850", "v", "ch6", "cape", "alt",
    ],
    "greedy_pvalues": [
        0.9971, 0.9530, 0.9876, 0.9916, 0.9889, 0.9973, 0.9248, 0.6989, 0.9979,
        0.9409, 0.8605, 0.9716, 0.8033, 0.7931, 0.9942, 0.7066, 0.7746, 0.4589,
        0.7420, 0.2669, 0.2736, 0.1811, 0.0023, 0.0068, 6.4e-06, 0.0, 0.0, None,
    ],
    "greedy_causal_set": ["sshf", "r850", "v", "ch6", "cape", "alt"],
    "full_set_auc_noE": 0.9028,
    "exhaustive_variables": [
        "blh", "uv10", "z", "ch1", "u10", "sshf", "r850", "v", "ch6", "cape", "alt",
    ],
    "exhaustive_n_tested": 232,
    "exhaustive_n_accepted": 60,
    "exhaustive_intersection": [],
    "exhaustive_n_defining_sets": 45,
    "clusters_n_tested": 28,
    "clusters_n_accepted": 12,
    "clusters_intersection": ["z", "uv10", "alt", "sshf"],
    "n_samples": 6919,
    "n_positive": 1167,
    "n_wildfires": 83,
}  # fmt: skip


def experiment_grid() -> list[dict]:
    """
    Every cell of Tables 1 and 3 of the Pyrocast paper.

    Returns:
        one dict per cell with keys scheme, model, mode and input_set
    """
    return [
        {"scheme": s, "model": m, "mode": mode, "input_set": i}
        for s in SCHEMES
        for m, input_sets in MODELS.items()
        for mode in MODES
        for i in input_sets
    ]


def run_dir(results_dir: Path, exp: dict) -> Path:
    """
    Run directory of a cell of experiment_grid, as named by the grids of
    configs/paper/rf.yaml and cnn.yaml.

    "Forecast with oracle" on geostationary inputs alone has no ERA5 inputs to
    take from the target time, so it is the "forecast" run (the paper reports the
    same values for both).
    """
    mode = exp["mode"]
    if mode == "forecast_oracle" and INPUT_SETS[exp["input_set"]][0] == "geostationary":
        mode = "forecast"
    if exp["model"] == "rf":
        return results_dir / "rf" / f"{exp['scheme']}_{mode}_{exp['input_set']}"
    name = f"{exp['scheme']}_{exp['model']}_{mode}_{exp['input_set']}"
    return results_dir / "cnn" / name


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _load_metrics(run_dir: Path) -> dict | None:
    path = run_dir / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def collect_pyrocast(results_dir: Path) -> pd.DataFrame:
    """
    Collect the results of the Pyrocast experiment grid.

    Args:
        results_dir: output_dir of the paper configs

    Returns:
        one row per experiment with our and the paper's mean and std AUC; ours
        are NaN for experiments that have not run
    """
    rows = []
    for exp in experiment_grid():
        metrics = _load_metrics(run_dir(results_dir, exp))
        input_sets = MODELS[exp["model"]]
        paper = PYROCAST_TABLES[exp["scheme"]][(exp["mode"], exp["model"])]
        mean, std = paper[input_sets.index(exp["input_set"])]
        rows.append(
            {
                **exp,
                "auc": np.nan if metrics is None else metrics["auc"],
                "auc_std": np.nan if metrics is None else metrics["auc_std"],
                "paper_auc": mean,
                "paper_auc_std": std,
                "n_samples": None if metrics is None else metrics.get("n_samples"),
                "by_state": None if metrics is None else metrics.get("auc_by_state"),
            }
        )
    return pd.DataFrame(rows)


def _cell(mean, std) -> str:
    return "–" if pd.isna(mean) else f"{mean:.2f}±{std:.2f}"


def pyrocast_table(results: pd.DataFrame, scheme: str) -> str:
    """Markdown table in the layout of Table 1/3: ours, then (paper)."""
    header = "| Task | Model | " + " | ".join(INPUT_SETS) + " |"
    lines = [header, "|" + "---|" * (2 + len(INPUT_SETS))]
    for mode in MODES:
        for model in MODELS:
            sub = results[
                (results.scheme == scheme)
                & (results["mode"] == mode)
                & (results.model == model)
            ].set_index("input_set")
            cells = []
            for i in INPUT_SETS:
                if i not in sub.index:
                    cells.append("")
                    continue
                r = sub.loc[i]
                ours = _cell(r.auc, r.auc_std)
                cells.append(f"{ours} ({r.paper_auc:.2f}±{r.paper_auc_std:.2f})")
            lines.append(
                f"| {MODE_NAMES[mode]} | {MODEL_NAMES[model]} | "
                + " | ".join(cells)
                + " |"
            )
    return "\n".join(lines)


def state_table(results: pd.DataFrame, scheme: str) -> str:
    """Markdown table of forecast AUC by NRL state at the input hour (Figure 1)."""
    states = list(dict.fromkeys(NRL_STATE_NAMES.values()))
    lines = [
        "| Model | Inputs | " + " | ".join(states) + " |",
        "|" + "---|" * (2 + len(states)),
    ]
    sub = results[
        (results.scheme == scheme)
        & (results["mode"] == "forecast")
        & results.by_state.notna()
    ]
    for r in sub.itertuples():
        cells = [
            (
                _cell(r.by_state[s]["auc"], r.by_state[s]["auc_std"])
                if s in r.by_state
                else "–"
            )
            for s in states
        ]
        lines.append(
            f"| {MODEL_NAMES[r.model]} | {r.input_set} | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines)


def icp_report(icp_dir: Path) -> str:
    """Markdown comparison of the ICP results with the paper."""
    metrics = _load_metrics(icp_dir)
    if metrics is None:
        return "ICP has not run yet.\n"
    ref = ICP_REFERENCE
    greedy = json.loads((icp_dir / "greedy.json").read_text())
    lines = [
        f"Samples: {metrics['n_samples']} ({metrics['n_positive']} positive, "
        f"{metrics['n_wildfires']} wildfires); paper: {ref['n_samples']} "
        f"({ref['n_positive']} positive, {ref['n_wildfires']} wildfires).",
        "",
        f"Full-set AUC without E: {metrics['full_set_test']['auc_noE']:.3f} "
        f"(paper {ref['full_set_auc_noE']:.3f}).",
        "",
        "Greedy ICP (Figure 2):",
        "",
        "| Step | Excluded | p-value | AUC w/ E | AUC w/o E | Paper excluded | Paper p-value |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, step in enumerate(greedy):
        ref_p = ref["greedy_pvalues"][i]
        lines.append(
            f"| {i + 1} | {step['excluded']} | {step['pval_1tail']:.3g} | "
            f"{step['auc_E']:.3f} | {step['auc_noE']:.3f} | "
            f"{ref['greedy_order'][i]} | {'–' if ref_p is None else f'{ref_p:.3g}'} |"
        )
    ex, cl = metrics["exhaustive"], metrics["clusters"]
    lines += [
        "",
        "| Result | Ours | Paper |",
        "|---|---|---|",
        f"| Greedy causal set (α=0.05) | {', '.join(metrics['greedy_causal_set'])} "
        f"| {', '.join(ref['greedy_causal_set'])} |",
        f"| Exhaustive ICP variables | {', '.join(ex['variables'])} "
        f"| {', '.join(ref['exhaustive_variables'])} |",
        f"| Exhaustive: subsets tested | {ex['n_tested']} | {ref['exhaustive_n_tested']} |",
        f"| Exhaustive: accepted | {ex['n_accepted']} | {ref['exhaustive_n_accepted']} |",
        f"| Exhaustive: intersection | {', '.join(ex['intersection']) or '∅'} | ∅ |",
        f"| Exhaustive: defining sets | {ex['n_defining_sets']} "
        f"| {ref['exhaustive_n_defining_sets']} |",
        f"| HSIC clusters: subsets tested | {cl['n_tested']} | {ref['clusters_n_tested']} |",
        f"| HSIC clusters: accepted | {cl['n_accepted']} | {ref['clusters_n_accepted']} |",
        f"| HSIC clusters: intersection | {', '.join(cl['intersection']) or '∅'} "
        f"| {', '.join(ref['clusters_intersection'])} |",
        "",
        "HSIC clusters: " + "; ".join("{" + ", ".join(c) + "}" for c in cl["clusters"]),
    ]
    return "\n".join(lines) + "\n"


def plot_greedy(greedy: list[dict], alpha: float = 0.05):
    """
    Plot greedy ICP (Figure 2 of the ICP paper): the p-value and the AUCs with
    and without E after each variable is excluded.

    Args:
        greedy: contents of greedy.json
        alpha: significance level drawn as a dashed line

    Returns:
        the matplotlib figure
    """
    import matplotlib.pyplot as plt

    names = [s["excluded"] for s in greedy]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(names, [s["pval_1tail"] for s in greedy], "o")
    axes[0].axhline(alpha, color="grey", ls="--")
    axes[0].set_ylabel("p-value")
    axes[1].plot(names, [s["auc_E"] for s in greedy], "o", label="w/ E")
    axes[1].plot(names, [s["auc_noE"] for s in greedy], "o", label="w/o E")
    axes[1].set_ylabel("AUC")
    axes[1].legend()
    for ax in axes:
        ax.tick_params(axis="x", rotation=90)
        ax.set_xlabel("excluded variable")
    return fig


def plot_validation(validation: list[dict]):
    """
    Plot the validation of greedy ICP (Figure 3 of the ICP paper): event-CV and
    spatial-CV AUC after each greedy step.

    Args:
        validation: contents of validation.json

    Returns:
        the matplotlib figure
    """
    import matplotlib.pyplot as plt

    validation = pd.DataFrame(validation)
    validation["label"] = validation.excluded.fillna("none")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for scheme, g in validation.groupby("scheme"):
        g = g.sort_values("n_excluded")
        axes[0].plot(g.label, g.auc, "o", label=scheme)
        axes[1].plot(g.label, g.auc_std, "o", label=scheme)
    axes[0].set_ylabel("mean AUC")
    axes[1].set_ylabel("std AUC")
    for ax in axes:
        ax.tick_params(axis="x", rotation=90)
        ax.set_xlabel("sequence of excluded variables")
        ax.legend()
    return fig


def plot_hsic(clusters: dict):
    """
    Plot the normalised HSIC between variables (Figure 4 of the ICP paper).

    Args:
        clusters: contents of clusters.json

    Returns:
        the matplotlib figure
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(np.array(clusters["hsic"], dtype=float))
    fig.colorbar(im)
    ticks = np.arange(len(clusters["variables"]))
    ax.set_xticks(ticks, clusters["variables"], rotation=90)
    ax.set_yticks(ticks, clusters["variables"])
    ax.set_title("Normalised HSIC")
    return fig


def plot_figures(results: pd.DataFrame, icp_dir: Path, out_dir: Path) -> list[Path]:
    """
    Plot Figure 1 of the Pyrocast paper and Figures 2-4 of the ICP paper.

    Args:
        results: output of collect_pyrocast
        icp_dir: run directory of the ICP study
        out_dir: directory for the PNG files

    Returns:
        paths of the figures written
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    states = list(dict.fromkeys(NRL_STATE_NAMES.values()))
    for scheme in SCHEMES:
        sub = results[
            (results.scheme == scheme)
            & (results["mode"] == "forecast")
            & results.by_state.notna()
        ]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(9, 4))
        width = 0.8 / len(sub)
        for k, r in enumerate(sub.itertuples()):
            means = [r.by_state.get(s, {}).get("auc", np.nan) for s in states]
            stds = [r.by_state.get(s, {}).get("auc_std", np.nan) for s in states]
            ax.bar(
                np.arange(len(states)) + k * width,
                means,
                width,
                yerr=stds,
                label=f"{MODEL_NAMES[r.model]} {r.input_set}",
            )
        ax.set_xticks(np.arange(len(states)) + 0.4 - width / 2, states)
        ax.set_ylabel("validation AUC")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7, ncol=3)
        ax.set_title(f"Forecast AUC by NRL state at input time ({scheme} CV)")
        paths.append(out_dir / f"fig1_auc_by_state_{scheme}.png")
        fig.savefig(paths[-1], dpi=150, bbox_inches="tight")
        plt.close(fig)

    figures = []
    if (icp_dir / "greedy.json").exists():
        greedy = json.loads((icp_dir / "greedy.json").read_text())
        figures.append(("fig2_greedy_icp.png", plot_greedy(greedy)))
    if (icp_dir / "validation.json").exists():
        validation = json.loads((icp_dir / "validation.json").read_text())
        figures.append(("fig3_greedy_validation.png", plot_validation(validation)))
    if (icp_dir / "clusters.json").exists():
        clusters = json.loads((icp_dir / "clusters.json").read_text())
        figures.append(("fig4_hsic.png", plot_hsic(clusters)))
    for name, fig in figures:
        paths.append(out_dir / name)
        fig.savefig(paths[-1], dpi=150, bbox_inches="tight")
        plt.close(fig)
    return paths


def write_report(results_dir: Path, icp_run: str = "icp") -> Path:
    """
    Write REPORT.md comparing every available result with the papers.

    Args:
        results_dir: output_dir of the paper configs
        icp_run: ICP run directory in results_dir

    Returns:
        path of the report
    """
    results = collect_pyrocast(results_dir)
    out_dir = results_dir / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = plot_figures(results, results_dir / icp_run, out_dir)
    done = results.auc.notna().sum()
    sections = [
        "# Reproduction of the Pyrocast papers",
        "",
        f"{done} of {len(results)} Pyrocast experiments have results. Cells are "
        "our mean ± std validation AUC across 5 folds, with the paper's value "
        "in brackets.",
        "",
        "## Pyrocast, Table 1: event (random wildfire) cross-validation",
        "",
        pyrocast_table(results, "event"),
        "",
        "## Pyrocast, Table 3: spatial (k-means) cross-validation",
        "",
        pyrocast_table(results, "spatial"),
        "",
        "## Pyrocast, Figure 1: forecast AUC by NRL state at the input hour",
        "",
        state_table(results, "event"),
        "",
        "## ICP paper",
        "",
        icp_report(results_dir / icp_run),
        "## Figures",
        "",
        *[f"![{p.stem}]({p.name})" for p in figures],
        "",
    ]
    path = out_dir / "REPORT.md"
    path.write_text("\n".join(sections))
    results.drop(columns="by_state").to_csv(
        out_dir / "pyrocast_results.csv", index=False
    )
    return path


def main_report(argv: list[str] | None = None) -> None:
    """Compare the results of the paper experiments with the published values."""
    parser = argparse.ArgumentParser(description=main_report.__doc__)
    parser.add_argument("--results", default="results/paper", help="run directory")
    parser.add_argument("--icp", default="icp", help="ICP run directory in --results")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    print(f"Wrote {write_report(Path(args.results), args.icp)}")
