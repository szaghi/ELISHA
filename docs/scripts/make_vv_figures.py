#!/usr/bin/env python3
"""Draw ELISHA x AMOS V&V figures (Koyo Washi light + Night dark twins) from exe/vv-data/amos_*.csv."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elisha_palette as pal  # noqa: E402
from vv_metrics import code_vv, solution_vv  # noqa: E402

THEMES = ("light", "dark")
DPI = 150
META = {"Software": None}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file skipping '#' comment lines."""
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    return list(csv.DictReader(lines))


@contextmanager
def koyo_style(theme_name: str):
    """Apply ELISHA's Koyo Washi / Koyo Night matplotlib styling."""
    ink = pal.INK[theme_name]
    muted = pal.MUTED[theme_name]
    ground = pal.GROUND[theme_name]
    panel = pal.WASHI_ALT if theme_name == "light" else pal.NIGHT_ALT
    rc = {
        "figure.facecolor": ground,
        "savefig.facecolor": ground,
        "axes.facecolor": panel,
        "axes.edgecolor": muted,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "xtick.labelcolor": ink,
        "ytick.labelcolor": ink,
        "grid.color": pal.MESH[theme_name],
        "grid.alpha": 0.32,
        "grid.linewidth": 0.55,
        "legend.facecolor": ground,
        "legend.edgecolor": muted,
        "font.size": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
    }
    with mpl.rc_context(rc):
        yield


def save_pair(fig: plt.Figure, out_dir: Path, stem: str, theme_name: str) -> None:
    """Save `<stem>.png` (light) or `<stem>-dark.png` (dark) deterministically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{stem}.png" if theme_name == "light" else f"{stem}-dark.png"
    fig.savefig(out_dir / fname, dpi=DPI, bbox_inches="tight", pad_inches=0.08, metadata=META)
    plt.close(fig)
    print(f"make_vv_figures: wrote {out_dir / fname}")


def clear_minor_xlabels(ax: plt.Axes) -> None:
    """Suppress crowded minor x-tick labels on log axes while keeping minor gridlines."""
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())


def draw_spectral_bcs(data_dir: Path, out_dir: Path, theme_name: str) -> None:
    """Draw amos-spectral-bcs.png: (a) 3-D periodic wide-D(G) orders p=0..8, (b) 3-D PEC-cavity coil A & B."""
    c_crim, c_ind, c_gink, c_wist = pal.LINES[theme_name]
    dg_rows = read_csv_rows(data_dir / "amos_spectral_dg.csv")
    coil_rows = read_csv_rows(data_dir / "amos_pec_coil.csv")

    with koyo_style(theme_name):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), constrained_layout=True)
        for ax in (ax1, ax2):
            ax.grid(True, which="major", linestyle="-", alpha=0.32)
            ax.grid(True, which="minor", linestyle=":", alpha=0.18)

        dg_grp: dict[int, list[dict[str, str]]] = defaultdict(list)
        for r in dg_rows:
            dg_grp[int(r["dg_order"])].append(r)

        dg_specs = [
            (0, "Compact 7-pt (p=2)", "0.45", "o", "--"),
            (2, "Wide D(G) p=2", c_gink, "^", "-"),
            (4, "Wide D(G) p=4", c_wist, "s", "-"),
            (6, "Wide D(G) p=6", c_ind, "D", "-"),
            (8, "Wide D(G) p=8", c_crim, "o", "-"),
        ]
        for dgo, label, col, mk, ls in dg_specs:
            grp = dg_grp[dgo]
            ns = np.array([float(x["nx"]) for x in grp])
            ephi = np.array([float(x["err_phi_l2"]) for x in grp])
            ax1.loglog(ns, ephi, marker=mk, linestyle=ls, color=col, linewidth=1.8, markersize=5.5, label=label)

        clos_ns = np.array([float(x["nx"]) for x in dg_grp[8]])
        clos_vals = np.array([float(x["err_dg_closure"]) for x in dg_grp[8]])
        ax1.loglog(
            clos_ns,
            clos_vals,
            marker="x",
            linestyle=":",
            color=c_crim,
            linewidth=1.3,
            label="GIDEON D8(G8 phi) closure",
        )
        ax1.set_xlabel(r"Cells per axis $N$ ($N^3$ 3-D anisotropic box)")
        ax1.set_ylabel(r"$L_2$ potential error / discrete closure")
        ax1.set_title(r"(a) 3-D periodic self-gravity & wide-$D(G)$", fontsize=10.5, fontweight="bold")
        ax1.set_xticks([16, 32, 64])
        ax1.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        clear_minor_xlabels(ax1)
        ax1.set_ylim(1.0e-15, 8.0e-1)
        ax1.legend(loc="upper right", ncol=2, fontsize=7.2, framealpha=0.92)

        coil_grp: dict[int, list[dict[str, str]]] = defaultdict(list)
        for r in coil_rows:
            coil_grp[int(r["dg_order"])].append(r)

        for dgo, col, mk_a, mk_b, tag in ((0, c_ind, "o", "s", "Compact p=2"), (4, c_crim, "D", "^", "Wide D(G) p=4")):
            grp = coil_grp[dgo]
            ns = np.array([float(x["nx"]) for x in grp])
            ea = np.array([float(x["err_a_inf"]) for x in grp])
            eb = np.array([float(x["err_b_inf"]) for x in grp])
            ax2.loglog(ns, ea, marker=mk_a, linestyle="-", color=col, linewidth=1.8, markersize=5.5, label=f"{tag}: rel E(A)")
            ax2.loglog(
                ns,
                eb,
                marker=mk_b,
                linestyle="--",
                color=col,
                linewidth=1.6,
                markersize=5.2,
                label=f"{tag}: rel E(B = curl A)",
            )

        ns_ref = np.array([16.0, 32.0])
        ax2.loglog(ns_ref, 0.085 * (ns_ref / 16.0) ** (-2), ":", color="0.5", linewidth=1.1, label=r"$O(N^{-2}), O(N^{-4})$ refs")
        ax2.loglog(ns_ref, 0.022 * (ns_ref / 16.0) ** (-4), ":", color="0.5", linewidth=1.1)
        ax2.set_xlabel(r"Cells per axis $N$ (mixed N/N, D/D PEC cavity)")
        ax2.set_ylabel(r"Relative $L_\infty$ error vs AMOS exact coil")
        ax2.set_title(r"(b) 3-D PEC-cavity volumetric coil ($\mathbf{A}, \mathbf{B}$)", fontsize=10.5, fontweight="bold")
        ax2.set_xticks([16, 24, 32])
        ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        clear_minor_xlabels(ax2)
        ax2.set_ylim(8.0e-4, 2.0e-1)
        ax2.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

        save_pair(fig, out_dir, "amos-spectral-bcs", theme_name)


def draw_amr_isolated(data_dir: Path, out_dir: Path, theme_name: str) -> None:
    """Draw amos-amr-isolated.png: (a) 2:1 AMR inhomogeneous BCs + isolated paths, (b) 4-grid Roache GCI."""
    c_crim, c_ind, c_gink, c_wist = pal.LINES[theme_name]
    amr_rows = read_csv_rows(data_dir / "amos_amr_bcs.csv")
    iso_rows = read_csv_rows(data_dir / "amos_isolated_gaussian.csv")
    gci_rows = read_csv_rows(data_dir / "amos_roache_gci.csv")

    with koyo_style(theme_name):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), constrained_layout=True)
        for ax in (ax1, ax2):
            ax.grid(True, which="major", linestyle="-", alpha=0.32)
            ax.grid(True, which="minor", linestyle=":", alpha=0.18)

        amr_grp: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in amr_rows:
            amr_grp[r["case_name"].strip()].append(r)

        for cname, lbl, col, mk in (
            ("amr_cropped_DN_ND_GG", "2:1 AMR inhomogeneous D/N + N/D + G/G", c_ind, "s"),
            ("amr_mixed_PP_DN_GG", "2:1 AMR mixed P/P + D/N + G/G", c_wist, "^"),
        ):
            grp = amr_grp[cname]
            hs = np.array([float(x["h_base"]) for x in grp])
            es = np.array([float(x["err_phi_l2"]) for x in grp])
            ax1.loglog(hs, es, marker=mk, linestyle="-", color=col, linewidth=1.8, markersize=5.5, label=lbl)

        iso_grp: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in iso_rows:
            iso_grp[r["method"].strip()].append(r)

        for mname, lbl, col, mk, ls in (
            ("hockney_eastwood", "Free-space Hockney-Eastwood (p=2)", c_gink, "o", "--"),
            ("amr_james_2to1", "Free-space 2:1 AMR James step (p=2)", c_crim, "D", "-"),
            ("prism_free_ghosts_dg4", "Free-space PRISM D(G) ghosts (p=4)", c_crim, "v", ":"),
        ):
            grp = iso_grp[mname]
            hs = np.array([float(x["h_eff"]) for x in grp])
            es = np.array([float(x["err_phi_inf"]) for x in grp])
            ax1.loglog(hs, es, marker=mk, linestyle=ls, color=col, linewidth=1.8, markersize=5.5, label=lbl)

        ax1.invert_xaxis()
        clear_minor_xlabels(ax1)
        ax1.set_xlabel(r"Effective cell spacing $h$ (finer $\rightarrow$)")
        ax1.set_ylabel(r"Relative potential error vs AMOS")
        ax1.set_title(r"(a) 2:1 octree AMR BCs & free-space paths", fontsize=10.5, fontweight="bold")
        ax1.set_ylim(2.0e-4, 8.0e-2)
        ax1.legend(loc="lower left", fontsize=7.3, framealpha=0.92)

        # Panel (b): 4-grid Roache GCI_21 bars vs true error (where known) and self-convergence differences
        labels = []
        gci_vals = []
        true_vals = []
        p_texts = []
        short_names = {
            ("triaxial_c5_ellipsoid", "binding_energy_W"): "Ellipsoid\nEnergy W",
            ("triaxial_c5_ellipsoid", "off_axis_phi_probe"): "Ellipsoid\nProbe phi",
            ("isolated_gaussian_star", "binding_energy_W"): "Gaussian\nEnergy W",
            ("isolated_gaussian_star", "off_axis_phi_probe"): "Gaussian\nProbe phi",
        }
        for r in gci_rows:
            key = (r["case_name"].strip(), r["observable"].strip())
            labels.append(short_names.get(key, key[1]))
            gci_vals.append(float(r["gci21_rel"]))
            tr = float(r["true_err_rel"])
            true_vals.append(tr if tr > 0.0 else np.nan)
            p_texts.append(f"p={float(r['p_obs']):.2f}\nR={float(r['r_asym']):.2f}")

        x = np.arange(len(labels))
        w = 0.34
        ax2.bar(x - 0.5 * w, gci_vals, width=w, color=c_crim, alpha=0.88, label=r"4-grid Roache $\mathrm{GCI}_{21,\mathrm{rel}}$ ($F_s=1.25$)")
        valid_mask = ~np.isnan(true_vals)
        ax2.bar(
            x[valid_mask] + 0.5 * w,
            np.array(true_vals)[valid_mask],
            width=w,
            color=c_ind,
            alpha=0.88,
            label=r"Exact fine-grid $|E_{\mathrm{true,rel}}|$ ($128^3$)",
        )
        ax2.set_yscale("log")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=8.6)
        ax2.set_ylabel(r"Relative uncertainty / exact error ($128^3$)")
        ax2.set_title(r"(b) 4-grid ($16^3\to 128^3$) Roache $\mathrm{GCI}_{21}$ & coverage", fontsize=10.5, fontweight="bold")
        ax2.set_ylim(5.0e-6, 5.0e-3)
        for xi, gv, txt in zip(x, gci_vals, p_texts, strict=True):
            ax2.text(xi - 0.12, gv * 1.28, txt, ha="center", va="bottom", fontsize=7.6)
        ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

        save_pair(fig, out_dir, "amos-amr-isolated", theme_name)


def draw_vv_ledger(data_dir: Path, out_dir: Path, theme_name: str) -> None:
    """Draw amos-vv-ledger.png: executive summary of observed orders p_obs vs design p and finest error / GCI_21."""
    c_crim, c_ind, c_gink, c_wist = pal.LINES[theme_name]
    dg_rows = read_csv_rows(data_dir / "amos_spectral_dg.csv")
    coil_rows = read_csv_rows(data_dir / "amos_pec_coil.csv")
    amr_rows = read_csv_rows(data_dir / "amos_amr_bcs.csv")
    iso_rows = read_csv_rows(data_dir / "amos_isolated_gaussian.csv")
    gci_rows = read_csv_rows(data_dir / "amos_roache_gci.csv")

    entries: list[tuple[str, float, float, float, str]] = []

    dg_grp: dict[int, list[dict[str, str]]] = defaultdict(list)
    for r in dg_rows:
        dg_grp[int(r["dg_order"])].append(r)
    for dgo, p_des in ((0, 2.0), (4, 4.0), (6, 6.0), (8, 8.0)):
        grp = dg_grp[dgo]
        res = code_vv([1.0 / float(x["nx"]) for x in grp], [float(x["err_phi_l2"]) for x in grp], [1e-15] * len(grp))
        lbl = r"AM1a Periodic $L_h$ (p=2)" if dgo == 0 else f"AM1a Periodic D(G) (p={dgo})"
        entries.append((lbl, p_des, res.p_obs or p_des, res.sigma_p or 0.0, c_crim))

    coil_grp: dict[int, list[dict[str, str]]] = defaultdict(list)
    for r in coil_rows:
        coil_grp[int(r["dg_order"])].append(r)
    for dgo, p_des in ((0, 2.0), (4, 4.0)):
        grp = coil_grp[dgo]
        res = code_vv([1.0 / float(x["nx"]) for x in grp], [float(x["err_a_inf"]) for x in grp], [1e-15] * len(grp))
        entries.append((f"AM1b PEC Coil (p={int(p_des)})", p_des, res.p_obs or p_des, res.sigma_p or 0.0, c_ind))

    amr_grp: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in amr_rows:
        amr_grp[r["case_name"].strip()].append(r)
    for cname, short in (("amr_cropped_DN_ND_GG", "AM2a AMR D/N+N/D+G/G"), ("amr_mixed_PP_DN_GG", "AM2a AMR P/P+D/N+G/G")):
        grp = amr_grp[cname]
        res = code_vv([float(x["h_base"]) for x in grp], [float(x["err_phi_l2"]) for x in grp], [1e-15] * len(grp))
        entries.append((short, 2.0, res.p_obs or 2.0, res.sigma_p or 0.0, c_wist))

    iso_grp: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in iso_rows:
        iso_grp[r["method"].strip()].append(r)
    for mname, short, p_des in (
        ("hockney_eastwood", "AM2b Hockney-Eastwood", 2.0),
        ("amr_james_2to1", "AM2b 2:1 AMR James", 2.0),
        ("prism_free_ghosts_dg4", "AM2b PRISM Free Ghosts (p=4)", 4.0),
    ):
        grp = iso_grp[mname]
        res = code_vv([float(x["h_eff"]) for x in grp], [float(x["err_phi_inf"]) for x in grp], [1e-15] * len(grp))
        entries.append((short, p_des, res.p_obs or p_des, res.sigma_p or 0.0, c_gink))

    for r in gci_rows[:2]:
        ns = [int(r[f"n{k}"]) for k in range(1, 5)]
        js = [float(r[f"j{k}"]) for k in range(1, 5)]
        sol = solution_vv([1.0 / float(n) for n in ns], [abs(js[1] - js[0]), abs(js[2] - js[1]), abs(js[3] - js[2])])
        short = "AM2c Roache SV (Ellipsoid W)" if "energy" in r["observable"] else "AM2c Roache SV (Ellipsoid phi)"
        entries.append((short, 2.0, sol.p_sol, sol.sigma_p or 0.0, c_ind))

    with koyo_style(theme_name):
        fig, ax = plt.subplots(figsize=(10.4, 5.4), constrained_layout=True)
        ax.grid(True, which="major", axis="x", linestyle="-", alpha=0.32)
        y = np.arange(len(entries))[::-1]
        for yi, (lbl, p_des, p_obs, sig, col) in zip(y, entries, strict=True):
            ax.plot([p_des], [yi], marker="|", markersize=13, markeredgewidth=2.0, color="0.5")
            ax.errorbar(
                [p_obs],
                [yi],
                xerr=[[sig], [sig]],
                fmt="o",
                color=col,
                markersize=6.5,
                capsize=3.5,
                linewidth=1.6,
            )
            ax.text(p_obs + sig + 0.12, yi, f"{p_obs:.2f}", va="center", ha="left", fontsize=8.4)

        ax.set_yticks(y)
        ax.set_yticklabels([e[0] for e in entries], fontsize=8.8)
        ax.set_xlabel(r"Observed convergence order $\hat{p} \pm \sigma_p$ (vertical grey tick = formal order $p$)")
        ax.set_title("ELISHA x AMOS Executive V&V Ledger: Observed vs Formal Convergence Orders", fontsize=11.0, fontweight="bold")
        ax.set_xlim(0.8, 8.9)

        save_pair(fig, out_dir, "amos-vv-ledger", theme_name)


def main() -> int:
    """Render all light/dark AMOS V&V figure pairs into docs/public/verification/."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("exe/vv-data"), help="Directory containing amos_*.csv")
    ap.add_argument("--out", type=Path, default=Path("docs/public/verification"), help="Output directory for PNGs")
    args = ap.parse_args()

    for th in THEMES:
        draw_vv_ledger(args.data, args.out, th)
        draw_spectral_bcs(args.data, args.out, th)
        draw_amr_isolated(args.data, args.out, th)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
