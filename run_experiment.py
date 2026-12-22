"""
Runs every experiment for the paper and writes the tables to results/
and the figures to figures/.

    python run_experiment.py

Training period : 2021-01-04 .. 2025-12-31 (used to build P)
Test period     : 2026-01-02 .. 2026-12-02 (never seen while building P)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, binomtest

import markov as mk

ROOT = Path(__file__).parent
DATA_FILE = ROOT / "data" / "mag7_adjclose.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]
TEST_START = "2026-01-01"
THRESH_3 = [-0.005, 0.005]
THRESH_5 = [-0.02, -0.005, 0.005, 0.02]
HORIZONS = [1, 5, 10]

# colors (Down / Flat / Up follow a red-gray-blue diverging scheme)
RED, GRAY, BLUE = "#ec4647", "#9c9c9c", "#257de0"
ORANGE, AQUA = "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def split_states(dates, prices, thresholds):
    """
    Turn a price series into states and split them into a training sequence
    and a list of test transitions (today, tomorrow).
    The first test transition starts from the last training day, so no day is wasted.
    """
    r = mk.daily_returns(prices)
    s = mk.to_states(r, thresholds)
    d = dates[1:]  # a return belongs to the day it ends on

    is_test = d >= pd.Timestamp(TEST_START)
    first_test = np.argmax(is_test)

    train = s[~is_test]
    test_today = s[first_test - 1:-1]
    test_next = s[first_test:]
    return train, test_today, test_next, r, d


def n_step_accuracy(Pn, s, n, tie_order):
    """Accuracy of predicting the state n days ahead with the most likely entry of P^n."""
    if len(s) <= n:
        return np.nan
    today, later = s[:-n], s[n:]
    guess = mk.predict(Pn[today], tie_order)
    return np.mean(guess == later)


def brier(prob_rows, actual, n_states):
    """Mean Brier score of probabilistic forecasts (lower is better)."""
    onehot = np.eye(n_states)[actual]
    return np.mean(np.sum((prob_rows - onehot) ** 2, axis=1))


def analyse(ticker, dates, prices, thresholds, names):
    k = len(names)
    train, today, nxt, r, d = split_states(dates, prices, thresholds)

    P, C = mk.transition_matrix(train, k)
    eigvals, Q, Q_inv = mk.diagonalize(P)
    recon_err = np.max(np.abs(Q @ np.diag(eigvals) @ Q_inv - P))

    pi = mk.steady_state(P)
    pi_from_power = mk.matrix_power_diag(eigvals, Q, Q_inv, 200)[0]

    train_freq = np.bincount(train, minlength=k) / len(train)
    majority = np.argmax(train_freq)
    tie_order = np.argsort(-train_freq, kind="stable")

    # one-step prediction on the test year, using P^1 = Q D Q^-1 like every other horizon
    P1 = mk.matrix_power_diag(eigvals, Q, Q_inv, 1)
    pred = mk.predict(P1[today], tie_order)
    train_r = r[d < pd.Timestamp(TEST_START)]

    # test sequence including the starting day, used for the n-step horizons
    s_test_full = np.concatenate([[today[0]], nxt])
    n_acc = {}
    for n in HORIZONS:
        Pn = mk.matrix_power_diag(eigvals, Q, Q_inv, n)
        n_acc[n] = n_step_accuracy(Pn, s_test_full, n, tie_order)

    # does today's state tell us anything about tomorrow at all?
    _, p_value, _, _ = chi2_contingency(C)

    return {
        "ticker": ticker,
        "P": P,
        "counts": C,
        "eigvals": eigvals,
        "Q": Q,
        "Q_inv": Q_inv,
        "recon_err": recon_err,
        "pi": pi,
        "pi_power_err": np.max(np.abs(pi - pi_from_power)),
        "lam2": np.abs(eigvals[1]),
        "steps": mk.steps_to_converge(eigvals),
        "n_train": len(train) - 1,
        "n_test": len(nxt),
        "acc_markov": np.mean(pred == nxt),
        "acc_persist": np.mean(today == nxt),
        "acc_majority": np.mean(nxt == majority),
        "majority_state": names[majority],
        "acc_random": 1 / k,
        "brier_markov": brier(P[today], nxt, k),
        "brier_base": brier(np.tile(train_freq, (len(nxt), 1)), nxt, k),
        "n_step": n_acc,
        "chi2_p": p_value,
        "test_freq": np.bincount(nxt, minlength=k) / len(nxt),
        "train_freq": train_freq,
        "train_std": np.std(train_r, ddof=1),
        "today": today,
        "next": nxt,
        "pred": pred,
        "majority": majority,
    }


def fmt_matrix(M, names, digits=3):
    width = max(len(n) for n in names) + 2
    head = " " * width + "".join(f"{n:>{width}}" for n in names)
    rows = [f"{names[i]:<{width}}" + "".join(f"{x:>{width}.{digits}f}" for x in M[i]) for i in range(len(names))]
    return "\n".join([head] + rows)


def fmt_eig(z):
    if abs(z.imag) < 1e-12:
        return f"{z.real:.4f}"
    return f"{z.real:.4f}{z.imag:+.4f}i"


def write_tables(res3, res5):
    RESULTS.mkdir(exist_ok=True)

    # every matrix in a readable text file, handy for copying into the paper
    lines = []
    for r in res3:
        lines.append(f"===== {r['ticker']} =====")
        lines.append(f"training transitions: {r['n_train']}, test transitions: {r['n_test']}")
        lines.append("\nTransition counts C")
        lines.append(fmt_matrix(r["counts"], mk.STATES_3, digits=0))
        lines.append("\nTransition matrix P")
        lines.append(fmt_matrix(r["P"], mk.STATES_3))
        lines.append("\nEigenvalues: " + ", ".join(fmt_eig(z) for z in r["eigvals"]))
        lines.append("Q (right eigenvectors as columns):")
        lines.append(np.array2string(r["Q"], precision=4, suppress_small=True))
        lines.append(f"max |QDQ^-1 - P| = {r['recon_err']:.2e}")
        lines.append("Steady state pi: " + ", ".join(f"{n}={p:.4f}" for n, p in zip(mk.STATES_3, r["pi"])))
        lines.append(f"max |pi - row of P^200| = {r['pi_power_err']:.2e}")
        lines.append("")
    (RESULTS / "matrices_3state.txt").write_text("\n".join(lines))

    rows = []
    for r in res3:
        rows.append({
            "ticker": r["ticker"],
            "lambda_1": fmt_eig(r["eigvals"][0]),
            "lambda_2": fmt_eig(r["eigvals"][1]),
            "lambda_3": fmt_eig(r["eigvals"][2]),
            "|lambda_2|": round(r["lam2"], 4),
            "steps_to_1e-3": r["steps"],
            "pi_down": round(r["pi"][0], 4),
            "pi_flat": round(r["pi"][1], 4),
            "pi_up": round(r["pi"][2], 4),
            "chi2_p_value": round(r["chi2_p"], 4),
        })
    pd.DataFrame(rows).to_csv(RESULTS / "eigen_steady_state.csv", index=False)

    rows = []
    for r in res3:
        rows.append({
            "ticker": r["ticker"],
            "n_test": r["n_test"],
            "markov": round(r["acc_markov"], 4),
            "persistence": round(r["acc_persist"], 4),
            "majority": round(r["acc_majority"], 4),
            "majority_state": r["majority_state"],
            "random": round(r["acc_random"], 4),
            "brier_markov": round(r["brier_markov"], 4),
            "brier_base_rate": round(r["brier_base"], 4),
            **{f"acc_{n}d": round(r["n_step"][n], 4) for n in HORIZONS},
        })
    pd.DataFrame(rows).to_csv(RESULTS / "accuracy_3state.csv", index=False)

    rows = []
    for r3, r5 in zip(res3, res5):
        rows.append({
            "ticker": r3["ticker"],
            "acc_3state": round(r3["acc_markov"], 4),
            "random_3state": round(1 / 3, 4),
            "acc_5state": round(r5["acc_markov"], 4),
            "random_5state": round(1 / 5, 4),
            "majority_5state": round(r5["acc_majority"], 4),
            "|lambda_2|_5state": round(r5["lam2"], 4),
            "chi2_p_5state": round(r5["chi2_p"], 4),
        })
    pd.DataFrame(rows).to_csv(RESULTS / "compare_3_vs_5_state.csv", index=False)


def write_paper_tables(res3, res5):
    """LaTeX rows for Tables I-III, rounded once from the raw values."""
    def eig(z):
        if abs(z.imag) < 1e-12:
            return f"${z.real:.4f}$"
        return f"${z.real:.4f}{z.imag:+.4f}i$"

    out = ["% Table I"]
    for r in res3:
        e = r["eigvals"]
        out.append(f"{r['ticker']:<5} & 1 & {eig(e[1])} & {eig(e[2])} & {r['lam2']:.3f} & {r['steps']} & "
                   f"{r['pi'][0]:.3f} & {r['pi'][1]:.3f} & {r['pi'][2]:.3f} & {r['chi2_p']:.3f} \\\\")

    out.append("% Table II")
    for r in res3:
        out.append(f"{r['ticker']:<5} & {r['acc_markov']*100:.1f} & {r['acc_persist']*100:.1f} & {r['acc_majority']*100:.1f} & "
                   f"{r['brier_markov']:.3f} & {r['brier_base']:.3f} \\\\")
    mean = lambda key: np.mean([r[key] for r in res3])
    out.append(f"Mean  & {mean('acc_markov')*100:.1f} & {mean('acc_persist')*100:.1f} & {mean('acc_majority')*100:.1f} & "
               f"{mean('brier_markov'):.3f} & {mean('brier_base'):.3f} \\\\")

    out.append("% Table III")
    for r3, r5 in zip(res3, res5):
        out.append(f"{r3['ticker']:<5} & {r3['acc_markov']*100:.1f} & {r5['acc_markov']*100:.1f} & "
                   f"{r5['acc_majority']*100:.1f} & {r5['lam2']:.3f} & {r5['chi2_p']:.3f} \\\\")
    out.append(f"Mean  & {np.mean([r['acc_markov'] for r in res3])*100:.1f} & {np.mean([r['acc_markov'] for r in res5])*100:.1f} & "
               f"{np.mean([r['acc_majority'] for r in res5])*100:.1f} & -- & -- \\\\")

    out.append("% other numbers used in the text")
    for r in res3:
        diff = r["pred"] != r["majority"]
        out.append(f"% {r['ticker']}: train std {r['train_std']*100:.2f}%, "
                   f"days where Markov != majority: {diff.sum()}, Markov right {np.sum(r['pred'][diff] == r['next'][diff])}, "
                   f"majority right {np.sum(r['next'][diff] == r['majority'])}, "
                   f"test freq D/F/U {np.round(r['test_freq'], 3)}, train freq {np.round(r['train_freq'], 3)}, "
                   f"acc 5d {r['n_step'][5]*100:.1f} 10d {r['n_step'][10]*100:.1f}")
    (RESULTS / "paper_tables.txt").write_text("\n".join(out) + "\n")


def write_extra_checks(df, res3, res5):
    """Supporting numbers quoted in the discussion section."""
    rng = np.random.default_rng(0)
    lines = []

    # |lambda_2| of shuffled training sequences: what estimation noise alone gives
    for label, res, thr in (("3 states", res3, THRESH_3), ("5 states", res5, THRESH_5)):
        meds = []
        for r in res:
            p = df[r["ticker"]].to_numpy()
            train, *_ = split_states(df["date"].to_numpy(), p, thr)
            k = len(thr) + 1
            null = [np.sort(np.abs(np.linalg.eigvals(mk.transition_matrix(rng.permutation(train), k)[0])))[-2]
                    for _ in range(300)]
            meds.append(np.median(null))
            lines.append(f"{label} {r['ticker']}: |lambda_2| = {r['lam2']:.3f}, shuffled median = {np.median(null):.3f}")
        lines.append(f"{label}: mean shuffled median = {np.mean(meds):.3f}")

    # standard error of an accuracy near the observed level
    n = res3[0]["n_test"]
    acc = np.mean([r["acc_markov"] for r in res3])
    lines.append(f"standard error of accuracy (n={n}, p={acc:.3f}): {np.sqrt(acc * (1 - acc) / n) * 100:.1f} points")

    # exact McNemar test, Markov vs majority, on days where they disagree
    for r in res3:
        diff = r["pred"] != r["majority"]
        b = int(np.sum(r["pred"][diff] == r["next"][diff]))
        c = int(np.sum(r["next"][diff] == r["majority"]))
        if b + c:
            lines.append(f"McNemar {r['ticker']}: Markov right {b}, majority right {c}, p = {binomtest(c, b + c, 0.5).pvalue:.3f}")

    # price change over the training period and during 2022
    for tkr in TICKERS:
        s = df.set_index("date")[tkr]
        train = s[s.index < pd.Timestamp(TEST_START)]
        end21 = s[s.index.year == 2021].iloc[-1]
        end22 = s[s.index.year == 2022].iloc[-1]
        lines.append(f"{tkr}: 2021-2025 change {(train.iloc[-1] / train.iloc[0] - 1) * 100:+.0f}%, "
                     f"2022 change {(end22 / end21 - 1) * 100:+.0f}%")

    (RESULTS / "extra_checks.txt").write_text("\n".join(lines) + "\n")


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_heatmaps(res3):
    from matplotlib.colors import LinearSegmentedColormap

    blues = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    short = ["D", "F", "U"]

    for ax, r in zip(axes.flat, res3):
        P = r["P"]
        im = ax.imshow(P, cmap=blues, vmin=0, vmax=0.6)
        for i in range(3):
            for j in range(3):
                color = "white" if P[i, j] > 0.38 else INK
                ax.text(j, i, f"{P[i, j]:.3f}", ha="center", va="center", fontsize=9, color=color)
        ax.set_title(r["ticker"], fontsize=11, color=INK)
        ax.set_xticks(range(3), short)
        ax.set_yticks(range(3), short)
        ax.tick_params(length=0, labelcolor=INK_2)
        for s in ax.spines.values():
            s.set_visible(False)

    last = axes.flat[-1]
    last.axis("off")
    cax = last.inset_axes([0.78, 0.1, 0.07, 0.8])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("P(tomorrow | today)", color=INK)
    cbar.outline.set_visible(False)
    last.text(0.0, 0.5, "rows: today\ncolumns: tomorrow\n\nD = Down\nF = Flat\nU = Up",
              transform=last.transAxes, va="center", fontsize=10, color=INK_2)

    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_transition_matrices.png", dpi=300)
    plt.close(fig)


def plot_convergence(res3):
    # show the stock that keeps its memory the longest (largest |lambda_2|)
    r = max(res3, key=lambda x: x["lam2"])
    ns = np.arange(0, 7)
    fig, ax = plt.subplots(figsize=(6, 3.6))

    for i, (name, color) in enumerate(zip(mk.STATES_3, [RED, GRAY, BLUE])):
        probs = []
        for n in ns:
            Pn = np.eye(3) if n == 0 else mk.matrix_power_diag(r["eigvals"], r["Q"], r["Q_inv"], n)
            probs.append(Pn[i, 2])
        ax.plot(ns, probs, color=color, linewidth=2, marker="o", markersize=5, label=f"today = {name}")

    ax.axhline(r["pi"][2], color=INK_2, linewidth=1, linestyle="--")
    ax.text(ns[-1], r["pi"][2] + 0.03, f"steady state = {r['pi'][2]:.3f}", ha="right", fontsize=9, color=INK_2)
    ax.set_xlabel("Days ahead (n)", color=INK)
    ax.set_ylabel("P(Up after n days)", color=INK)
    ax.set_title(f"{r['ticker']}: convergence of $P^n$ (|$\\lambda_2$| = {r['lam2']:.3f})", fontsize=11, color=INK)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(ns)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_convergence.png", dpi=300)
    plt.close(fig)


def plot_steady_state(res3):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(res3))[::-1]
    left = np.zeros(len(res3))

    for k, (name, color) in enumerate(zip(mk.STATES_3, [RED, "#c8c8c8", BLUE])):
        vals = np.array([r["pi"][k] for r in res3])
        ax.barh(y, vals, left=left, color=color, edgecolor="white", linewidth=2, height=0.62, label=name)
        for yi, l, v in zip(y, left, vals):
            ax.text(l + v / 2, yi, f"{v * 100:.1f}%", ha="center", va="center", fontsize=9,
                    color="white" if name != "Flat" else INK)
        left += vals

    ax.set_yticks(y, [r["ticker"] for r in res3])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Long-run share of trading days", color=INK)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK, left=False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_steady_state.png", dpi=300)
    plt.close(fig)


def plot_accuracy(res3):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(res3))
    w = 0.26
    series = [
        ("Markov chain", "acc_markov", BLUE),
        ("Persistence (tomorrow = today)", "acc_persist", ORANGE),
        ("Majority state", "acc_majority", AQUA),
    ]
    for k, (label, key, color) in enumerate(series):
        vals = [r[key] for r in res3]
        ax.bar(x + (k - 1) * w, vals, width=w - 0.02, color=color, label=label)

    for xi, r in zip(x, res3):
        ax.text(xi - w, r["acc_markov"] + 0.012, f"{r['acc_markov'] * 100:.0f}", ha="center", fontsize=8,
                color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))

    ax.axhline(1 / 3, color=INK_2, linewidth=1, linestyle="--", label="Random guess (33.3%)", zorder=1)
    ax.set_xticks(x, [r["ticker"] for r in res3])
    ax.set_ylim(0, 0.6)
    ax.set_yticks(np.arange(0, 0.61, 0.1), [f"{v:.0f}%" for v in np.arange(0, 61, 10)])
    ax.set_ylabel("Next-day accuracy, 2026", color=INK)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_accuracy.png", dpi=300)
    plt.close(fig)


def main():
    df = pd.read_csv(DATA_FILE, parse_dates=["date"])
    dates = df["date"].to_numpy()

    res3 = [analyse(t, dates, df[t].to_numpy(), THRESH_3, mk.STATES_3) for t in TICKERS]
    res5 = [analyse(t, dates, df[t].to_numpy(), THRESH_5, mk.STATES_5) for t in TICKERS]

    write_tables(res3, res5)
    write_paper_tables(res3, res5)
    write_extra_checks(df, res3, res5)
    FIGURES.mkdir(exist_ok=True)
    plot_heatmaps(res3)
    plot_convergence(res3)
    plot_steady_state(res3)
    plot_accuracy(res3)

    print(f"data: {df['date'].min().date()} to {df['date'].max().date()}, {len(df)} trading days\n")
    print(f"{'ticker':<7}{'markov':>8}{'persist':>9}{'major':>8}{'|l2|':>8}{'pi_up':>8}{'chi2 p':>9}")
    for r in res3:
        print(f"{r['ticker']:<7}{r['acc_markov']:>8.3f}{r['acc_persist']:>9.3f}{r['acc_majority']:>8.3f}"
              f"{r['lam2']:>8.3f}{r['pi'][2]:>8.3f}{r['chi2_p']:>9.3f}")
    print(f"\nmean markov accuracy (3 states): {np.mean([r['acc_markov'] for r in res3]):.3f}")
    print(f"mean markov accuracy (5 states): {np.mean([r['acc_markov'] for r in res5]):.3f}")
    print(f"\ntables in {RESULTS.name}/, figures in {FIGURES.name}/")


if __name__ == "__main__":
    main()
