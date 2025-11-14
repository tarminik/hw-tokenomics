import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from model import (
    Scenario,
    simulate_network,
    early_cohort_share,
    validator_share_from_reputation,
    collateral_per_unit_series,
    eip1559_price_series,
    monthly_steps,
    snapshot_reward_per_gpt_at_years,
    EPOCHS_PER_YEAR,
)


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def plot_reward_per_gpt(scenarios, horizon_years=10, outdir="figs"):
    ensure_dir(outdir)
    plt.figure(figsize=(9, 5))
    for sc in scenarios:
        sim = simulate_network(sc, years_horizon=horizon_years)
        plt.plot(sim["years"], sim["reward_per_gpt"], label=sc.name)
    plt.yscale("log")
    plt.xlabel("Годы с генезиса")
    plt.ylabel("GNK за 1 GPT мощности (лог. масштаб)")
    plt.title("Эмиссия на единицу мощности для 3×3 сценариев роста\n(совпадающие линии: одинаковая сумма g_N + g_G)")
    plt.legend(ncol=3, fontsize=8)
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "reward_per_gpt.png"), dpi=200)
    plt.close()


def plot_early_cohort_share(scenarios, horizon_years=10, outdir="figs"):
    ensure_dir(outdir)
    shares = []
    for sc in scenarios:
        share, _ = early_cohort_share(sc, horizon_years=horizon_years)
        shares.append({"scenario": sc.name, "share": share})
    df = pd.DataFrame(shares)
    plt.figure(figsize=(8, 4))
    sns.barplot(df, x="scenario", y="share", color="#4C72B0")
    plt.ylabel("Доля вознаграждений ранней когорты")
    plt.xlabel("Сценарий (рост майнеров × рост GPT/майнер)")
    plt.title("Концентрация GNK у ранних (ушли через 6 мес.)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "early_cohort_share.png"), dpi=200)
    plt.close()


def plot_validator_vs_reputation(outdir="figs"):
    ensure_dir(outdir)
    days = np.linspace(0, 30, 61)
    shares = [validator_share_from_reputation(d) for d in days]

    plt.figure(figsize=(7, 4))
    plt.plot(days, shares, lw=2)
    plt.xlabel("Средние Reputation Days")
    plt.ylabel("Доля вознаграждений валидаторам")
    plt.title("Валидационная доля как функция репутации")
    plt.grid(True, ls="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "validators_vs_reputation.png"), dpi=200)
    plt.close()


def plot_collateral_series(scenarios, horizon_years=10, outdir="figs"):
    ensure_dir(outdir)
    plt.figure(figsize=(9, 5))
    for sc in scenarios:
        sim = simulate_network(sc, years_horizon=horizon_years)
        cpu = collateral_per_unit_series(sim["miners"])
        plt.plot(sim["years"], cpu, label=sc.name)
    plt.xlabel("Годы с генезиса")
    plt.ylabel("Collateral per Weight Unit, GNK")
    plt.title("Динамика коллатерала на единицу влияния (риск концентрации)")
    plt.legend(ncol=3, fontsize=8)
    plt.grid(True, ls="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "collateral_per_unit.png"), dpi=200)
    plt.close()

def plot_reward_heatmap(horizon_years=10, outdir="figs"):
    ensure_dir(outdir)
    mg_list = [0.5, 1.0, 2.0]
    gg_list = [0.5, 1.0, 2.0]
    data = np.zeros((len(mg_list), len(gg_list)))

    for i, mg in enumerate(mg_list):
        for j, gg in enumerate(gg_list):
            sc = Scenario(name=f"{int(mg*100)}%×{int(gg*100)}%", miners_growth_y=mg, gpt_growth_y=gg)
            sim = simulate_network(sc, years_horizon=horizon_years)
            data[i, j] = sim["reward_per_gpt"][-1]  # value at the horizon

    # Use log10 to highlight differences
    with np.errstate(divide="ignore"):
        log_data = np.log10(data)

    plt.figure(figsize=(6, 4.5))
    ax = sns.heatmap(
        log_data,
        annot=True,
        fmt=".1f",
        cmap="viridis",
        xticklabels=[f"{int(x*100)}%" for x in gg_list],
        yticklabels=[f"{int(x*100)}%" for x in mg_list],
        cbar_kws={"label": "log10(GNK за 1 GPT) на горизонте 10 лет"},
    )
    ax.set_xlabel("Рост GPT/майнер (в год)")
    ax.set_ylabel("Рост майнеров (в год)")
    ax.set_title("Эмиссия на единицу мощности: матрица 3×3 (значения лог10)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "reward_per_gpt_heatmap.png"), dpi=200)
    plt.close()


def plot_eip1559(outdir="figs"):
    ensure_dir(outdir)
    blocks = 1200
    # three regimes: under, near, over target utilization
    u_under = np.clip(0.25 + 0.05 * np.random.randn(blocks), 0.0, 1.0)
    u_target = np.clip(0.50 + 0.05 * np.random.randn(blocks), 0.0, 1.0)
    u_over = np.clip(0.80 + 0.05 * np.random.randn(blocks), 0.0, 1.0)

    p_under = eip1559_price_series(u_under, target=0.5, alpha=0.05, max_step=0.02, price0=1.0)
    p_target = eip1559_price_series(u_target, target=0.5, alpha=0.05, max_step=0.02, price0=1.0)
    p_over = eip1559_price_series(u_over, target=0.5, alpha=0.05, max_step=0.02, price0=1.0)

    plt.figure(figsize=(9, 5))
    plt.plot(p_under, label="Недозагрузка (~25%)")
    plt.plot(p_target, label="Норма (~50%)")
    plt.plot(p_over, label="Перегрузка (~80%)")
    plt.xlabel("Блок")
    plt.ylabel("Базовая цена за токен (условные единицы, лог шкала)")
    plt.yscale("log")
    plt.title("Динамика цены (EIP-1559-подобная) при разных нагрузках")
    plt.legend()
    plt.grid(True, ls="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "eip1559_price.png"), dpi=200)
    plt.close()


def write_snapshot_table(scenarios, years_points=(4, 12, 48), horizon_years=50, outdir="figs"):
    """Produce a CSV with reward_per_gpt snapshots at requested years."""
    ensure_dir(outdir)
    rows = []
    for sc in scenarios:
        sim = simulate_network(sc, years_horizon=horizon_years)
        snap = snapshot_reward_per_gpt_at_years(sim, list(years_points))
        row = {"scenario": sc.name}
        row.update({f"year_{y}": v for y, v in snap.items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "reward_per_gpt_snapshots.csv"), index=False)
    return df


def main():
    scenarios = []
    for mg in (0.5, 1.0, 2.0):
        for gg in (0.5, 1.0, 2.0):
            scenarios.append(Scenario(name=f"{int(mg*100)}%×{int(gg*100)}%", miners_growth_y=mg, gpt_growth_y=gg))

    plot_reward_per_gpt(scenarios, horizon_years=10, outdir="figs")
    plot_reward_heatmap(horizon_years=10, outdir="figs")
    plot_early_cohort_share(scenarios, horizon_years=10, outdir="figs")
    plot_validator_vs_reputation(outdir="figs")
    plot_collateral_series(scenarios, horizon_years=10, outdir="figs")
    plot_eip1559(outdir="figs")
    write_snapshot_table(scenarios, years_points=(4, 12, 48), horizon_years=50, outdir="figs")

    print("Graphs and tables saved under ./figs")


if __name__ == "__main__":
    main()


