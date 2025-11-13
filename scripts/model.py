import math
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------------------
# Core economic/consensus parameters (from tokenomics/whitepaper with pragmatic defaults)
# --------------------------------------------------------------------------------------

# Epoch parameters
EPOCHS_PER_YEAR: int = 365  # daily epochs to match ~4-year halving (1460 epochs)
INITIAL_EPOCH_REWARD: float = 323_000.0  # GNK per epoch at genesis
EPOCH_DECAY_RATE: float = -0.000475  # per epoch (exp decay => ~halving every 1460 epochs)

# Validation/reputation parameters (Appendix D inspired)
REPUTATION_MIN_VALIDATION: float = 0.01  # minimum validation frequency for high-rep executors
REPUTATION_LINEAR_DAYS: int = 30  # days/epochs to reach min validation frequency

# Collateral baseline (Section 2.4/2.5)
BASE_COLLATERAL_PER_UNIT: float = 0.0625  # GNK per weight unit (per valid nonce proxy)


@dataclass
class Scenario:
    """Network growth scenario: number of miners and compute per miner growth (per year)."""
    name: str
    miners_growth_y: float  # e.g., 0.5, 1.0, 2.0 for 50%/100%/200%
    gpt_growth_y: float     # growth of compute per miner (per year)


def epoch_reward(epoch_idx: int) -> float:
    """Reward minted at given epoch index (exp decay).
    Uses continuous exponential decay to approximate halving every ~1460 epochs.
    """
    return float(INITIAL_EPOCH_REWARD * math.exp(EPOCH_DECAY_RATE * epoch_idx))


def simulate_supply(epochs: int) -> np.ndarray:
    """Return array of length epochs with per-epoch rewards."""
    return np.fromiter((epoch_reward(i) for i in range(epochs)), dtype=float, count=epochs)


def monthly_steps(years: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate arrays of monthly epoch indices and corresponding years."""
    months = years * 12
    # equidistant in epoch space (approximate): monthly step = EPOCHS_PER_YEAR/12
    ep_idx = np.round(np.linspace(0, years * EPOCHS_PER_YEAR, months + 1)).astype(int)
    yrs = ep_idx / EPOCHS_PER_YEAR
    return ep_idx, yrs


def growth_path(initial: float, rate_y: float, years: np.ndarray) -> np.ndarray:
    """Exponential growth path at annual rate 'rate_y' (compounded continuously).
    value(t_years) = initial * exp(rate_y * t)
    """
    return initial * np.exp(rate_y * years)


def simulate_network(
    scenario: Scenario,
    years_horizon: int = 10,
    miners_initial: int = 1000,
    gpt_per_miner_initial: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Simulate network emission and per-compute rewards under a scenario.

    - miners grow at rate miners_growth_y
    - per-miner compute ('gpt') grows at rate gpt_growth_y
    - total compute = miners * gpt
    - reward per GPT = epoch_reward / total_compute
    """
    ep_idx, years = monthly_steps(years_horizon)
    # Monthly samples of reward using nearest epoch
    reward_per_epoch = np.fromiter((epoch_reward(int(i)) for i in ep_idx), dtype=float)
    miners = np.maximum(1.0, growth_path(miners_initial, scenario.miners_growth_y, years))
    gpt = growth_path(gpt_per_miner_initial, scenario.gpt_growth_y, years)
    total_compute = miners * gpt
    reward_per_gpt = reward_per_epoch / total_compute
    out = {
        "epoch_idx": ep_idx,
        "years": years,
        "reward_per_epoch": reward_per_epoch,
        "miners": miners,
        "gpt_per_miner": gpt,
        "total_compute": total_compute,
        "reward_per_gpt": reward_per_gpt,
    }
    return out


def early_cohort_share(
    scenario: Scenario,
    miners_initial: int = 1000,
    gpt_per_miner_initial: float = 1.0,
    early_months: int = 6,
    horizon_years: int = 10,
) -> Tuple[float, pd.DataFrame]:
    """Share of GNK earned by the initial miners (N0) who leave after `early_months`.
    They receive rewards only while active; their monthly share equals their compute share:
      share_m = (N0 * G_m) / (N_total_m * G_m) = N0 / N_total_m
    where N_total_m follows the scenario growth. G cancels out if growth is uniform across cohorts.
    """
    months_total = horizon_years * 12
    months = np.arange(months_total)
    years = months / 12.0

    # Monthly reward sample using epoch_reward at closest epoch index
    ep_idx = np.round(years * EPOCHS_PER_YEAR).astype(int)
    monthly_reward = np.fromiter((epoch_reward(int(i)) for i in ep_idx), dtype=float)

    # Total miners path; initial cohort size is fixed at miners_initial for first `early_months`
    miners_total = growth_path(miners_initial, scenario.miners_growth_y, years)
    early_active_mask = months < early_months

    # Early cohort compute share each month
    with np.errstate(divide="ignore", invalid="ignore"):
        early_share = np.where(early_active_mask, np.minimum(1.0, miners_initial / np.maximum(miners_total, 1e-12)), 0.0)
    monthly_early_reward = monthly_reward * early_share

    df = pd.DataFrame({
        "month": months,
        "years": years,
        "reward": monthly_reward,
        "miners_total": miners_total,
        "early_share": early_share,
        "early_reward": monthly_early_reward,
        "early_active": early_active_mask.astype(int),
    })
    total_share = float(monthly_early_reward.sum() / monthly_reward.sum()) if monthly_reward.sum() > 0 else 0.0
    return total_share, df


def validator_share_from_reputation(avg_rep_days: float) -> float:
    """Expected fraction of rewards going to validators given average reputation days.
    Linear schedule from 1.0 (day 0) down to REPUTATION_MIN_VALIDATION by REPUTATION_LINEAR_DAYS.
    Executor shares 50% of validated task's reward with validators.
    Expected validator cut ~= validation_freq * 0.5
    """
    d = max(0.0, min(avg_rep_days, float(REPUTATION_LINEAR_DAYS)))
    vfreq = 1.0 - (1.0 - REPUTATION_MIN_VALIDATION) * (d / float(REPUTATION_LINEAR_DAYS))
    return 0.5 * vfreq


def collateral_per_unit_series(
    miners: np.ndarray,
    inequality_factor_start: float = 2.0,
    inequality_factor_end: float = 1.2,
) -> np.ndarray:
    """Heuristic dynamic collateral per weight unit based on concentration risk.
    Uses HHI proxy:
       HHI_equal = 1/N
       HHI = phi(t) * HHI_equal, where phi decays from start to end as network matures.
    Collateral scales with normalized HHI: CPU = base * (1 + k * (HHI / HHI_ref - 1))
    where HHI_ref is balanced market at N_ref=10_000.
    """
    months = miners.shape[0]
    phi = np.linspace(inequality_factor_start, inequality_factor_end, months)
    hhi_equal = np.where(miners > 0, 1.0 / miners, 1.0)
    hhi = phi * hhi_equal
    hhi_ref = 1.0 / 10_000.0
    k = 1.5
    cpu = BASE_COLLATERAL_PER_UNIT * (1.0 + k * (hhi / hhi_ref - 1.0))
    return np.maximum(0.25 * BASE_COLLATERAL_PER_UNIT, np.minimum(4.0 * BASE_COLLATERAL_PER_UNIT, cpu))


def eip1559_price_series(
    utilization: np.ndarray,
    target: float = 0.5,
    alpha: float = 0.05,
    max_step: float = 0.02,
    price0: float = 1.0,
) -> np.ndarray:
    """Per-block base price update inspired by EIP-1559.
    price_{t+1} = price_t * (1 + clamp(alpha * (u_t - target), [-max_step, max_step]))
    """
    price = np.zeros_like(utilization, dtype=float)
    price[0] = price0
    for t in range(len(utilization) - 1):
        delta = alpha * (utilization[t] - target)
        delta = max(-max_step, min(max_step, delta))
        price[t + 1] = max(0.01, price[t] * (1.0 + delta))
    return price


def snapshot_reward_per_gpt_at_years(sim: Dict[str, np.ndarray], years_points: List[int]) -> Dict[int, float]:
    """Return reward_per_gpt at specific years (nearest month)."""
    out: Dict[int, float] = {}
    for y in years_points:
        idx = np.abs(sim["years"] - float(y)).argmin()
        out[int(y)] = float(sim["reward_per_gpt"][idx])
    return out



