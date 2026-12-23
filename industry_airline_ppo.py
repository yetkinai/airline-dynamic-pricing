# pip install stable-baselines3 gymnasium numpy matplotlib

import time
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback


class ProgressCallback(BaseCallback):
    def __init__(self, check_freq=15000):
        super().__init__()
        self.check_freq = check_freq
        self.start_time = time.time()

    def _on_step(self):
        if self.n_calls % self.check_freq == 0:
            elapsed = time.time() - self.start_time
            print(f"Progress: {self.n_calls:,} / 90,000 steps trained ({elapsed:.1f}s elapsed)...")
        return True


class IndustryAirlineEnv(gym.Env):
    def __init__(self, physical_seats=50, max_overbook=54, total_days=30):
        super().__init__()
        self.physical_seats = physical_seats
        self.max_overbook = max_overbook
        self.total_days = total_days
        self.min_price = 50.0
        self.max_price = 200.0
        self.no_show_rate = 0.08
        self.bump_penalty = 250.0
        self.holiday_days = {8, 9, 10, 23, 24, 25}

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
        self.reset()

    def _get_obs(self):
        day_number = self.total_days - self.days_left
        is_weekend = 1.0 if (day_number % 7) in [5, 6] else 0.0
        is_holiday = 1.0 if day_number in self.holiday_days else 0.0
        return np.array([
            self.days_left / self.total_days,
            self.tickets_remaining / self.max_overbook,
            is_weekend,
            is_holiday
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.days_left = self.total_days
        self.tickets_remaining = self.max_overbook
        self.sold_prices = []
        return self._get_obs(), {}

    def step(self, action):
        raw_action = float(np.clip(action[0], -1.0, 1.0))
        price = self.min_price + ((raw_action + 1.0) / 2.0) * (self.max_price - self.min_price)

        _, _, is_weekend, is_holiday = self._get_obs()
        days_passed = self.total_days - self.days_left

        base_visitors = 3.2 + (days_passed * 0.08) + (1.5 * is_weekend) + (2.5 * is_holiday)
        num_visitors = np.random.poisson(base_visitors)

        tickets_sold = 0
        if num_visitors > 0 and self.tickets_remaining > 0:
            is_business = np.random.rand(num_visitors) < (0.30 + 0.01 * days_passed)
            wtps = np.where(
                is_business,
                np.random.normal(175.0, 22.0, size=num_visitors),
                np.random.normal(90.0, 20.0, size=num_visitors)
            )
            wtps += (15.0 * is_weekend) + (25.0 * is_holiday)
            buyers = int(np.sum(price <= wtps))
            tickets_sold = min(self.tickets_remaining, buyers)
            if tickets_sold > 0:
                self.sold_prices.extend([price] * tickets_sold)

        daily_revenue = tickets_sold * price
        self.tickets_remaining -= tickets_sold
        self.days_left -= 1

        gate_adjustment = 0.0
        terminated = (self.days_left == 0) or (self.tickets_remaining == 0)
        if terminated and len(self.sold_prices) > 0:
            prices_arr = np.array(self.sold_prices)
            no_shows = np.random.rand(len(prices_arr)) < self.no_show_rate
            gate_adjustment -= float(np.sum(0.5 * prices_arr[no_shows]))
            show_ups = int(np.sum(~no_shows))
            if show_ups > self.physical_seats:
                gate_adjustment -= (show_ups - self.physical_seats) * self.bump_penalty

        net_cash = daily_revenue + gate_adjustment
        return self._get_obs(), net_cash / 1000.0, terminated, False, {"net_cash": net_cash}


def evaluate(env, model, mode="ppo", trials=300):
    revs, tickets_list = [], []
    for _ in range(trials):
        obs, _ = env.reset()
        total_rev, done = 0.0, False
        while not done:
            if mode == "fixed":
                act = np.array([-1.0 / 3.0], dtype=np.float32)
            elif mode == "random":
                act = env.action_space.sample()
            else:
                act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            total_rev += info["net_cash"]
            done = term or trunc
        revs.append(total_rev)
        tickets_list.append(len(env.sold_prices))
    return np.mean(revs), np.std(revs), np.mean(tickets_list)


def get_surface(model, wknd, hol):
    surf = np.zeros((54, 30))
    for d in range(1, 31):
        for s in range(1, 55):
            obs = np.array([d / 30.0, s / 54.0, float(wknd), float(hol)], dtype=np.float32)
            act, _ = model.predict(obs, deterministic=True)
            surf[s - 1, d - 1] = 50.0 + ((float(np.clip(act[0], -1.0, 1.0)) + 1.0) / 2.0) * 150.0
    return surf


if __name__ == "__main__":
    print("Starting training...")
    env = IndustryAirlineEnv()
    model = PPO("MlpPolicy", env, learning_rate=0.0005, n_steps=1024, batch_size=64, verbose=0)
    model.learn(total_timesteps=90_000, callback=ProgressCallback(check_freq=15000))
    print("Training finished! Evaluating strategies...\n")

    rand_m, rand_s, rand_t = evaluate(env, model, "random")
    fixed_m, fixed_s, fixed_t = evaluate(env, model, "fixed")
    ppo_m, ppo_s, ppo_t = evaluate(env, model, "ppo")

    print("=== 300-FLIGHT SCIENTIFIC EVALUATION ===")
    print(f"1. Random Pricing : ${rand_m:,.0f} | Avg Tickets Sold: {rand_t:.1f}/50")
    print(f"2. Fixed $100.00  : ${fixed_m:,.0f} | Avg Tickets Sold: {fixed_t:.1f}/50")
    print(f"3. PPO Agent      : ${ppo_m:,.0f} | Avg Tickets Sold: {ppo_t:.1f}/50 (Smart Overbooking!)")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    bars = axes[0].bar(
        ["Random", "Fixed $100", "PPO Agent\n(Overbooking)"],
        [rand_m, fixed_m, ppo_m],
        yerr=[rand_s, fixed_s, ppo_s],
        capsize=6,
        color=["#95a5a6", "#f39c12", "#2563eb"],
        edgecolor="black",
    )
    axes[0].set_title("1. Net Revenue After Refunds & Penalties")
    axes[0].set_ylabel("Mean Net Revenue ($)")
    for bar, m in zip(bars, [rand_m, fixed_m, ppo_m]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, m + 150, f"${m:,.0f}", ha="center", fontweight="bold")

    axes[1].imshow(get_surface(model, 0, 0), origin="lower", aspect="auto", cmap="viridis", vmin=50, vmax=200)
    axes[1].set_title("2. Regular Weekday Price Surface")
    axes[1].set_xlabel("Days Left")
    axes[1].set_ylabel("Tickets Remaining (of 54)")

    im2 = axes[2].imshow(get_surface(model, 0, 1), origin="lower", aspect="auto", cmap="viridis", vmin=50, vmax=200)
    axes[2].set_title("3. Official Holiday Price Surface")
    axes[2].set_xlabel("Days Left")
    plt.colorbar(im2, ax=axes[2], label="Ticket Price ($)")
    plt.tight_layout()
    plt.savefig("results_industry_ppo.png", dpi=150)
    plt.show()
