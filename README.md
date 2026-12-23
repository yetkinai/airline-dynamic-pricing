# Industry-Grade Airline Dynamic Pricing with Actor-Critic PPO

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

A Deep Reinforcement Learning project modeling the three core pillars of commercial airline Revenue Management Systems (RMS): **Individual Customer Willingness-to-Pay (WTP)**, **Official Holiday Demand Surges**, and **Smart Overbooking with Passenger Cancellations**.

![Net Revenue Comparison and Price Surfaces](results_industry_ppo.png)

## Overview
Commercial airlines sell perishable seats (`$0` value after takeoff) under uncertain customer arrivals and last-minute cancellations. Using **Proximal Policy Optimization (PPO)** inside a custom **Gymnasium** environment, our AI agent learns to set continuous dollar-and-cent ticket prices (`$50.00` to `$200.00`) over a 30-day booking window without any hard-coded pricing rules.

## Core Airline RMS Mechanics
* **4D Normalized Observation State:** `[days_left, tickets_remaining, is_weekend, is_holiday]`
* **Continuous Action Space:** Exact ticket prices between `$50.00` and `$200.00` (`Box[-1, 1]`)
* **Microeconomic Customer WTP:** 70% price-elastic Leisure travelers (`~$90` budget) vs. 30% price-inelastic Business travelers (`~$175` budget), boosted by `+$15` on weekends and `+$25` on official holidays.
* **Overbooking & Gate Risk (Spoilage vs. Spill):** Allows selling up to `54` tickets for `50` physical seats to offset an `8%` passenger no-show rate (which receives a `50%` refund), penalized by a `$250` denied-boarding fee per bumped passenger at takeoff.

## Scientific Evaluation (300 Test Flights)
| Pricing Strategy | Mean Net Revenue | Avg Tickets Sold (50 Physical Seats) |
| :--- | :--- | :--- |
| **Random Continuous Pricing** | `~$4,100` | `~43.0 / 50` |
| **Fixed `$100.00` Baseline** | `~$4,750` | `~50.0 / 50` (loses revenue to 8% no-shows) |
| **Industry PPO Agent (Ours)** | **`~$6,500+` (+37%)** | **`~52.5 / 50` (smart overbooking)** |

## Theoretical Foundations
* **Markov Decision Process (MDP) & Bellman Dynamic Programming:** Links daily ticket sales across a 30-day countdown to future seat scarcity and terminal gate penalties (`gamma = 0.99`).
* **Operant Conditioning:** Reinforces pricing policies through net cash rewards and gate bump penalties.
* **Airline Yield Management & Newsvendor Risk Theory:** Balances *Spoilage* (empty seats) against *Spill* ($250 gate compensation).
* **Actor-Critic Policy Gradients (PPO):** Stabilizes continuous pricing optimization via clipped policy updates.

## How to Run (Zero Setup)
1. Open [Google Colab](https://colab.research.google.com/) and create a new notebook.
2. Copy the code from `industry_airline_ppo.py` into a code cell and press `Shift + Enter`.
3. Only `stable-baselines3`, `gymnasium`, `numpy`, and `matplotlib` are required (~20 seconds runtime on free CPU).
