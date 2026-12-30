# LunarLander-v3 reward shaping experiments

## Specification and status

This project is prepared from Hari's Google Doc *Training an AI to land a rocket with reward shaping: how it works and how to build it*.

The target repository is `AniruddhAlexanderKumar/personalproject`, initially empty. The document does not assign numeric thresholds for upright/slow or the small step fee. The project uses the explicitly approved values: a fee of 0.05 points per frame, absolute angle below 0.10 radians, and magnitude of the original x/y velocity observations below 0.20. Unit-test constants are test fixtures, not experiment settings.

## Environment

Python 3.12.16 was used for the initial run. Use Python 3.10+ with a virtual environment; the exact tested environment is Python 3.12. A CPU-only PyTorch installation avoids a GPU dependency.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install swig
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -c "import gymnasium, stable_baselines3, torch, Box2D; print(gymnasium.__version__, stable_baselines3.__version__, torch.__version__, Box2D.__version__)"
python -m unittest -v test_reward_wrapper
```

The exact installed transitive package versions are recorded in `requirements-lock.txt`. In the tested current Gymnasium version (1.4.0), its Box2D extra supplies Box2D 2.3.10 and pygame-ce 2.5.9, with the normal `pygame` import; the project uses the five-element `step()` and two-element `reset()` APIs. No simulator code has been modified. The native observation space is `(8,)`, the action space is `Discrete(4)`, and the default time limit is 1,000 physics frames. Rendering is headless with `rgb_array` and `RecordVideo` for recordings; use `--human --record 0` for a live local window.

## Reproduce the experiments in order

1. Run the untrained random agent. Use fixed evaluation seeds to compare equivalent starting conditions. `results/random/steps.csv` records the eight observations, action and reward at every frame. The first run also printed initial observations and first-step values for each attempt.

```bash
python baseline.py random --seed 10000 --episodes 10 --record 3 --output results/random
```

2. Train a fresh baseline PPO agent, with the standard `MlpPolicy`, 64 units per hidden layer (two layers) and default PPO hyperparameters. Two independently seeded runs are provided to assess variability. The doc cites one million steps as a training reference; SB3 completes full rollouts, rounding up slightly. All training is CPU only. `progress.csv` records `rollout/ep_rew_mean` and `monitor.csv` records episodes. `model.zip` is generated when training completes.

```bash
python baseline.py train --seed 42 --steps 1000000 --output results/baseline-42
python baseline.py train --seed 43 --steps 1000000 --output results/baseline-43
python baseline.py evaluate --model results/baseline-42/model.zip --seed 10000 --episodes 10 --output results/baseline-42/raw-eval
python baseline.py evaluate --model results/baseline-43/model.zip --seed 10000 --episodes 10 --output results/baseline-43/raw-eval
```

3. Use the approved numeric values consistently across experiments and seeds. The shaped run trains with a Gymnasium wrapper around the unmodified environment. The three formulas, expressed as additions to the built-in reward, are:

- Time: subtract the small fee each frame.
- Flawed: subtract the fee and add 1 every frame in which the rocket is upright and slow (absolute angle below the agreed tolerance and the magnitude of the original x/y velocity observation below the agreed speed tolerance).
- Corrected: subtract the fee and add the change in the very same binary upright/slow score since the preceding observation. Staying in the good state yields zero bonus. Leaving it subtracts the previous gain. The previous score is initialized from the reset observation. This is a minimal, literal interpretation of the change-between-frames fix, not an additional reward term.

Run each command for seeds 42 and 43, using the approved numbers shown below. Each run saves its model and evaluates with and without its training wrapper on the same ten held-out seeds. These settings are explicitly supplied to the CLI rather than silently defaulted. New runs also save intermediate checkpoints every 100,000 environment steps for recovery.

```bash
python experiments.py time --seed 42 --output results/time-42 --time-penalty 0.05
python experiments.py flawed --seed 42 --output results/flawed-42 --time-penalty 0.05 --upright-threshold 0.10 --speed-threshold 0.20 --record 10
python experiments.py corrected --seed 42 --output results/corrected-42 --time-penalty 0.05 --upright-threshold 0.10 --speed-threshold 0.20 --record 10
python plot_results.py
python compare_experiments.py
python verify_results.py
```

For a complete per-seed run from fresh output files, first run the random demonstration and then use `python run_experiment_sequence.py --seed 42` and `python run_experiment_sequence.py --seed 43`. Each independent seed follows baseline, fee, flawed, corrected; the two seeds may run concurrently.

Inspect the flawed recordings and corresponding frame data to verify whether hovering occurs rather than assuming that a high shaped score signifies success. The comparison criterion is **mean raw reward ≥ 200 over at least ten attempts**, never the shaped training reward. A failed run must remain identified as such.

## Initial measured result

The random agent was evaluated on ten attempts (seeds 10000–10009), with a mean raw reward of -192.5323 and mean episode length of 95.3 frames. Every attempt ended with a -100 terminal reward; three actual clips are available.

Status of later experiments is deliberately not asserted until the runs finish. Logs without a completed model and evaluation are preliminary results, not solved agents.
