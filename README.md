# Catan AI

A reinforcement learning agent that learns to play *The Settlers of Catan* from scratch, built in Python with PyTorch on top of a Catan engine I wrote for this project.

The agent uses a graph neural network to read the hex board, picks both *what* to do and *where* to do it through a two-stage policy, and trains with PPO against a curriculum of rule-based opponents. Its best checkpoint wins **22.7% of 1,000 games against three hand-tuned heuristic opponents** (25% would mean it plays as well as they do), and it wins up to **99.5% against random opponents**.

![Board after the setup phase](images/CatanBoard_Setup.png)

## Highlights

- **Game engine from scratch.** Full Catan rules (hex topology, setup snake draft, dice, robber, discards, trading with ports, development cards, longest road, largest army), written as a phase-driven state machine with typed dataclasses and enums.
- **Graph neural network board encoder.** The board is modeled as a graph of 19 tiles and 54 intersections. Two rounds of message passing turn raw tile data into a learned score for every possible building spot.
- **Hierarchical action space with masking.** The policy first picks an action type (build, trade, end turn, …), then a target conditioned on that choice (which intersection, edge, tile or resource). Illegal moves are masked out, so the agent can never pick one.
- **Stable training pipeline.** Behavioural cloning warm start, PPO with clipping, n-step returns, dense reward shaping and an opponent curriculum with a one-way performance gate.
- **Experiment tracking.** Every training run gets its own timestamped directory with its config, git commit, logs and checkpoints, plus a shared index of all runs.
- **Visual tools with no front-end dependencies.** Board rendering is hand-built SVG, and the live viewer is a standard-library HTTP server that streams game frames to the browser with Server-Sent Events.

## Results

| Opponents | Win rate | Notes |
|---|---|---|
| 3 × random agent | 99.5% | Best 800-game evaluation during training |
| 3 × heuristic agent | 26.2% | Best 500-game evaluation during training |
| 3 × heuristic agent | 22.7% | 1,000-game re-evaluation of the same checkpoint; average 6.5 VP, top-two finish in 50% of games |

![Best run training curve](images/best_run_training_curve.svg)

The peak came early in the run, and win rate against heuristic agents drifted down as the curriculum added more of them; [report.md](report.md#best-run-262-against-heuristic-opponents) explains what that taught me.

The GNN mattered most. Trained on the same heuristic-agent demonstrations, it predicted the expert's settlement choice far more accurately than a flat network given the same game state:

| Decision | GNN | Flat MLP |
|---|---|---|
| Action type | 51.7% | 50.8% |
| Settlement / city location | **67.5%** | 6.5% |
| Road location | 11.5% | 1.6% |

## How the project evolved

The project took several redesigns. Each one came from looking at where the previous version got stuck.

**1. Game engine and baseline agents.** I started with the rules engine, a random agent, a rule-based heuristic agent (scores spots by dice probability and resource variety, aims the robber at the leader, trades toward its next build) and a browser replay viewer. Later I added a live viewer and an agent that plays through a local LLM (via Ollama) for comparison.

**2. First RL agent: REINFORCE with a hybrid policy.** The first agent was a small fully connected network trained with REINFORCE and a value baseline. It chose only the action type; hand-written rules chose where to build. A staged curriculum (random opponents first, then heuristic ones) got it to 80–90% against random agents, but against heuristic agents it stayed at 15–20% at best. The early training curve below shows the pattern: decent against random, almost nothing against heuristics.

![Early training curve](images/early_training_curve.png)

**3. Diagnosis: the agent wasn't making the decisions that matter.** Replacing the stages with a smooth difficulty ramp didn't break the plateau. The real limit was the design: in Catan, *where* you build matters more than *what* you build, and that choice was still made by rules the agent couldn't learn from.

**4. Parameterized actions.** I rebuilt the action space so the network chooses both the action type and its target, with separate masked output heads for intersections, edges, tiles, trade resources and robber victims.

**5. Graph neural network.** With a flat feature vector, the network had no way to know that "intersection 12" means something different on every randomized board. Encoding the board as a graph fixed that: placement accuracy on expert demonstrations went from 6.5% to 67.5% (table above).

**6. Making training stable.** REINFORCE kept erasing the behavioural-cloning warm start within a few thousand episodes. Switching to PPO with ratio clipping stopped that. I also fixed a curriculum bug where the gate back to random-only opponents could reopen and strand training for tens of thousands of episodes, added dense reward shaping (VP gained, production gained, building quality, robber placement), and used 20-step bootstrapped returns to reduce variance across games of 500+ decisions. This version reached the 26.2% peak against heuristic agents.

**7. Refactor for maintainability.** Once the approach was settled I cleaned up the codebase: merged the GNN and policy modules, removed the legacy behavioural-cloning script and unused CLI modes, moved duplicated constants and the game loop into one place, and replaced ad-hoc checkpoint files (which each new run overwrote) with a `RunManager` that gives every run its own directory and records its config and git commit.

**8. Current work.** Training directly against three heuristic agents, the agent averages about 6.5 victory points out of the 10 needed to win. Its training logs show the value network (critic) hasn't converged, so its learning signal is noisy, and one entropy penalty can never be satisfied with the actions usually available. Next steps are fixing those, lengthening the return horizon so end-game wins get more credit, and self-play against frozen copies of the agent.

## Project structure

| File | Purpose |
|---|---|
| `board.py` | Hex board, topology, building and robber logic |
| `game.py` | Rules engine and turn state machine; shared `run_game` loop |
| `random_agent.py` | Baseline agent that plays random legal moves |
| `heuristic_agent.py` | Rule-based opponent and benchmark |
| `llm_agent.py` | Agent that plays through a local Ollama LLM |
| `policy.py` | Feature extraction, action masks, GNN policy (plus legacy flat MLP) |
| `rl_agent.py` | Wraps the policy: sampling, reward shaping, episode buffers |
| `train.py` | PPO training loop, evaluation, logging, CLI |
| `curriculum.py` | Opponent difficulty schedule and performance gate |
| `pretrain.py` | Behavioural cloning from heuristic-agent games |
| `run_manager.py` | Per-run directories, checkpoints, config and run index |
| `rl_evaluate.py` | Standalone evaluation of a checkpoint |
| `simulate.py`, `gui.py`, `live_server.py` | Game replay and live browser viewer |
| `diagnose.py` | Benchmarks the heuristic agent against random agents |

## Getting started

Requires Python 3.10+. The only third-party dependency is PyTorch.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Watch a game in the browser:

```bash
python3 simulate.py 42          # replay of one game (seed 42)
python3 live_server.py 42       # same game, streamed live
```

Train, starting fresh or from a previous run:

```bash
python3 pretrain.py --games 5000 --epochs 20 --out checkpoints/pretrained.pt
python3 train.py --games 50000

# Resume from the best checkpoint of an earlier run
python3 train.py --resume runs/<run_id> --games 50000 \
  --entropy-start-ep 10000 --eps-ramp-steps 0 --ramp-steps 1 --cap-thresholds 0 0 0
```

Evaluate a checkpoint:

```bash
python3 rl_evaluate.py --checkpoint runs/<run_id> --games 500
```

Each training run writes to `runs/<timestamp>/` (`config.json`, `log.csv`, `best.pt`, `latest.pt`, `checkpoints/ep_N.pt`), and `runs/index.csv` lists every run with its git commit and best scores. Checkpoints are not committed to the repository.

## Further reading

[`report.md`](report.md) is the longer write-up: Catan's rules, the research questions, the design of each component, and the reasoning behind each change.
