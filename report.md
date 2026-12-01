# Catan AI: An Exploration of Reinforcement Learning and LLM agent decision-making

## Overview
In this project we explore two different approaches to agentic decision making and planning within the context of the popular strategy board game The Settlers of Catan: reinforcement learning and large language models. Because the game requires players to constantly evaluate their standing and make decisions each turn that bring them closer to winning, a player's turn maps naturally onto a decision loop — observe the state, evaluate options, act, repeat. This makes Catan a compelling environment for studying how different agent architectures learn to plan and compete.

The goal of this project is to pit both approaches against each other and against strong rule-based opponents, measuring how quickly an RL agent can learn to compete and ultimately how the two approaches compare in playing strength.

### Intro to Catan
Catan is a strategy board game involving 3-4 players. The winner is the player who first acquires 10 victory points, which are awarded for building settlements, upgrading settlements to cities, or through a few more special scenarios which are explained later.

Below is a rendering of the Catan board taken from the simulation that was created for this project. The board is made up of 19 hexagonal tiles, each colored to represent one of five resources and labeled with a number from 2 to 12.

![Catan Board](images/CatanBoard_Setup.png)

The five resource types are: wood (dark green), brick (red), sheep (light green), wheat (yellow), and ore (grey). Each resource appears on multiple tiles — for example, there are four wood tiles and three ore tiles. Before the game starts, the tiles are shuffled and arranged randomly, and number tokens are placed on each one. Most numbers appear twice (e.g. two tiles labeled 5, two labeled 9), while 2 and 12 each appear only once, reflecting how rarely they are rolled.

The game begins with a setup phase: players take turns placing their first two settlements, each on a vertex where up to three hexes meet, and each with a road connected. This placement decision is critical — whenever a number is rolled during the game, every player with a settlement touching a hex bearing that number collects one of its resource. A settlement touching a wheat tile labeled 6 will produce wheat quite often; one sitting on a lone desert tile produces nothing at all. Additionally, players are only allowed to place roads and future settlements connected to their first two. The image above shows the board at the end of the setup phase — each player has placed two settlements and the game is ready to begin.

Once setup is complete, players take turns in order. Each turn starts with a dice roll: if the result matches a number on the board, every player with a settlement or city touching that tile immediately collects its resource (cities yield two of that resource instead of one). Players then spend their turn building — roads to expand their network, new settlements at the end of those roads, or upgrading existing settlements to cities for double production and an extra victory point. Building anything costs a specific combination of resources, so the core loop is constantly managing what you have, what you need, and where you want to go next.

Rolling a 7 shakes things up. No resources are distributed, and any player holding more than seven cards must immediately discard half. The player who rolled the 7 then moves the **robber** — a token that blocks resource production on whichever tile it sits — to any hex on the board, and can steal one random resource card from a player who has a settlement there. This makes 7s both a threat and a tactical tool, since pointing the robber at a leader's most productive tile can meaningfully slow them down.

Players can also spend one sheep, one wheat, and one ore to draw a **development card** from a shuffled deck. Most development cards are Knights — which let you move the robber without rolling a 7 — but the deck also contains cards that grant free roads, free resources of your choice, or, most valuably, hidden victory points that count toward your total the moment you play them.

## Decision Making in Catan
A player's turn in Catan involves a series of decisions to either build, trade, or purchase/play a development card. A given players turn can be modeled with simple decision loop:

```mermaid
flowchart TB
    A["Start"]-->B(["Roll Dice"])
    B--"7 rolled, discard half"-->C
    B--"All other rolls"-->C["Observe State (board, resources, opponents)"]
    C-->D["Evaluate possible actions"]
    D-->E(["Act (build, trade, buy/play dev card)"])
    E-->F["Turn Over? (Resources expended, no dev card to play)"]
    F--"No"-->D
    F--"Yes"-->G[End turn]
```
One player's turn can consist of any combination of actions as long as they have the sufficient resources. Most players tend to build settlements or cities when they have the required resources to do so to increase their resource productivity while also getting closer to victory–this greedy strategy becomes quite obvious after playing a few games. The real strategy in Catan comes in deciding ***where*** to build, both at the start of the game and as the game progresses.

## Experimental Design

The two following hypotheses drive this project:
1. How does training depth affect the performance of agents and the stability of their performance?
   - How many games must an RL agent be trained on to consistently beat an LLM/heuristic player/human?

2. How does the strength of the opponent in training affect the learned policy quality?
   - Is there a mix of opponents in training that leads to optimal performance? (1 heuristic, )

### Reinforcement Learning Methodology
*This section describes the first version of the RL agent. Later sections cover how it changed; [Current Status](#current-status) summarizes where it stands now.*

In this RL training system, one RL agent (seat 0) is trained by playing complete games of Catan against three opponents. The algorithm is **REINFORCE with a learned value baseline** (an actor-critic variant), implemented in PyTorch.

**Policy network.** The agent's policy is a two-layer fully-connected network (37→128→128) with a shared backbone and two heads: an *actor* head that outputs logits over 10 discrete action types, and a *critic* head that estimates the scalar state value V(s). During the action phase the actor logits are masked so that only currently valid action types can be sampled, preventing the policy from ever choosing an illegal move.

**State representation.** At each decision point the agent observes a 32-dimensional feature vector encoding: current hand counts (5), victory points and building counts (5), expected resource production per roll across all settlements and cities (5), port access flags (6), robber blocking impact (1), opponent VP and hand sizes (6), and game-progress indicators including turn number and dev-deck size (4).

**Action space.** The 10 action types are: `end_turn`, `buy_dev_card`, `upgrade_city`, `build_settlement`, `build_road`, and one trade action per resource (`trade_wood` through `trade_ore`). When the policy selects a building or trade action, domain heuristics choose the *specific target* within that type—for example, settlements and cities are placed at the highest-production vertex, and roads are directed via BFS toward the best unoccupied future settlement spot.

**Reward signal.** A sparse terminal reward is applied at the end of each game: **+1.0** for a win and **−0.1** for a loss. An optional shaping bonus of **+0.05 × ΔVPS** is added after each action step to provide a denser learning signal during the long episodes typical of Catan (200–300 turns).

**Learning update.** After each complete game the discounted returns G_t = Σ γ^k r_{t+k} (γ = 0.99) are computed and normalised. The combined loss is:

> L = −Σ log π(aₜ | sₜ) · (Gₜ − V(sₜ)) + 0.5 · Σ (Gₜ − V(sₜ))² − 0.01 · H(π)

where the first term is the policy gradient, the second is the value regression loss, and the third is an entropy bonus that encourages exploration. Gradients are clipped to a max norm of 0.5, and the Adam optimiser is used with a learning rate of 3×10⁻⁴.

**Opponent configuration.** The three opponent seats can be filled with any combination of `HeuristicAgent` (rule-based, strong) and `RandomAgent` (greedy-random, weaker) instances. Three modes are supported: fixed count (`--heuristic N`), all-random (`--heuristic 0`), and stochastic mixed (`--mixed`), where each opponent seat is assigned independently at 50/50 per game. Regardless of the training configuration, periodic evaluation always uses three pure heuristic opponents to keep the reported win-rate metric comparable across runs.


### Selecting Opponents for RL Training
One main question in designing the RL training setup is who the RL

1st attempt- staged based curriculum
Stage 1- all random opponents to help early learning
Stage 2 - mix of random/heuristics
later stages more heuristics and eventually self play

Using this strategy, RL agent learns to beat random opponents very well (80-90% of the time), however the jump from going from random opponents to heuristics is too much and performance against heuristics gets stuck around 15%-20% win rate. 

2nd attempt- continuous difficulty ramp
Assign a difficulty to opponent mixes and smoothly ramp up difficulty to hopefully allow for better learning and eventually better performance against heuristic opponents

Findings from 2nd attempt show learning is still capping out at about 20% win rate. But it turns out the RL policy code written by Claude was actually using more of a heuristic/RL hybrid approach. Specifically the action space was constrained and looked like this:
ACTION_TYPES: List[str] = [
    "end_turn",
    "buy_dev_card",
    "upgrade_city",
    "build_settlement",
    "build_road",
    "trade_wood",
    "trade_brick",
    "trade_sheep",
    "trade_wheat",
    "trade_ore",
    "play_knight",
]

Then the heuristic selector would select the actual position for the road/settlement. I think this was prohibiting important learning, so I want to transition to a more all-around RL approach. One issue with this approach is learning might be more difficult due to a significantly larger action space. I'm hoping action masking will shrink this drastically though. 

I'm going to start with something like this first:
Action head 1:
    action type

Action head 2:
    target vertex/edge/tile

with action-masking for legal targets. Then eventually upgrade representation by using a graph for the board space. 



Now, the policy chooses:
1. an action type,
2. then parameters conditioned on that type.

So the policy is hierarchical, and the action space is compressed greatly.

---

## Findings from the Parameterized Action Architecture

### What Changed and Why It Mattered

The transition from a heuristic-hybrid approach to a fully parameterized architecture was the most significant technical change in the project. In the previous setup, the RL policy selected *what* to do but a rule-based heuristic selected *where* — for example, the policy might decide to build a settlement, but the heuristic always chose the highest-production vertex. This meant the policy could never learn to reason about board position at all.

The new architecture uses a two-phase hierarchical decision process:

1. **Type head** — selects the action type (build, trade, end turn, etc.) from the 11-element action space
2. **Parameter heads** — conditioned on the chosen type, selects the target: which vertex for a settlement, which edge for a road, which resource to trade for, or which tile to move the robber to

Each parameter head operates over its own masked space (54 vertices, 72 edges, 19 tiles, 5 resource types, 4 victims), and masking enforces legality so the policy can never select an illegal target. Gradients flow only through the active head for each step, isolating spatial learning by action type.

### Graph Neural Network Board Representation

A key bottleneck in the early parameterized design was that the policy's backbone received a flat 39-dimensional global state vector with no spatial information about the board. With randomized board layouts every game, a vertex at index 12 means something completely different from one game to the next — the network had no way to learn that "build on high-pip tiles" generalizes across layouts.

Switching to a Graph Neural Network (GNN) solved this directly. The board is modeled as a bipartite graph of 19 tile nodes and 54 vertex nodes, with edges representing adjacency. Two rounds of message passing let the network aggregate spatial context at each vertex:

- **Round 1 (tile → vertex):** each vertex embedding collects pip counts and resource types from adjacent tiles — the same computation a human player would do when evaluating a settlement spot
- **Round 2 (vertex → vertex):** embeddings propagate along the road network, allowing the policy to reason about expansion potential two hops out

To validate the architecture before committing to full RL training, behavioral cloning accuracy was compared between the GNN and the flat MLP on heuristic-agent demonstrations:

| Head | GNN | MLP | Delta |
|---|---|---|---|
| Type | 51.65% | 50.75% | +0.90% |
| Vertex placement | **67.50%** | 6.50% | **+61.00%** |
| Edge placement | 11.46% | 1.55% | +9.91% |

The vertex accuracy result was decisive: the flat MLP performed near-random on spatial decisions (6.5%) while the GNN correctly identified the heuristic's settlement choice 67.5% of the time. This confirmed that the board topology representation was working and justified proceeding to full RL integration.

### Training Pipeline: Achieving High Win Rate vs Random

The path from a freshly initialized policy to consistently winning 90%+ against random opponents required several components working together.

**Behavioral cloning warm-start.** Before any RL, the policy was pre-trained on 10,000 heuristic-agent games using supervised cross-entropy loss. This gave the policy a strong spatial prior — it knew roughly where to build and which trades to make before seeing a single RL reward signal. At episode 1,000 of RL fine-tuning, the BC-initialized policy already won ~50% vs random, compared to essentially 0% for a randomly initialized network.

**PPO for stable fine-tuning.** REINFORCE (the original training algorithm) was unable to preserve the BC prior: within 2,000–4,000 RL episodes, the type head would collapse, undoing months of pretraining in a matter of hours. Switching to Proximal Policy Optimization (PPO) with a probability-ratio clip of ε = 0.2 prevented large single-step policy updates. The clip ensured the policy could never deviate more than 20% (in probability ratio) from its previous distribution in a single gradient step, stopping the catastrophic forgetting pattern that had occurred repeatedly.

**Curriculum with a one-way performance gate.** Training began against pure random opponents and only introduced heuristic opponents once the policy cleared a 70% win-rate threshold vs random — and crucially, this gate was one-way (never reverted). Earlier designs allowed the gate to reopen when win rate dipped during heuristic training, stranding the policy in random-only training for tens of thousands of episodes.

**Dense reward shaping.** On top of the sparse terminal reward (+1.0 win / −0.1 loss), the following per-turn shaping signals were added to improve credit assignment over long trajectories:
- ΔVP × 1.0 — victory points gained
- Δproduction × 0.25 — improvement in expected resource output
- Settlement/city/road placement bonuses — immediate signal for building actions
- Settlement quality bonus — rewards placement on high-pip, diverse-resource vertices
- Opponent blocking reward × 0.08 — rewards moving the robber to block the leader's tiles

**n-step returns (n=20).** Full Monte Carlo returns over 500+ action steps have very high variance because a single dice roll 400 turns later influences every earlier advantage estimate. Bootstrapping at a 20-step horizon dramatically reduced this noise and accelerated critic convergence.

**Results.** After approximately 100,000 episodes of training, the GNN + PPO agent consistently achieves 90–98% win rate against three random opponents, with an average VP score of 9.5–10.0 per game — effectively matching the heuristic agent's performance against random opponents. At the time this section was written, the policy's peak against three heuristic agents was ~19.6%. A later run pushed that to 26.2%; see [Best Run](#best-run-262-against-heuristic-opponents).

---

## Self-Play: The Path to Stronger Strategic Play

### Why Random Opponents Are No Longer Enough

The policy has effectively saturated what it can learn from random opponents. At 90–98% win rate, random agents provide no new strategic challenge. Every training episode against them is wasted compute time that could instead push toward harder play. The remaining gap — the difference between 20% and the heuristic agent's near-perfect performance — requires learning to anticipate opponent strategy, block resources more aggressively, and execute end-game plans.

### How Self-Play Works

Every 5,000 training episodes, a frozen snapshot (deep copy) of the current policy is saved to an in-memory pool (up to 5 snapshots). During training, when the curriculum scheduler would normally assign a random opponent to a seat, there is now a 30% chance that seat is filled instead by a randomly selected snapshot from the pool.

This creates a naturally adaptive opponent: in early training, snapshots are weak (near BC quality), providing modest challenge. As the policy improves, newer snapshots in the pool represent progressively stronger play, maintaining the difficulty gradient without manual tuning. Unlike the heuristic agent — which plays at a fixed strength the policy may already exceed in some areas — self-play opponents evolve alongside the agent.

The mechanism is lightweight: snapshot policies run in inference-only mode (`training=False`) with no gradient computation, adding negligible overhead to the training loop.

### Why This Enables Further Learning

Self-play occupies the difficulty gap between random opponents (too easy) and the heuristic agent (too hard at full strength). By fighting a version of itself, the agent develops strategies specifically tuned to exploit weaknesses it knows exist — because it has those same weaknesses. Counter-play, blocking moves, and resource denial all become learnable because the opponent responds to them. The heuristic agent, by contrast, follows fixed rules that the policy can begin to pattern-match against without developing genuine strategic flexibility.

Combined with the existing curriculum (heuristic opponents still present at increasing rates as training progresses), self-play provides a second source of adaptive pressure. The expected outcome is continued improvement in the vs-heuristic win rate beyond the 20% plateau, with the agent developing more robust positional play that transfers across different opponents.
Self-play is implemented behind the `--self-play` flag of `train.py`. Its effect has not yet been measured on its own.

---

## Best Run: 26.2% Against Heuristic Opponents

The strongest checkpoint so far came from a 100,000-episode run of the GNN + PPO agent. The run started from a pretrained GNN checkpoint with the heuristic teacher turned off and the entropy coefficient held at 0.005. The curriculum then added heuristic opponents gradually, from none to about two per training game by the end.

![Best run training curve](images/best_run_training_curve.svg)

| Measure | Value |
|---|---|
| Peak win rate vs 3 heuristic agents | **26.2%** at episode 11,000 (500 games) |
| Average VP / top-two finishes at the peak | 6.8 VP / 54.8% |
| Best win rate vs 3 random agents | 99.5% at episode 17,000 (800 games) |
| Re-evaluation of the peak checkpoint on 1,000 new games | **22.7%** win rate, 6.5 average VP (median 6, range 2–11), top two in 49.9% of games |

In a four-player game, 25% is parity: a 25% win rate against three heuristic agents means the RL agent plays about as well as they do. The 26.2% peak was the best of 100 noisy evaluations, so it overstates the agent a little; the 22.7% re-evaluation on 1,000 fresh games is the more reliable number. Either way, the agent is now close to parity with a hand-tuned opponent.

**What the run shows.**

- **The peak came early, while training games still had few heuristic opponents** (about 0.24 per game at episode 11,000). As the curriculum added more, win rate against heuristic agents did not rise with it: it averaged 16.4% over the first 40 evaluations and 13.3% over the last 50. More exposure to strong opponents did not, by itself, teach the agent to beat them.
- **Training was unstable in places.** Around episodes 52,000 and 64,000, even the win rate against random agents briefly dropped to 45% and 27% before recovering. PPO's clipping stopped these drops from becoming permanent, but did not prevent them.
- **The final checkpoint was the worst one.** At episode 100,000 the agent won 1% against heuristic agents and 52% against random ones. Keeping the best checkpoint separate from the latest one is what preserved the 26.2% model.
- **The value network never converged.** Critic loss stayed between 14.5 and 25.4 for the whole run, so the advantage estimates that drive each policy update were noisy throughout.

---

## Engineering Cleanup and Experiment Tracking

Once the GNN approach was settled, I refactored the codebase so further experiments would be easier to run and to trust:

- **Consolidated modules.** The GNN and policy code now live in one `policy.py`; the flat-MLP behavioural-cloning script and its comparison code were removed; training, pretraining and the random agent were renamed to `train.py`, `pretrain.py` and `random_agent.py`.
- **Removed duplication.** Dice probabilities and build costs are defined once and imported everywhere, and a single `run_game` loop replaced several copies of the same game loop.
- **Simplified the training CLI.** Settings that never change any more (learning rate, discount, seed, GNN architecture, reward shaping on, curriculum mode) are now fixed in code, which roughly halved the number of command-line flags.
- **Per-run directories.** Previously, each training run overwrote the last run's checkpoints, and resumed runs appended to one shared log. In fact, the log behind the best run mixes three separate training sessions, which had to be untangled to find which one produced the 26.2% checkpoint. A new `RunManager` gives every run its own `runs/<timestamp>/` directory containing `config.json` (all hyperparameters plus the git commit), `log.csv`, `best.pt`, `latest.pt` and numbered periodic checkpoints, and adds a row to a shared `runs/index.csv`. The historical checkpoints were migrated into `runs/pre-refactor/`.

---

## Current Status

The latest run resumes from the 26.2% checkpoint and trains against three heuristic agents from the first game. Over its first 18,000 episodes:

| Measure | Range across evaluations | Mean |
|---|---|---|
| Win rate vs 3 heuristic agents | 16.2%–25.0% | 20.2% |
| Average VP | 6.2–7.1 | 6.6 |
| Top-two finishes | 46.8%–60.4% | 52.2% |
| Critic loss | 13.9–26.2 | — |

The agent is competitive through the middle of the game but usually stalls about 3.5 VP short of the 10 needed to win, and win rate shows no upward trend. The training diagnostics point to four likely causes:

1. **The critic still has not converged**, so the learning signal is mostly noise.
2. **One entropy penalty can never be satisfied.** It asks the action-type distribution for at least 0.6 × ln(11) ≈ 1.44 nats of entropy, but with only about 2.7 legal action types per decision on average, the maximum possible is about ln(2.7) ≈ 0.99. The penalty therefore fires on every update and adds a gradient that serves no purpose.
3. **The return horizon is short.** Returns are bootstrapped after 20 decisions, while games last around 105 turns, so the reward for winning reaches end-game decisions mostly through the (inaccurate) critic.
4. **The win bonus is small** (+1.0) compared with the many shaping rewards collected over a game.

**Next steps**, in order: make the entropy penalty relative to the number of legal actions; lengthen the return horizon from 20 to about 50 decisions; double the batch size to 24 episodes and run more PPO epochs per batch so the critic sees more data; increase the win bonus; then measure whether self-play adds anything on top.
