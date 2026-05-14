# Catan AI: An Exploration of Reinforcement Learning and LLM agent decision-making

## Overview
In this project we explore two different approaches to agentic decision making and planning within the context of the popular strategy board game The Settlers of Catan: reinforcement learning and large language models. Because the game requires players to constantly evaluate their standing and make decisions each turn that bring them closer to winning, a player's turn maps naturally onto a decision loop — observe the state, evaluate options, act, repeat. This makes Catan a compelling environment for studying how different agent architectures learn to plan and compete.

The goal of this project is to pit both approaches against each other and against strong rule-based opponents, measuring how quickly an RL agent can learn to compete and ultimately how the two approaches compare in playing strength.

### Intro to Catan
Catan is a strategy board game involving 3-4 players. The winner is the player who first acquires 10 victory points, which are awarded for building settlements, upgrading settlements to cities, or through a few more special scenarios which are explained later.

Below is a rendering of the Catan board taken from the simulation that was created for this project. The board is made up of 19 hexagonal tiles, each colored to represent one of five resources and labeled with a number from 2 to 12.

![Catan Board](CatanBoard_Setup.png)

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