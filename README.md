# Sandtris AI: Solving Sand Tetris with Evolutionary Heuristics

[![Language](https://img.shields.io/badge/Language-Python%203.9%2B%20%7C%20C99-blue.svg)](#)
[![Simulation Speed](https://img.shields.io/badge/Speedup-100x%20C--Accelerated-brightgreen.svg)](#)
[![Algorithm](https://img.shields.io/badge/Optimization-CMA--ES%20%2B%20Beam%20Search-orange.svg)](#)

---
**Watch the color-lookahead bot** ([setup instructions](#9-installation--quickstart-guide))

```bash
python watch_bot.py --mode clipped --run_id 2 --lookahead --lookahead_mode color
```

**Play against the AI** in [Sand Tetris Duel](https://github.com/ardasklrgl/sand-tetris-duel), a separate browser game with a shared piece sequence.

<img width="1446" height="855" alt="Ekran Resmi 2027-12-28 19 18 04" src="https://github.com/user-attachments/assets/22f6132b-1333-45a7-8129-b2a7fe28fd4b" />


## Overview

My longest recorded run passed **200,000 steps** at roughly **0.25 seconds per piece**
using the same weights as the earlier 15,032+ step bot. The new **color lookahead**
mode tests one sampled shape for each of the four colors on the next turn.
[How the search works](#color-lookahead) · [Results](#8-benchmark-performance--results)

<div align="center">
  <img width="336" height="50" alt="Terminal output from the 200,000-step run" src="https://github.com/user-attachments/assets/a6c5ea5d-23bd-4009-a2e3-2aab61eac973" />
</div>

<div align="center">

https://github.com/user-attachments/assets/6f36b22d-a78f-49a7-b80f-4aafd6598536


  <p><em>Gameplay from the 200,000+ step bot at 2× playback speed.</em></p>
</div>

For those who are new to Sandtris, the board is made of grains. Each of the
four blocks in a tetromino is a 5 × 5 square, so when a piece lands it shatters
into 100 grains. They fall straight down or slide diagonally across the
85 × 150 board.

You can clear a cluster of any shape as long as it touches both walls. The
grains have to be the same color and touch horizontally or vertically.
And that's about it.

From the start, I wanted to see if I could solve this game by whatever means
necessary. I tried everything from handcrafted heuristics to deep reinforcement
learning. Most of my attempts couldn't even reach 200 steps. The best ones
made it to around 500.

Then I tried something much simpler. I picked 24 features and used CMA-ES to
tune their weights. That alone took the bot from 500 to roughly 5,000 steps.
On my first run with two-step lookahead, it played for three and a half
hours and passed 15,000 steps.

**Could it last longer?** Probably. What stuck with me about that run was the
way it ended. Say you're very close to clearing with blue, and the next best
color is green. The game keeps giving you red and yellow, so you end up
burying the good clusters. Then, just as you've buried them, the blues and
greens start coming in and you ruin the red and yellow clusters too.

That left me with a question about lookahead. I was already asking what the
bot could do with each of the seven shapes on the next turn. Why was I
assuming they'd all be the same color as the piece I was holding?

### Key findings

* **Simulation**. The [C engine](sandtris_c_core.c) settles sand and evaluates up to 68 placements in one batch. The [Gymnasium environment](sandtris_env_v10.py) supports experiments with other agents.
* **Feature selection**. In my experiments, 24 features captured the important trade-offs between board height, color connectivity and exposed sand. Adding more features gave inconsistent gains.
* **Clipping**. Narrow bounds turned some measurements into threshold signals. For example, any clear earns the same immediate bonus.
* **Training**. CMA-ES tuned the 24 weights directly from survival and grains cleared. Both lookahead modes use those weights.
* **Search**. Testing all four colors lets the bot account for a possible clear in another color on the next turn. It also cuts the number of future batches from 21 to 12.

---

## Table of Contents
1. [Gameplay Demonstrations](#1-gameplay-demonstrations)
2. [The Sandtris Challenge](#2-the-sandtris-challenge)
3. [CMA-ES and the 24-Dimensional Feature Space](#3-cma-es-and-the-24-dimensional-feature-space)
4. [The "Accidental Logic Gate" Clipping Breakthrough](#4-the-accidental-logic-gate-clipping-breakthrough)
5. [The Champion Weights](#5-the-champion-weights)
6. [System Architecture](#6-system-architecture)
7. [File-by-File](#7-file-by-file)
8. [Benchmark Performance & Results](#8-benchmark-performance--results)
9. [Installation & Quickstart Guide](#9-installation--quickstart-guide)
10. [Repository Map](#10-repository-map)

---


## 1. Gameplay Demonstrations

The human and shape-lookahead videos are sped up. I played at about two seconds per piece. The earlier shape-lookahead run took about 0.84 seconds per piece.

| 1. Human Gameplay | 2. Traditional Heuristic Bot |
| :---: | :---: |
| https://github.com/user-attachments/assets/c7ab3224-5934-4f2c-8687-7dc5037b8e9c | https://github.com/user-attachments/assets/17a7bcaf-3331-4da0-b17d-45908d1f4f09 |
| *Human play. (Speed up)* | *Handcrafted heuristic bot. Only optimizing total closeness to finishing. Survival: ~150 steps. (No speed up)* |
| **3. 1-Step Parameterized Bot** | **4. 2-Step Shape Lookahead** |
| https://github.com/user-attachments/assets/e7c90c7a-efb5-4c3f-908c-781bc713d27d | https://github.com/user-attachments/assets/a57ce6b0-8361-475e-8001-6aa8525dae42 |
| *1-step CMA-ES optimized bot with non-linear clipping gates. Survival: ~5,000 steps. (No speed up)* | *2-step shape lookahead. Survival: 15,000+ steps. (Speed up)* |

## 2. The Sandtris Challenge

### 1. What is easy for humans?
* **Predicting settlement**. Before the piece even touches the ground, you can usually tell how the grains will settle. You can use an avalanche to spread sand across several columns or drop the piece into a valley to keep it together.
* **Recognizing a clear**. No two clears look quite the same. You can still follow a winding path of one color across the board and see where the gap is.
* **Protecting a path**. Drop the wrong color on the exposed end of a cluster and you can bury it under a 30-pixel dune. You might spend the next few turns trying to get that color back to the surface.

### 2. Why did my model-free RL agents struggle?
* **Spatial precision**. A gap of one grain can change whether a path clears.
* **Sparse clears**. In my games, spanning 85 columns often took four to six drops of the same color. The game keeps switching colors, and a random player can easily bury the path between those drops. The environment also gives the agent survival and contact rewards along the way.
* **Credit assignment**. When a clear finally happens, which of the last 30 drops set it up? It might have been the piece that started the path, or the one you placed somewhere else to keep that path open.

### 3. Why not Model-Based RL (World Models)?
I already had a simulator that could settle the sand in about 0.22 ms per move
in the original benchmark. A learned model would also need to preserve grain
counts and predict the exact connections between colors.

### 4. Could C-core simulation and deep RL work together?
A learned value function could score boards during tree search. The trade-off
is the cost of evaluating hundreds of boards per turn. The original C benchmark
took 18.5 ms for one batch of 68 placements. A full two-step decision uses
multiple batches, as shown in the [timing comparison](#lookahead-timing).

### 5. Why use CMA-ES to optimize the weights?
Once moves are projected onto a 24-dimensional feature vector $\mathbf{\phi}_a$, we score them as $\text{Score} = \mathbf{w} \cdot \mathbf{\phi}_a$ and pick $\arg\max$:
* **Discrete decisions**. Small weight changes often leave the highest-scoring action unchanged. CMA-ES can compare whole policies directly.
* **Episode-Level Fitness**: CMA-ES optimizes total survival and cleared grains as a black-box fitness function, bypassing per-step reward shaping and gradient backpropagation.
* **A compact search space**: Evolutionary strategies degrade in high dimensions, but for 24 parameters, CMA-ES directly models the exact $24 \times 24$ covariance matrix of feature trade-offs, with 20 candidates per generation.

### 6. Why only 24 features instead of hundreds or thousands?
* **Curse of Dimensionality in CMA-ES**: At $D=24$, the $24 \times 24$ covariance matrix updates in microseconds with a population of 20. Millions of parameters would make CMA-ES intractable ($O(D^2)$ to $O(D^3)$).
* **Physical features**. Height, roughness and color connectivity give the optimizer a compact description of each board.
* **Batch evaluation**. The C core computes geometry and color features for all candidate drops.
* **Interpretability**. Each weight shows how a feature contributes to the score when the other features stay fixed.

---

## 3. CMA-ES and the 24-Dimensional Feature Space

### Candidate Actions and Scoring

The bot does not steer pieces frame by frame through the air. Instead, its gameplay is choosing drop placements:
* **The Action Space ($a$)**: An action is defined by a column and a rotation: $a = (\text{column}, \text{rotation})$. While the underlying sand grid is 85 pixels wide, candidate drops are discretized into 17 "block columns" (stepping by 5 pixels, since each tetromino block is $5 \times 5$ grains). Across 17 columns and 4 rotations, the bot evaluates up to **68 candidate placements** per turn (~50–64 unique valid drops after boundary clamping).
* **Forward Simulation & Scoring**: For each candidate placement $a$, our compiled C-core simulates the piece falling, shattering, and settling into the sandbed (up to 200 physics iterations). From this settled board, the bot extracts a **24-dimensional feature vector** $\mathbf{\phi}(a)$ and evaluates it via a linear weighted sum:
  $$\text{Score}(a) = \mathbf{w} \cdot \mathbf{\phi}(a) = \sum_{i=0}^{23} w_i \cdot \phi_i(a)$$
* **Action Selection**:
  * **1-Step Bot**: Directly executes the placement with the highest score: $a^* = \arg\max_a \text{Score}(a)$.
  * **2-Step Bot**. Keeps the three highest-scoring actions and estimates how well each sets up the next drop.

### Color lookahead

Suppose the current piece is green and yellow is one drop away from a clear.
The original **shape lookahead** tested all seven tetromino shapes in green.
It never got to ask what a yellow piece could do on the next turn.

The [color search](sandtris_lookahead_bot.py) works in four steps.

1. Score the current placements and keep the best three.
2. Draw one shape independently for each of red, blue, green and yellow.
   Use those same four pieces for all three candidates so each faces the same test.
3. Apply each candidate to a copy of the game. For each hypothetical next piece,
   find the highest score among its valid placements.
4. Add half the mean of those four scores to the current score and pick the
   highest total.

$$
S_2(a) = S(a) + \frac{0.5}{4}\sum_{c=1}^{4}\max_{b} S(b \mid a,c,s_c)
$$

Here $s_c$ is the sampled shape for color $c$ and $b$ is a possible second
placement. The bot samples new shapes each turn. It covers all four colors
with four of the 28 possible color and shape combinations. With three surviving
candidates, this cuts the future evaluations from 21 to 12 batches per turn.

The viewer defaults to shape lookahead when you pass only `--lookahead`.
Use `--lookahead_mode color` to select the new search.

### How CMA-ES Tunes the Weights $\mathbf{w}$
The bot's entire playing style depends on the 24 weights in $\mathbf{w}$—determining how heavily it values line clears, penalizes bumpy terrain, or protects developing color clusters. Rather than hand-tuning these 24 parameters, we optimize $\mathbf{w}$ using **CMA-ES (Covariance Matrix Adaptation Evolution Strategy)**:
1. **Sample Candidate Policies**: In each generation, CMA-ES samples a population of 20 candidate weight vectors ($\mathbf{w}_1, \dots, \mathbf{w}_{20}$) from a multivariate Gaussian distribution $\mathcal{N}(\mathbf{\mu}, \mathbf{\Sigma})$ over the 24-dimensional parameter space.
2. **Evaluate candidates**. Each generation uses three shared seeds. The one-step bot plays until game over or 1,000 steps per seed. CMA-ES uses the mean fitness across those games.
   $$\text{Fitness}(\mathbf{w}) = \text{Steps Survived} + \text{Grains Cleared}$$
3. **Adapt the Covariance Matrix**: CMA-ES ranks the 20 candidates by fitness, shifts the distribution mean $\mathbf{\mu}$ toward the top performers, and updates the $24 \times 24$ covariance matrix $\mathbf{\Sigma}$ to reinforce search along the parameter directions that correlated with high survival.
4. **Fine-tuning**. I trained for 20 generations, then restarted from the best weights with a smaller search variance for another 20 generations.

---

### The 24 Engineered Physical Features
Following each simulated drop, the settled sandbed is projected onto 24 normalized features $\mathbf{\phi}(a) \in [0, 1]^{24}$ extracted in two evaluation passes inside the C-core. They are structured into three distinct functional groups:

#### Group 1: Global Board Geometry & Clear Signals ($\phi_0 - \phi_4$)
* **$\phi_0$ (`cleared`)**: Total number of sand grains eliminated by this move. Captures immediate path clears.
* **$\phi_1$ (`max_height`)**: Height of the highest sand column from the floor ($0 - 150$). Directly measures ceiling danger and top-out risk.
* **$\phi_2$ (`bumpiness`)**. Sum of the absolute height differences between adjacent columns.
* **$\phi_3$ (`flow`)**. Combines the number of exposed grains facing a target wall with the span and size of each uncleared cluster.
* **$\phi_4$ (`bridge`)**. Sum of the horizontal spans of uncleared clusters, counting wall-anchored spans twice.

#### Group 2: Active Color Growth & Anchoring ($\phi_5 - \phi_{11}$)
Evaluates the sand matching the color of the active falling piece:
* **$\phi_5$ (`gap_active`)**: Shortest remaining pixel distance for any *single connected cluster* of this color to reach from wall to wall.
* **$\phi_6$ (`gap_blockage`)**. Measures the remaining distance to the opposite wall across all grains of this color. A color touching neither wall receives an offset of 1,000.
* **$\phi_7$ (`comp_count`)**: Number of separate, disconnected clusters of this color. High values indicate messy, fragmented confetti; low values indicate clean, unified masses.
* **$\phi_8$ (`max_comp_size`)**: Grain count of the largest single cluster of this color. Measures progress toward accumulating enough volume to span 85 columns.
* **$\phi_9$ (`exposed_pixels`)**: Number of grains of this color touching air. Buried sand is inert; only exposed surface grains can connect with future pieces.
* **$\phi_{10}$ (`useful_frontier`)**: Surface grains of this color that touch open sky (`air_mask`) AND face toward the target wall they are trying to reach.
* **$\phi_{11}$ (`color_gaps`)**. Estimates the remaining horizontal gap from the edges of the color's clusters to the walls.

#### Group 3: Inactive Background Color Preservation ($\phi_{12} - \phi_{23}$)
There are 4 colors in Sandtris. While the active piece is Color $A$, the other 3 colors ($O_1, O_2, O_3$) are already resting on the board. The bot **sorts the inactive colors by their proximity to completing a line clear**:
* **$O_1$**: The inactive color **closest** to completing a line clear (most urgent to protect).
* **$O_2$**: The second closest inactive color.
* **$O_3$**: The furthest / least developed inactive color.

For each inactive color, the bot tracks 4 identical metrics:
* **$\phi_{12}, \phi_{16}, \phi_{20}$ (`color_gaps`)**: Distance remaining to clear for $O_1, O_2, O_3$.
* **$\phi_{13}, \phi_{17}, \phi_{21}$ (`gap_blockage`)**: Wall anchoring status for $O_1, O_2, O_3$.
* **$\phi_{14}, \phi_{18}, \phi_{22}$ (`max_comp_size`)**: Mass of the largest cluster for $O_1, O_2, O_3$.
* **$\phi_{15}, \phi_{19}, \phi_{23}$ (`useful_frontier`)**: Open surface accessibility for $O_1, O_2, O_3$.

> **Why inactive colors matter**. Say yellow is closest to clearing. With a green piece in hand, the bot scores yellow as $O_1$. In the yellow branch of lookahead, that same cluster becomes the active color. The bot can now try every placement of the sampled yellow piece and see whether the green drop left room to finish the path.

---

## 4. The "Accidental Logic Gate" Clipping Breakthrough

Each raw feature $x_i$ is normalized to $[0.0, 1.0]$ via:

$$\phi_i = \text{clip}\left(\frac{x_i - \min_i}{\max_i - \min_i}, 0.0, 1.0\right)$$

I stumbled on this while setting the normalization bounds. Look at the very
first entry in `CLIPPED_BOUNDS`. I had set the upper bound for grains cleared
to **4**. How many grains does it take to get from one wall to the other?
At least **85**.

```python
CLIPPED_BOUNDS = [
    (0, 4),      # 0. cleared (Actual clears: 85 to 400+ grains)
    (0, 150),    # 1. max_height
    (0, 2000),   # 2. bumpiness
    (0, 2.0),    # 3. flow
    (0, 2.0),    # 4. bridge (sum of weighted spans)
    
    # Active Color
    (0, 85),     # 5. gap_active
    (0, 100),    # 6. gap_blockage (Floating sand receives offset of 1000+)
    (0, 20),     # 7. comp_count
    (0, 4000),   # 8. max_comp_size
    (0, 500),    # 9. exposed_pixels
    (0, 300),    # 10. useful_frontier
    (0, 85),     # 11. color_gaps
    
    # Inactive O1, O2, O3 (4 features each)
    (0, 85), (0, 100), (0, 4000), (0, 300),
    (0, 85), (0, 100), (0, 4000), (0, 300),
    (0, 85), (0, 100), (0, 4000), (0, 300),
]
```

### The Revelation: Linear Models vs. Non-Linear Clipping
* **`cleared` clipped at 4**: A true line clear eliminates 85 to 200+ grains. Because `max = 4`, any clear immediately saturates to $1.0$. This transformed `cleared` into a binary indicator function:
  $$\phi_0 \approx \mathbb{I}(\text{Did this move clear sand?})$$
* **`gap_blockage` clipped at 100**. If a color touches neither wall, the C scorer adds 1,000 to the distance to the nearer wall. That saturates the feature at 1.0. A color touching at least one wall has a value below 0.85 after normalization.

### Why Clipping Dominated
In comparative experiments over 20 generations of CMA-ES:
* **Linear Mode**. Fitness stayed below 15,000. With a bound of 2,000, a bridge value of 1,500 contributes 15 times as much as a value of 100 at the same weight.
* **Clipped Mode**. Exceeded 98,000 fitness. Once a feature reaches its upper bound, larger raw values contribute the same amount to the score.

I'd accidentally given the bot a way to ask **“Did I clear?”** Clearing 85
grains and clearing 200 grains both add about 4.80 to the score. The remaining
features can then help it choose between the two boards.

---

## 5. The Champion Weights

I trained 20 candidates per generation for 20 generations with an initial standard deviation of 1.0. I then fine-tuned for another 20 generations at 0.33. Both stages took under an hour on my laptop CPU. The weights below are rounded from `best_clipped_weights_run2.npy`.

```python
CHAMPION_WEIGHTS = [
    # --- Group 1: Board Geometry & Clear Signals ---
    4.7986,  #  0: cleared       -> MASSIVE REWARD: +4.80 to immediately complete lines
   -0.8765,  #  1: max_height    -> Penalty for high sand piles / top-out danger
   -2.0024,  #  2: bumpiness     -> Strong penalty for rough terrain (favors smooth flats)
    1.8665,  #  3: flow
   -3.1716,  #  4: bridge

    # --- Group 2: Active Color Growth & Anchoring ---
   -2.7891,  #  5: gap_active    -> Penalize remaining distance to clear
    1.9446,  #  6: gap_blockage
   -1.0931,  #  7: comp_count    -> Penalize fragmented confetti clusters
    0.3810,  #  8: max_comp_size -> Reward growing large unified color masses
   -2.1062,  #  9: exposed_pixels
   -2.5384,  # 10: useful_frontier
   -1.4736,  # 11: color_gaps    -> Penalize board-wide path deficits

    # --- Group 3: Inactive Background Color Preservation ---
    # O1 (Closest inactive color to completing a clear):
   -0.4735,  # 12: color_gaps    -> Defend O1's clearing path
   -0.6907,  # 13: gap_blockage  -> Avoid disrupting O1's wall anchoring
    1.4085,  # 14: max_comp_size -> Keep O1's largest cluster intact
   -2.1112,  # 15: useful_frontier

    # O2 (Second closest inactive color):
    2.6848, -0.6116,  2.8603,  1.1168,  # 16-19: Moderate background maintenance

    # O3 (Least developed inactive color):
    0.9314,  0.1398,  0.0483,  0.8156   # 20-23: Low priority background maintenance
]
```

---

## 6. System Architecture


```mermaid
flowchart TB
    subgraph Offline_Training ["1. Offline Optimization"]
        THW["train_heuristic_weights.py"]
        CMA["CMA-ES Optimizer"]
        MP["Multiprocessing Pool"]
        NPY["Saved Weights File: best_clipped_weights_run2.npy"]
        
        THW --> CMA
        CMA -->|"ask candidate weights"| MP
        MP -->|"tell fitness scores"| CMA
        CMA -->|"save best weights"| NPY
    end

    subgraph Live_Execution ["2. Live Player and Visualizer"]
        WB["watch_bot.py"]
        PYGAME["Pygame Window"]
        
        NPY -.->|"load weights"| WB
        WB --- PYGAME
    end

    subgraph Decision_Making ["3. Decision Layer"]
        PB["sandtris_parameterized_bot.py<br/>1-Ply Heuristic Bot"]
        LB["sandtris_lookahead_bot.py<br/>2-Ply Beam Search Bot"]
        
        WB -->|"direct mode"| PB
        WB -->|"lookahead mode"| LB
        LB -->|"calls feature extraction"| PB
        MP -->|"evaluates games"| PB
    end

    subgraph Game_Environment ["4. Game Environment"]
        ENV["sandtris_env_v10.py<br/>SandtrisEnv"]
        
        MP -.-> ENV
        WB -.-> ENV
        LB -.->|"env.clone()"| ENV
    end

    subgraph C_Engine ["5. Compiled C Engine"]
        SO["sandtris_c_core.so"]
        
        SIM["simulate_all_actions_combined"]
        PHYS["step_sand physics"]
        EVAL["evaluate_board"]
        
        SO --- SIM
        SO --- PHYS
        SO --- EVAL
    end

    ENV -->|"c_step_sand"| SO
    PB -->|"simulate_all_actions_combined"| SO
    SO -->|"returns EvalResult structs"| PB
```


```mermaid
sequenceDiagram
    autonumber
    participant WB as Watch Bot / Trainer
    participant LB as Lookahead Bot
    participant PB as Parameterized Bot
    participant C as C Core Engine
    participant ENV as Sandtris Env

    alt One-step mode
        WB->>PB: find_best_placement_parameterized(env, weights)
    else Color lookahead
        WB->>LB: find_best_placement_lookahead(env, weights, lookahead_mode="color")
        LB->>PB: extract_features(env, active_color)
    end
    
    PB->>C: simulate_all_actions_combined(world, actions)
    Note over C: Drops piece, settles sand, and evaluates components
    C-->>PB: Return EvalResult structs for all candidate actions
    
    PB->>PB: Normalize features and compute dot-product scores
    
    alt 1-Ply Mode
        PB-->>WB: Return best action directly
    else 2-Ply Beam Search Mode
        PB-->>LB: Return valid actions and features
        LB->>LB: Rank actions and sample four future pieces
        loop For each top candidate
            LB->>ENV: Clone env and step action
            loop For each of the four shared color and shape pairs
                LB->>PB: extract_features(future_env, next_color)
                PB->>C: simulate_all_actions_combined()
                C-->>PB: Results
                PB-->>LB: Return valid actions and features
                LB->>LB: Compute best score for the sampled piece
            end
        end
        LB-->>WB: Return best overall action
    end

    WB->>ENV: env.step(action)
    ENV->>C: c_step_sand(world)
    ENV-->>WB: obs, reward, done, truncated, info
    WB->>ENV: env.render()
```

---

## 7. File-by-File

### 1. `sandtris_c_core.c` / `.so` (C-core Engine)
The $150 \times 85$ board occupies 12.75 KB at one byte per grain.
* **Gravity Kernel (`step_sand`)**:
  * Scans bottom-up (`y = 148` down to `0`) so grains drop at uniform terminal velocity.
  * Implements $45^\circ$ diagonal sliding with parity alternation `((x + y + iter) % 2 == 0)` to eliminate directional drift.
  * Runs for up to 200 iterations with early exit when sand settles.
* **Component Labeling (`evaluate_board`)**:
  * Uses a static non-recursive stack (zero `malloc` calls during search).
  * Performs 4-way flood fill to label single-color connected components and detect wall-to-wall path clears.
* **Frontier & Sky Reachability (`evaluate_frontier_board`)**:
  * Flood-fills air from the sky row ($y=0$) into `air_mask` to ignore subterranean caves.
  * Computes target-facing useful frontiers and kinetic flow metrics.
* **Batch Master Simulator (`simulate_all_actions_combined`)**:
  * Receives all 68 candidate moves in flat arrays.
  * Simulates the drop, sand settlement, and evaluations in a single C invocation, returning populated `EvalResult` and `EvalFrontierResult` structs.

### 2. `sandtris_env_v10.py` (Gymnasium Environment)
Manages the canonical game state and exposes standard Gym APIs:
* Maintains the persistent $150 \times 85$ NumPy grid, active piece coordinates, color states, and step counts.
* Decodes discrete actions into column and rotation: `rot_idx = action // 17`, `block_col = action % 17`.
* `clone()` method creates deep copies of the environment state for lookahead tree search.
* Calls `_c_core.c_step_sand` for true in-game physical settlement.

### 3. `sandtris_parameterized_bot.py` (1-Step Decision Engine)
Converts raw simulation data into action decisions:
* Formulates candidate geometries for all 68 possible actions.
* Dispatches geometries to `simulate_all_actions_combined` via `ctypes`.
* Assembles the 24-dimensional feature matrix $\mathbf{\Phi}$ ($68 \times 24$).
* Normalizes features using `CLIPPED_BOUNDS`.
* Computes placement scores via dot product: $\mathbf{s} = \mathbf{\Phi} \mathbf{w}$.
* Returns $\arg\max(\mathbf{s})$.

### 4. `sandtris_lookahead_bot.py` (2-Step Beam Search Engine)
The [color search](#color-lookahead) and the original shape search both use a
beam of three actions. Each finalist gets a separate environment clone. A move
that ends the game receives a score of negative infinity. A future piece with
no valid placement contributes a penalty of one million to the sum.

The C scorer measures the settled board and counts grains that would clear.
The environment applies the clear before the next turn. These two paths can
differ in how they handle placements near the ceiling.

### 5. `train_heuristic_weights.py` (CMA-ES Evolutionary Trainer)
Manages the parallel evolutionary optimization pipeline:
* Spawns worker processes using `multiprocessing.set_start_method('spawn')` for safe C-library sharing.
* Evaluates 20 candidates per generation on three shared seeds, with a fresh set of seeds each generation.
* Tracks progress via `tqdm`, logging best and average generation fitness.
* Saves learned weights to `best_{mode}_weights_run{id}.npy`.

### 6. `watch_bot.py` (Visualizer)
The live Pygame frontend:
* Loads learned weights from `.npy` files.
* Supports one-step decisions and two-step shape or color lookahead.
* Prints steps, turns with a clear, and decision time. The timer excludes rendering and the live game step.

---

## 8. Benchmark Performance & Results

### Simulation & Search Latency

| Operation | Pure Python | C-Core (`sandtris_c_core.so`) | Speedup |
| :--- | :--- | :--- | :--- |
| **Single Move Physics & Settlement** | 29.4 ms | **0.22 ms** | **133x** |
| **All 68 Candidate Actions Evaluated** | 2,010 ms | **18.5 ms** | **108x** |
| **CMA-ES Generation Time (20 pop, 3 seeds)** | 62.5 minutes | **1.5 minutes** | **41x** |

### Lookahead timing

I timed both modes on copies of the same 30 boards, starting from game seed 731
and advancing with the color bot's decisions. Both used the Run 2 weights and
a beam of three. The color search used seed 321 for its sampled shapes.
The timings include search only and exclude rendering and the live game step.

| Search | Future batches per turn | Median decision time |
| :--- | ---: | ---: |
| Shape | 21 | 0.406 s |
| Color | 12 | 0.243 s |

Color lookahead was **1.67× faster** in this paired test. The earlier 0.84 s
and 0.25 s figures below come from separate gameplay runs.

### Survival and grains cleared

| Strategy / Agent | Steps survived | Total grains cleared |
| :--- | :--- | :--- |
| **Random Baseline** | $32 \pm 6$ | $0$ |
| **Traditional Handcrafted Heuristics** | $145 \pm 38$ | $210 \pm 85$ |
| **1-step Linear Heuristics (True Bounds)**| $180 \pm 45$ | $340 \pm 110$ |
| **1-step Clipped Bot (Gen 20)** | $1,000$ (capped) | $88,400$ |
| **1-step Clipped Bot (Uncapped)** | $4,850 \pm 420$ | $420,000+$ |
| **2-step shape lookahead** | **15,032+** | **1,400,000+** |
| **2-step color lookahead** | **200,000+** | — |

The two lookahead rows report individual runs. The earlier shape bot played
for roughly 3.5 hours at about 0.84 seconds per piece. The reported 200,000+
step run averaged about 0.25 seconds per piece. The original update reports
a 2.5× speedup. The local color search is the likely configuration for that
run. The screenshot gives a step count and timing, but the exact settings
and total grains cleared are unavailable.

---

## 9. Installation & Quickstart Guide

### Prerequisites
* GCC or Clang (supporting C99)
* Python 3.9+
* Required packages:

```bash
pip install numpy pygame gymnasium tqdm cma scipy
```

### 1. Compile the C-Core
Build the native library for your machine from the repository root.

```bash
# macOS / Linux
gcc -O3 -shared -fPIC sandtris_c_core.c -o sandtris_c_core.so
```

### 2. Watch the Trained Bot in Action
Run the interactive visualizer with the pre-trained champion weights (`best_clipped_weights_run2.npy`):

```bash
# One-step decisions
python watch_bot.py --mode clipped --run_id 2

# Original two-step shape lookahead
python watch_bot.py --mode clipped --run_id 2 --lookahead --lookahead_mode shape

# Two-step color lookahead
python watch_bot.py --mode clipped --run_id 2 --lookahead --lookahead_mode color
```

The viewer starts each game with a time-based seed. Color lookahead samples
shapes from a separate random generator. The printed game seed alone cannot
reproduce the 200,000-step run. The viewer uses the original Gymnasium physics.
The [browser duel](https://github.com/ardasklrgl/sand-tetris-duel) checks for clears during settlement and uses
its own seeded piece sequence.

### 3. Run Training From Scratch
These commands save new weights as Runs 3 and 4 so you can keep the supplied Run 2 weights.

```bash
# Train from scratch for 20 generations
python train_heuristic_weights.py --mode clipped --generations 20 --run_id 3

# Resume from Run 3 with a smaller initial standard deviation
python train_heuristic_weights.py --mode clipped --resume_from 3 --generations 20 --run_id 4
```

---

## 10. Repository Map

```
sandtrisRLnew/
├── sandtris_c_core.c              # Core C physics engine, BFS components & batch evaluators
├── sandtris_c_core.so             # Compiled shared library (generated via gcc)
├── sandtris_env_v10.py            # Gymnasium environment with canonical sand simulation
├── sandtris_parameterized_bot.py  # 1-ply feature extractor (24 features) & linear scorer
├── sandtris_lookahead_bot.py      # 2-ply Expectimax lookahead beam search engine
├── train_heuristic_weights.py     # Multiprocessing CMA-ES evolutionary training pipeline
├── watch_bot.py                   # Live Pygame viewer (supports 1-ply and lookahead)
├── best_clipped_weights_run2.npy  # Gen 40 fine-tuned champion weights (Run 2)
├── assets/                        # Gameplay demos
└── README.md                      # README
```
