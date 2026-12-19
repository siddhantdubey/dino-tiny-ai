# Findings: how small can an AI be and still beat the dinosaur game?

**"Beats the game"** means reaching top speed (frame 7,168, about 2:00), then surviving 10 more minutes at top speed (frame 43,168), on each of 100 held-out levels. The game is my own clone (`GAME.md`): integer physics at 60 fps, cactus groups of 1–3, flyers at three heights, speed ramping from 3 to 6.5 px/frame.

All networks were trained with neuroevolution (CMA-ES) on CPU.
- **Training seeds:** 0–99,999 (hand-rule constants tuned on 0–999).
- **Model selection:** 100,000–100,999.
- **Test:** 200,000–200,099. A candidate is scored there only after 1,000/1,000 on selection, and only once (`results/ledger.jsonl` has every evaluation).
- **Stress:** 300,000–329,999, touched only at the end.

## Headline: this AI is 3 numbers. It beat 100 out of 100 unseen levels. So does a hand-written rule with 2 constants.

```
jump if  18·speed − 31·dx − 4 > 0        (it never ducks)
```

- `dx` is the distance from the dino's front to the next obstacle, in px ÷ 100. `speed` is px per frame ÷ 4.
- In pixels: **jump when the next obstacle is closer than 14.5 × speed − 12.9 px.**
- The three numbers are 6-bit integers. The policy only reads the sign of the sum, so no scale is stored: 18 bits, **3 bytes**.

| check | result |
|---|---|
| Test, 100 unseen levels × 12 minutes | **100 / 100** |
| Stress, 30,000 more unseen levels × 12 minutes | **30,000 / 30,000 beaten, 0 crashes** |
| Size | 3 numbers: 12 B float32, 3 B int8, **3 B as 6-bit integers** (the version above) |

- **The comparison is the story.** A hand-written `if` with 2 constants, "jump when the obstacle is closer than 20.5 × speed − 35 px", also went 100/100 on test and 10,000/10,000 on stress. It is the same rule with different constants. CMA-ES found the AI's version in under a minute; a person can write it down.
- **The obvious 1-constant rule is not enough.** "Jump when the obstacle is within k × speed" (best k = 11) beats only 71% of levels: 713/1,000 held-out, 7,425/10,000 stress. A 2-number net of the same shape (no bias) gets exactly the same 713/1,000. Finding 3 explains why one constant can't work.
- **Fine print.** "Beat every level tried" is not "can't lose". The stress row is a count of crashes on levels nothing was tuned on.

---

### 1. The ladder: 3 numbers win; nothing with 2 does

Held-out = the 1,000 selection levels, full 12-minute runs. Every policy that beat all 1,000 was then tested once on the 100 test levels. `LADDER.csv` has bytes at each format, sources and trainers.

| policy | numbers | held-out (of 1,000) | test (of 100) | stress crashes |
|---|---|---|---|---|
| linear, 2 numbers (dx, speed, no bias) | 2 | 713 | not tested | 2,575 / 10,000 |
| linear, dx + bias only | 2 | 0 | not tested |  |
| linear, 3 numbers (dx, speed, bias) **(winner, float32)** | 3 | 1,000 | 100 | 0 / 30,000 |
| linear, 3 numbers, int8 | 3 | 1,000 | 100 | 0 / 10,000 |
| linear, 3 numbers, 6-bit | 3 | 1,000 | 100 | 0 / 30,000 |
| linear, 3 numbers, 5-bit | 3 | 934 | not tested |  |
| linear, 3 numbers, 4-bit | 3 | 987 | not tested |  |
| linear, 3 numbers (replicate run) | 3 | 1,000 | 100 | 0 / 10,000 |
| linear, dx+w+speed+bias | 4 | 1,000 | 100 | 0 / 10,000 |
| linear, dx+elev+speed+bias | 4 | 1,000 | 100 |  |
| linear, dx+w+elev+speed+bias | 5 | 1,000 | 100 |  |
| linear, 16 slots, all 7 inputs | 16 | 1,000 | 100 | 0 / 10,000 |
| linear, pruned 16 → 5 | 5 | 1,000 | 100 | 0 / 10,000 |
| 1x4, all 7 inputs | 42 | 1,000 | 100 | 0 / 10,000 |
| 1x4, pruned 42 → 20 | 20 | 1,000 | 100 | 0 / 10,000 |
| 1x2, all 7 inputs | 22 | 1,000 | 100 | 0 / 10,000 |
| 2x8, all 7 inputs | 154 | 1,000 | 100 | 0 / 10,000 |
| 2x32, all 7 inputs | 1378 | 1,000 | 100 |  |

- **2 numbers: ruled out exhaustively for linear rules.** `exhaustive2.py` tried every pair of the 16 slots of a linear net (7 inputs + bias, for jump and for duck) at every direction on a 0.25° grid: **172,320 candidates on 100 train levels. The best beat 73.** That best one is `dx` vs `speed` with no bias, i.e. the obvious 1-constant rule. A tanh network with only 2 nonzero numbers reduces to the sign of a linear function of at most 2 slots (tanh keeps sign), so this covers tiny networks too.
- **More than 3 numbers buys nothing measurable.** Every net trained with `dx`, `speed` and a bias beat 1,000/1,000 and then 100/100, from 4 numbers up to a 2×32 network (1,378 numbers).
- The 2×32 needed about 10 minutes of CMA-ES (population 24); the first attempt (population 48) didn't finish 10 generations in 12 minutes while the machine was overloaded. Bigger nets cost more search for the same result.

### 2. You don't need an AI: a hand-written rule ties it

| rule | constants | held-out (of 1,000) | test (of 100) | stress (of 10,000) |
|---|---|---|---|---|
| jump if dx < 11·speed (the obvious rule) | 1 | 713 | not tested (failed gate) | 7,425 beaten |
| **jump if dx < 20.5·speed − 35** | **2** | **1,000** | **100** | **10,000 beaten** |
| ignore high flyers, duck under mid flyers, jump the rest when dx < 8.25·speed | 1 (+ hand logic) | 1,000 | 100 | 10,000 beaten |

- Constants were tuned on train levels 0–999 and taken from the **middle** of the range that worked (`tools_center_handrules.py`), not its edge. The 2-constant rule works across a wide band: k from 13.5 to 24 with a matching c.
- The AI's constants (k 14.5, c 12.9) sit near the low end of that band. A replicate CMA run found (23.7, 48.2), near the high end. Both went 100/100 on test.

### 3. Why one constant fails and two work: the start and the high flyers pull opposite ways

`window.py` computes, with the real game code, every take-off distance that clears each obstacle (dx on the frame the jump is chosen):

| obstacle | at 3 px/frame | at 6 px/frame |
|---|---|---|
| triple large cactus | 15–30 px | 30–114 px |
| single large cactus | 15–54 px | 30–138 px |
| mid flyer (jumped) | 18–43 px | 36–124 px |
| high flyer | ≥ 30 px (land first, run under) | ≥ 60 px |

- At the start speed a triple large cactus leaves a 15 px window: about **4 frames**.
- A rule `dx < k·speed` jumps within the last `speed` px before `k·speed`:
  - High flyers need k ≥ 11. The dino must jump early enough to land before reaching them; otherwise it jumps into them.
  - The triple cactus at the start needs 3k ≤ 30, so k ≤ 10.
  - No k does both. In 300 held-out levels the 2-number net crashed 88 times: 81 into triple large cacti in the first 3 seconds, 7 into high flyers.
- A constant offset fixes it: `k·speed − c` is small at 3 px/frame and large at 6.5. That offset is the AI's third number (−4).

### 4. Pruning vs. direct evolution: the opposite of Flappy

- **Direct evolution found the smallest winner.** A linear rule on `dx`, `speed` and a bias went 500/500 on the train check within a minute, in both runs.
- **Pruning got stuck at 5.** Starting from a perfect 16-number linear net, greedy one-at-a-time pruning (`prune.py`) removed the bias **first** (it was the smallest weight), then went down to 5 numbers (`dx, w, h, elev, speed`, no bias). There it stopped: no single zeroing kept 1,000/1,000 (best 189/200).
  - That 5-number net also went 100/100 on test. It makes up for the missing bias with obstacle width and height.
  - A pruned 1×4 net stopped at 20 numbers (also 100/100).
- In Flappy, pruning found the 13-number net that direct evolution couldn't. Here it's the reverse. This game's solution is a straight line in a 2-input space, which CMA finds immediately, while greedy pruning throws away the smallest weight even when it's the one that matters.

### 5. Quantization: 6 bits is enough to win; 15 to play identically

For the 3-number rule (plain rounding; no scale stored, because only the sign of the sum matters):

| format | numbers | size | held-out (of 1,000) | test (of 100) | stress |
|---|---|---|---|---|---|
| float32 | −0.854, 0.507, −0.119 | 12 B | 1,000 | 100 | 30,000 / 30,000 |
| int8 | −127, 75, −18 | 3 B | 1,000 | 100 | 10,000 / 10,000 |
| **6-bit** | **−31, 18, −4** | **3 B** (18 bits) | **1,000** | **100** | **30,000 / 30,000 beaten, 0 crashes** |
| 5-bit | −15, 9, −2 | 2 B | 934 | not tested | |
| 4-bit | −7, 4, −1 | 2 B | 987 | not tested | |

- **"Plays identically" is a much stricter bar.** Taking the same action on every frame of 200 full train runs needs **15-bit** integers (6 B). Rounding moves the jump threshold by a fraction of a pixel, so some jumps start a frame earlier or later. Those runs still win; they just aren't frame-for-frame the same game.
- 5-bit does worse than 4-bit: its rounding happens to put the threshold just outside the triple-cactus window at the start speed.

### 6. Which inputs matter: distance and speed, nothing else

| inputs (jump only, + bias) | numbers | held-out (of 1,000) |
|---|---|---|
| dx | 2 | **0** (crashes within seconds) |
| dx, speed (no bias) | 2 | 713 |
| **dx, speed** | **3** | **1,000** |
| dx, w, speed | 4 | 1,000 |
| dx, elev, speed | 4 | 1,000 |
| dx, w, elev, speed | 5 | 1,000 |
| all 7 (dx, w, h, elev, speed, y, vy), 16-slot linear | 16 | 1,000 |

- Obstacle width, height and elevation, and the dino's own height and vertical speed, are not needed.
- **Ducking is never needed.** Every winning linear rule leaves the duck output at zero. A jump at the right distance clears mid flyers; high flyers are passed by landing first and running under them.

---

## Methods and caveats

**Training signal.** CMA-ES on a respawn fitness: a crash turns that obstacle into a ghost and play continues, so fitness = crashes per 6,000-frame stretch (half from the start, half from top speed). Plain survival fitness never got past the second obstacle: the 4-frame window at the start makes it a needle. The policy reads only output signs, so each output column is normalised to unit length inside the fitness; without that, sigma drifted.

**Test-set discipline.** The rule was written down before any test evaluation: test only after 1,000/1,000 on selection, once per candidate. `final_eval.py` enforces it with a ledger (`results/ledger.jsonl`) and refuses a second test. Every policy that reached the gate passed; none was changed after its test score. The rounded versions are separate candidates and went through the same gate.

**Is the game beatable?** `oracle.py` does exact forward reachability over every dino state with full knowledge of the level: 10/10 train levels survivable to frame 43,168. The 3-number rule then beat every level it was tried on, which settles it in practice.

**The browser port** (the JavaScript version that plays on the web) was checked against `game.py` frame by frame: 108,171 snapshots of the full state, every obstacle and all 7 inputs. They include random-action episodes with ducks, fast falls and crashes, and three full 12-minute runs of the 3-number AI with its actions computed independently in each language. 0 mismatches. The JS version also plays the AI on 200 levels: 200/200, same as Python.

**Limits.**
- One shared machine (load up to 30 from other jobs). Runs of 1–12 minutes, 1–2 seeds per rung. "Not found" means not found within that budget, except the 2-number result, which is exhaustive on a 0.25° grid.
- This game is easy for a rule: the AI only has to time one action against a distance that scales with speed. I froze the game constants before trying any policy and did not change them after the hand rule won.
- Results hold for this clone's constants. A game whose flyers move at their own speed (as in Chrome) or with a higher top speed could need more.

**Bugs found and fixed:** a spawner bug that let the track go empty (found because the oracle said no level was beatable); numba's on-disk cache silently running stale code in modules that import `game.py`.
