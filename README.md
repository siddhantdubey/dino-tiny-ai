# dino-tiny-ai: an AI that beats the dinosaur game with 3 numbers

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/siddhantdubey/dino-tiny-ai/blob/main/train.ipynb)

<img src="media/play.gif" width="360" align="right" alt="The 3-number AI playing">

How small can an AI be and still beat the dinosaur game? **3 numbers:**

```
jump if  18·speed − 31·dx − 4 > 0        (it never ducks)
```

`dx` is the distance to the next obstacle, `speed` is the game speed. In pixels: jump when the obstacle is closer
than 14.5 × speed − 12.9 px. It beat **100 out of 100 unseen levels**, then **30,000 more with 0 crashes**.
Beating a level means reaching top speed (2:00) and then surviving 10 more minutes at top speed.

It was trained with neuroevolution (CMA-ES) in a dinosaur-runner clone written for this project (`game.py`, rules in
[GAME.md](GAME.md)). No code, sprites or constants from Google's game.

## Train your own in Colab

Open **[train.ipynb](train.ipynb)** in Colab (badge above) and press Runtime → Run all. In a couple of minutes on the free
CPU it evolves its own 3 numbers, tests them on 1,000 unseen levels against the one-constant rule, and shows it
playing. The notebook in this repo is saved with the outputs of a real run.

Or locally:

```bash
pip install -r requirements.txt
jupyter notebook train.ipynb
python evolve.py --arch lin --inputs dx,speed --init inits/jump_dx-speed.json --freeze-zeros --pop 48 --stop-perfect --minutes 5
```

## Results

| policy | numbers | unseen levels beaten |
|---|---|---|
| "jump when the obstacle is closer than 11 × speed" (best 1-constant rule) | 1 | 713 / 1,000 |
| best linear rule with 2 numbers (every pair tried exhaustively) | 2 | 73 / 100 (train levels) |
| **the AI: dx, speed and a bias** | **3** | **100 / 100 test, 30,000 / 30,000 stress** |
| same 3 numbers as 6-bit integers (3 bytes) | 3 | 100 / 100 test, 30,000 / 30,000 stress |
| 1×4 network, all 7 inputs | 42 | 100 / 100 |
| 2×32 network, all 7 inputs | 1,378 | 100 / 100 |

- **One constant can't work.** At the starting speed a triple cactus leaves a window of about 4 frames, which needs
  a small k; high flyers at speed need a large one. The third number (the −4) is the offset that satisfies both.
- **You don't strictly need an AI.** A hand-written rule with 2 constants, "jump when closer than 20.5 × speed − 35 px",
  also beats 100/100 and 10,000/10,000. It's the same rule with different constants; CMA-ES found its version in
  under a minute.
- **Bigger bought nothing.** Every network that could read `dx` and `speed`, from 3 numbers to 1,378, beat 100/100.

Full results, test-set discipline and caveats: [FINDINGS.md](FINDINGS.md). Every rung: [LADDER.csv](LADDER.csv).

![The size ladder](ladder-chart.png)

## Files

| file | what it does |
|---|---|
| `train.ipynb` | the Colab notebook: train, test, watch |
| `game.py` | the game (numba, integer physics, levels from a seed) and fast batched evaluation |
| `evolve.py` | CMA-ES neuroevolution for any size (`--arch lin`, `1x4`, `2x32`…; respawn fitness by default) |
| `prune.py`, `quant.py` | shrink a net weight by weight; integer quantization |
| `handrules.py`, `exhaustive2.py`, `window.py`, `oracle.py` | hand-written rules, the 2-number search, jump windows, exact solvability check |
| `final_eval.py`, `results/ledger.jsonl` | the one-shot test gate and every evaluation it recorded |
| `render.py`, `make_videos.py`, `art/` | pixel-art renderer (`python make_videos.py play smallest.json 134`, needs ffmpeg) |
| `smallest.json`, `LADDER.csv`, `FINDINGS.md` | the winner, every rung, the full results |

MIT license.
