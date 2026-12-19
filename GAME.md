# The game

A dinosaur-runner clone written for this project (`game.py`). No code, sprites or constants from Google's game.

Everything is integer arithmetic at 60 frames per second. Positions are fixed-point with 4 fractional bits (1 px = 16 units), so the Python and JavaScript versions agree exactly.

## Track and speed

| constant | value |
|---|---|
| frame rate | 60 fps, one decision per frame |
| visible track | 320 px |
| start speed | 3 px/frame (48 units) |
| top speed | 6.5 px/frame (104 units) |
| speed-up | +1 unit/frame every 128 frames |
| time to top speed | 7,168 frames (1:59.5) |
| "beats the game" | reach top speed, then 10 minutes (36,000 frames) at top speed: survive to frame **43,168** (12:00) |

## The dino

| constant | value |
|---|---|
| hitbox left edge | x = 24 px |
| standing / in the air | 18 × 22 px |
| ducking (on the ground) | 26 × 13 px |
| take-off speed | 5 px/frame (80 units) |
| gravity | 5 units/frame² (0.3125 px/frame²) |
| holding duck in the air | gravity × 3 (fast fall) |
| jump | 32 frames in the air, peak 42.5 px |

Each frame the player chooses one of: **nothing**, **jump** (only does something on the ground), **duck** (on the ground: duck for this frame; in the air: fast fall for this frame).

Order of a frame: apply the action and move the dino (`y += vy`, then `vy -= gravity`, land at `y ≤ 0`); move every obstacle left by the current speed; drop obstacles that left the screen; spawn new ones; check for a collision (axis-aligned rectangles, strict overlap).

## Obstacles

| obstacle | size (w × h, px) | underside above ground |
|---|---|---|
| small cactus × 1–3 | 8n × 17 | 0 |
| large cactus × 1–3 | 12n × 25 | 0 |
| flyer, low | 20 × 12 | 2 px: jump it |
| flyer, mid | 20 × 12 | 15 px: duck under it (or jump it) |
| flyer, high | 20 × 12 | 24 px: a standing dino runs under it |

- Before 4.25 px/frame: small and large cactus groups, equally likely.
- From 4.25 px/frame: small 2/5, large 2/5, flyer 1/5 (low, mid, high equally likely).
- The gap after an obstacle is a uniform whole number of frames in [36, 80] times the speed when it spawned.
- The first obstacle starts at x = 360 px. A new obstacle spawns when its start comes onto the 320 px track.

## Randomness

One mulberry32 generator (32-bit, seeded with the level number) draws, per obstacle: type, group size or flyer height, and gap. The level depends only on the seed, never on the player, so a seed is the same level in Python and in the browser.

## Inputs the AI sees (`observe`)

The "next obstacle" is the first one whose right edge is still right of the dino's left edge.

| name | meaning | scale |
|---|---|---|
| dx | from the dino's front (x = 42 px) to the obstacle's left edge | ÷ 100 px |
| w | obstacle width | ÷ 20 px |
| h | obstacle height | ÷ 20 px |
| elev | height of its underside above the ground | ÷ 20 px |
| speed | current speed | ÷ 4 px/frame |
| y | dino's feet above the ground | ÷ 20 px |
| vy | dino's vertical speed (up is positive) | ÷ 5 px/frame |

Outputs: two numbers. Jump if the first is > 0; otherwise duck if the second is > 0; otherwise nothing.

## Beatable?

`oracle.py` checks every level exactly: forward reachability over all the dino's states with full knowledge of the level. Results are in `FINDINGS.md`.
