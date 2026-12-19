"""The project's own pixel art as character maps (also inlined into the web page).
K outline, O body, D body shade, L belly, W eye white, P pupil, G cactus, H cactus light,
N cactus dark, B flyer body, R flyer wing, Y beak. '.' is transparent."""
import json

PAL = {"K": [40, 22, 30], "O": [255, 140, 50], "D": [214, 96, 34], "L": [255, 214, 150], "W": [255, 255, 255],
       "P": [30, 16, 24], "G": [62, 170, 120], "H": [120, 214, 156], "N": [30, 104, 84],
       "B": [150, 96, 220], "R": [208, 150, 255], "Y": [255, 200, 70]}

DINO_RUN_A = [
    "...........KKKKKKK..",
    "..........KOOOOOOOK.",
    "..........KOWPOOOOK.",
    "..........KOWWOOOOK.",
    "..........KOOOOOOOK.",
    "..........KOOOOKKKK.",
    "..........KOOOOOK...",
    "K........KOOOKKK....",
    "KK......KOOOOK......",
    "KOK....KOOOOOOKK....",
    "KOOK..KOOOOOODOK....",
    "KOOOKKOOOOOOOK.K....",
    ".KOOOOOOOOOOOK......",
    "..KOOOOOOOOODK......",
    "...KOOLLLLODK.......",
    "....KOLLLLDK........",
    ".....KOOODDK........",
    ".....KOK.KOK........",
    ".....KOK..KDK.......",
    ".....KOK...KK.......",
    ".....KOOK...........",
    ".....KKKK...........",
]
DINO_RUN_B = DINO_RUN_A[:17] + [
    ".....KOK.KOK........",
    ".....KDK.KOK........",
    ".....KK..KOK........",
    ".........KOOK.......",
    ".........KKKK.......",
]
DINO_JUMP = DINO_RUN_A[:17] + [
    ".....KOK.KOK........",
    ".....KOK.KOK........",
    ".....KOK.KOK........",
    ".....KOOKKOOK.......",
    ".....KKKKKKKK.......",
]
DINO_DEAD = [r for r in DINO_JUMP]
DINO_DEAD[2] = "..........KOPWPOOOK."
DINO_DEAD[3] = "..........KOWPWOOOK."
DINO_DEAD[4] = "..........KOPWPOOOK."
DINO_DUCK_A = [
    "................KKKKKKKKK.",
    "K.....KKKKKKKKKKOOOOOOOOOK",
    "KK..KKOOOOOOOOOOOOWPOOOOOK",
    "KOKKOOOOOOOOOOOOOOWWOOOOOK",
    "KOOOOOOOOOOOOOOOOOOOOOOOOK",
    ".KOOOOOOOOOOOOODOOOOKKKKKK",
    "..KOOOOLLLLLLLODKOOOOK....",
    "...KOOOLLLLLLODK.KKKK.....",
    "....KKOOOOODDDK...........",
    ".....KOK..KOK.............",
    ".....KOK...KDK............",
    ".....KOOK...KK............",
    ".....KKKK.................",
]
DINO_DUCK_B = DINO_DUCK_A[:9] + [
    ".....KOK..KOK.............",
    ".....KDK..KOK.............",
    ".....KK...KOOK............",
    "..........KKKK............",
]
FLY_UP = [
    "....KK..............",
    "...KRRK.............",
    "...KRRRK............",
    "....KRRRK.....KKK...",
    ".....KRRRKKKKKBBBK..",
    "..KKKKBBBBBBBBBWPKK.",
    ".KBBBBBBBBBBBBBBBKYY",
    "..KKKKBBBBBBBBBBKYY.",
    "......KKKBBBBBBKK...",
    ".........KKKKKK.....",
    "....................",
    "....................",
]
FLY_DOWN = [
    "....................",
    "....................",
    "..............KKK...",
    "......KKKKKKKKBBBK..",
    "..KKKKBBBBBBBBBWPKK.",
    ".KBBBBBBBBBBBBBBBKYY",
    "..KKKKBRRRKBBBBBKYY.",
    "......KRRRRKBBBKK...",
    ".....KRRRRK.KKK.....",
    "....KRRRK...........",
    "...KRRK.............",
    "....KK..............",
]

SPRITES = {"run_a": DINO_RUN_A, "run_b": DINO_RUN_B, "jump": DINO_JUMP, "dead": DINO_DEAD,
           "duck_a": DINO_DUCK_A, "duck_b": DINO_DUCK_B, "fly_up": FLY_UP, "fly_down": FLY_DOWN}


def check():
    for k, rows in SPRITES.items():
        ws = {len(r) for r in rows}
        assert len(ws) == 1, (k, [len(r) for r in rows])
        print(k, f"{len(rows[0])}x{len(rows)}")


if __name__ == "__main__":
    check()
    json.dump({"pal": PAL, "sprites": SPRITES}, open("sprites.json", "w"))
