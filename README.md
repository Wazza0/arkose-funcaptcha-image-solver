# Arkose FunCaptcha solver

This was the first time I'd ever trained a model. The repo is a small Python library that handles two variants of Arkose Labs' FunCaptcha image challenges, and it ended up at around 100% accuracy on live traffic, which surprised me more than anyone.

The two variants are rockstack, where you get six tiles of objects alongside a target number and have to click the tile with that many objects, and orbit, where five tiles each show arcs around a yellow anchor and you click the tile where the prompt's character icon sits on the arc with the prompt's digit.

## Use it

```python
from solver import solve, load_models

models = load_models("./models")
result = solve("frame.png", game="rockstack", models=models)

print(result)
# {
#   "cell_index": 2,
#   "click": (500, 100),
#   "confidence": 0.84,
#   "game": "rockstack",
#   "n_cells": 6,
# }
```

You can also run it as a one-shot from the shell, which is handy for sanity-checking that a captured frame parses cleanly.

```bash
python -m solver.solve --image frame.png --game rockstack --models ./models
```

The orbit variant runs on a pure OpenCV pipeline and needs no trained weights at all, so cloning the repo gets you a working orbit solver immediately. The rockstack variant is where the ML lives. It needs two checkpoints in the models directory, `rockcount_v5.pt` for object counting and `target_digit_v1.pt` for reading the prompt digit. You can train your own using this repo

## Takedown

This was originally written for Amazon UK's `/ap/register` flow, which uses FunCaptcha as part of its bot defence. If you're at Arkose Labs or Amazon and want this repository taken down, open an issue or email me directly and it'll be gone within 24 hours. You don't need to send a DMCA notice.

MIT licensed. See `LICENSE` and `NOTICE.md`.
