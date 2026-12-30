# Steadier sheet directions for mesh-free 3D ink detection

By Wendy Tan.

> **Added after the submission (30 December 2026): a fast CUDA version, in [`fast/`](fast).** Same method, one command, 5.4 times as fast on a Tesla T4. See [Fast CUDA version](#fast-cuda-version). The program, numbers and pictures that were submitted are unchanged; the repository as it was submitted is the branch [`as-submitted-2026-12-29`](https://github.com/jwendyr/steady-mesh-free-ink/tree/as-submitted-2026-12-29), commit 354d169.

[Yupeng Tang's method](https://github.com/yupengtang/vesuvius-3d-ink) reads ink straight from the CT volume, without a mesh: it estimates the direction of the papyrus sheet in every crop, unrolls a stack of layers along it, and reads them with a 2D ink model. This is a small change to that method. It raised the score on PHerc1447, in a test run once. On three other scrolls it made no measurable difference, and both results are below. Nothing is trained, no mesh is used, and every scroll gets the same settings.

![PHerc0841: Yupeng Tang's released method, this change, public ink labels](figures/PHerc0841_all_tiles.png)

*All six scored tiles of the public PHerc0841 benchmark, one per column. This scroll was used to choose the settings. The ink panels are stretched from their own 2nd to 99.5th percentile.*

## The problem

The angle between his estimated sheet direction and a traced mesh, in degrees: mean over 48 crops of the median angle in each crop.

| | Yupeng Tang | steadier directions |
|---|---|---|
| PHerc0841 | 9.4 | 4.8 |
| PHerc0846A (flattened) | 24.2 | 12.3 |

## The change

1. The direction field is estimated at twice the scale and smoothed (Gaussian, 16 voxels), so the layers stay on one sheet.
2. Ink is read on a sharpened copy of the crop, with the fixed filter of [Xtardy/incrop-fast](https://github.com/Xtardy/incrop-fast). The sheets are still found on the original crop.

Neither part is new. Smoothing a structure tensor over a larger scale is a standard step, the filter is Xtardy's, and TriGeoInk3D also reads a sharpened volume. What this adds is the measurement of what the two do inside Yupeng Tang's method, and code that applies them to it.

## Results

ROC AUC of ink at the labelled surface, same reader (argus-v3) and same crops for both columns.

| Scroll | Role | Yupeng Tang | this change | difference |
|---|---|---|---|---|
| PHerc1447 | test, run once (4 windows, 100,000 points) | 0.838 | 0.857 | +0.019, 95% interval 0.008 to 0.027 |
| PHerc0306B, 0343, 0846B | second test, run once (61 places) | 0.861 | 0.861 | +0.001, 95% interval -0.019 to 0.019 |
| PHerc0841 | used to choose settings (3 segments) | 0.876 | 0.899 | +0.022 |
| PHerc0846A | used to choose settings (7 sheets) | 0.637 | 0.659 | +0.022 |

More than 20 variants were compared on PHerc0841 and PHerc0846A before this one was tested, so the two gains there are optimistic.

**First test, PHerc1447.** It is better in all four windows (0.850 to 0.865, 0.890 to 0.898, 0.856 to 0.874, 0.757 to 0.790). The interval resamples blocks of 600 x 600 pixels (5.2 mm, about one letter) within the windows. There are only 4 to 7 such blocks in a window, so it is rough, and it says nothing about other scrolls.

![PHerc1447 w058](figures/PHerc1447_w058_0.png)
![PHerc1447 w060](figures/PHerc1447_w060_0.png)

More: [w058, second window](figures/PHerc1447_w058_1.png), [w060, second window](figures/PHerc1447_w060_1.png).

**Second test, three other scrolls: the gain did not repeat.** Places, rules and one main method were fixed first. It used hand strokes on PHerc0306B, PHerc0343 and PHerc0846B (61 crops, one crop per place, no blending). Its main method was a larger variant, which adds the trained sheet model `scrollprize/winding_surface_model_v2` and a choice of sheet side. That variant did not pass.

| Mean AUC over the three scrolls | | difference to Yupeng Tang | 95% interval |
|---|---|---|---|
| TriGeoInk3D v3 | 0.863 | | |
| this change (secondary result) | 0.861 | +0.001 | -0.019 to 0.019 |
| Yupeng Tang | 0.861 | | |
| larger variant (main method of the test) | 0.853 | -0.008 | -0.026 to 0.010 |
| incrop-fast | 0.773 | | |

This change was better on two scrolls (0.884 against 0.869 on PHerc0306B, 0.870 against 0.849 on PHerc0846B) and worse on PHerc0343 (0.831 against 0.865). The hand strokes were drawn by people who were looking at the output of other ink models. One further crop was dropped for all methods because TriGeoInk3D failed on it.

**Added 30 December 2026: incrop-3d-ink's own test strip on PHerc1447.** Winding w058, 368,952 labelled pixels, scored as that project does it: the highest value within 4 voxels of the surface, all pixels together.

| Method | AUC | Source |
|---|---|---|
| this change | 0.855 | this work |
| Yupeng Tang | 0.837 | his method, run here |
| incrop-fast with sharpening (Xtardy) | 0.820 | its README |
| incrop-fast without sharpening | 0.811 | its README |

- The difference to Yupeng Tang's method is +0.017 (95% interval 0.008 to 0.030, blocks of 576 pixels, about one letter). There are only 10 such blocks, so it is rough.
- We do not have the output of the incrop versions on these pixels, so those differences have no interval. Our own score is uncertain by 0.785 to 0.913, which includes both of theirs: this is a higher score, not a proven win.
- The strip lies on PHerc1447 and overlaps the first test above, so it adds nothing about other scrolls. There the second test still stands: no gain.
- This change uses Xtardy's sharpening filter, so part of the credit is theirs.

## What to know before relying on it

- The gain is shown on PHerc1447 only. It is not shown to be general, and these tests do not show that this method is better than TriGeoInk3D.
- The two tests are not run the same way. The first blends overlapping crops, as the tool does; the second reads each place from one crop, because TriGeoInk3D takes about 5 minutes per crop. In a one-crop comparison on 37 places of PHerc1447 the gain was only +0.005 (0.836 to 0.841). We do not know how much of the missing gain comes from the protocol and how much from the scrolls.
- The main method fixed for the PHerc1447 test was also the larger variant. It passed its rule there (0.851, +0.013; the rule was +0.010). The simpler version above was named as a second result before that test and scored higher, so it is the one described here.
- Yupeng Tang chose his settings on parts of PHerc0841 and PHerc1447, including the same windings w058 and w060. This change keeps those settings, so both columns may be too high on these scrolls. PHerc1447 was new to our two changes, not to the method under them.
- On PHerc0846A two of the seven sheets carry the whole gain (0.684 to 0.802 and 0.608 to 0.727). Two rise by 0.002 or less, and three fall, by up to 0.05.
- On PHerc0846A the larger variant is better (0.729), but the training scrolls of its sheet model are not published, and PHerc0846A may be among them.

## Next test, fixed before it is run

The remaining hand-stroke places of the same three scrolls (217 places, same protocol, points and scoring; as many as fit in one session) will be read once, in the first days of January 2027. Its main method is the trained sheet model alone, without smoothing or sharpening, not the change described here. This change, Yupeng Tang's method, TriGeoInk3D v3 and incrop-fast are scored on the same places. The result will be added here whatever it is. It is blind to the places, not to the scrolls.

### Result, added 30 December 2026: the main method did not pass

The test was run once on 30 December, earlier than planned because a GPU became available. It was fixed to stop after 8 hours of TriGeoInk3D, so 172 of the 217 places were finished (70, 34 and 68 on the three scrolls; 35,004 points).

| Mean AUC over the three scrolls | | difference to Yupeng Tang | difference to TriGeoInk3D |
|---|---|---|---|
| larger variant (secondary) | 0.822 | +0.020 | +0.026 |
| this change (secondary) | 0.814 | +0.012 (95% interval 0.003 to 0.021) | +0.019 (0.003 to 0.035) |
| **sheet model alone (main method)** | 0.809 | +0.007 (-0.003 to 0.016) | +0.014 (-0.002 to 0.033) |
| Yupeng Tang | 0.802 | | |
| TriGeoInk3D v3 | 0.795 | | |
| incrop-fast | 0.639 | | |

| | PHerc0306B | PHerc0343 | PHerc0846B |
|---|---|---|---|
| this change | 0.756 | 0.823 | 0.862 |
| Yupeng Tang | 0.752 | 0.814 | 0.840 |
| TriGeoInk3D v3 | 0.747 | 0.822 | 0.817 |

- The main method is better than incrop-fast only. Against Yupeng Tang's method and TriGeoInk3D the result is open.
- The change described here is above both in this test, but it was not the main method, so this is a hint and not a proof. In the second test, on other places of the same scrolls, its difference to Yupeng Tang's method was +0.001.
- Most of its gain comes from PHerc0846B. Without that scroll it is +0.007 (-0.005 to 0.019) over Yupeng Tang's method and +0.005 (-0.014 to 0.025) over TriGeoInk3D. Many of the hand strokes on PHerc0846B were probably drawn over the map of another ink model, so that scroll is the weakest evidence.

## Use

```
git clone https://github.com/yupengtang/vesuvius-3d-ink && git -C vesuvius-3d-ink checkout ed4f05e
# install it and fetch argus-v3 as its README says, then for example:
python steady_volume.py vesuvius-3d-ink \
  s3://vesuvius-challenge-open-data/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0 \
  vesuvius-3d-ink/umbilicus/umb_PHerc1447.json out.zarr \
  --reader vesuvius-3d-ink/weights/argus-v3.pth --um 8.64 --z 13000:14500
```

All other arguments and the output are those of his `ink3d_volume.py`.

Checked from a fresh clone on real CT: one block of 128 x 128 x 128 voxels of PHerc1447 (z 13568, y 2688, x 2688) took 8 minutes on 4 CPU cores with `--device cpu` and agrees with the output scored above (correlation 0.99996, mean difference 0.3 of 255). The scores come from the same method run on a GPU in a notebook; this script itself has not been run on a GPU yet.

## Fast CUDA version

Added 30 December 2026. The folder [`fast/`](fast) holds the same method as a program of its own: the borrowed code is included, the ink reader is downloaded on the first run, and the mathematics is written for the GPU.

```
git clone https://github.com/jwendyr/steady-mesh-free-ink && cd steady-mesh-free-ink/fast
pip install -r requirements.txt -c constraints.txt
python ink3d.py PHerc1447 out.zarr --z 13000:14500
```

Whole program on 90 crops of PHerc1447, loading and reading the CT over the network included:

| | Tesla T4 | A10 |
|---|---|---|
| the original mathematics (`--reference`) | 9 min 47 s | 2 min 42 s |
| fast | 1 min 48 s | 1 min 3 s |
| fast, every sheet read once (`--quick`, slightly different output) | 1 min 12 s | 44 s |

These are times after a first run, which compiles and takes 2 min 23 s on the T4 and 1 min 39 s on the A10. The output of the fast version is practically the same: correlation 0.9999 with the original mathematics, largest difference 7 of 255. The scores on this page come from the original code. The labelled windows of PHerc1447 were scored with the fast version too and give the same 0.857; the other scrolls were not repeated.

To check it on your own machine, run `python check.py cuda`, or run the program again with `--reference` and compare the two outputs. What was made faster, and all measurements, are in [fast/README.md](fast/README.md). The same program is also kept as a separate repository, [fast-mesh-free-ink](https://github.com/jwendyr/fast-mesh-free-ink).

## Credits

- Yupeng Tang: the method and code this builds on (MIT)
- Xtardy and Jamie McAllister: [incrop-fast](https://github.com/Xtardy/incrop-fast), sharpening filter (MIT)
- ruiconte: argus-v3, the ink reader
- laoniandisko: [TriGeoInk3D v3](https://github.com/laoniandisko/atlas-ink-3d), compared here (MIT)
- [HercuLabels](https://github.com/daviddemeij/herculabels) (Dreamskid), with hand strokes by Chen & Chen, Nieuwlaar and VSkinox (the VSkinox part is CC BY-NC): the second test
- YoussefMoNader: PHerc1447 labels (CC BY-NC 4.0), used for scoring and figures
- jeff-j-chen, HercUeNet: PHerc0846A labels
- ToukoUrsin: scripts that prepare the test points; DeepakEz: the PHerc0841 surface benchmark
- Vesuvius Challenge: CT data, PHerc0841 labels, sheet model

## Licence

The code is MIT; the parts of others in `fast/` keep their own notices, and the umbilicus files there are CC BY-NC 4.0. The figures are made from Vesuvius Challenge open data and show ink labels, those of PHerc1447 by YoussefMoNader; the figures are CC BY-NC 4.0.
