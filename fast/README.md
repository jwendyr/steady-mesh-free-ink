# Fast mesh-free 3D ink

By Wendy Tan. Builds on the work of [Yupeng Tang](https://github.com/yupengtang/vesuvius-3d-ink), [Xtardy](https://github.com/Xtardy/incrop-fast) and ruiconte (argus-v3).

This program reads ink straight from the CT volume of a scroll, without a segmentation or a mesh. It is the method of the [repository around this folder](../README.md), with two things added:

- **One command.** All code is in this folder, and the ink reader is downloaded and checked on the first run.
- **Faster mathematics with the same output.** The borrowed code is included and sped up too.

This is about speed and use, not about better ink. How well the method finds ink, where it helps and where it does not, is written in [the main README](../README.md).

This folder was added on 30 December 2026, after the December submission. The same program is also kept as [fast-mesh-free-ink](https://github.com/jwendyr/fast-mesh-free-ink); the numbers below were measured there.

## Use

Linux, Python 3.12 or newer. An NVIDIA GPU is strongly recommended; `--device cpu` works without one.

```
git clone https://github.com/jwendyr/steady-mesh-free-ink && cd steady-mesh-free-ink/fast
pip install -r requirements.txt -c constraints.txt
python ink3d.py PHerc1447 out.zarr --z 13000:14500
```

`--list` shows the 16 scrolls that are ready to run. Any other uint8 zarr works with its address, `--umbilicus` and `--um`. The CT is read from the Vesuvius Challenge open data while the program runs. The output is `out.zarr/0`, uint8, 255 = ink, on the voxel grid of the CT. The same command continues a run that was stopped. `--z`, `--y`, `--x`, `--device`, `--shard` (one process per GPU) and `--column 4` (GPUs under 24 GB) work as in Yupeng Tang's program.

Two switches bring back the earlier versions, to compare (`--quick` is described under Speed): `--reference` uses the slower mathematics, and `--original` leaves out the steadier directions and the sharpening. Both together are Yupeng Tang's method.

## Speed

Seconds for one crop of 256 x 256 x 256 voxels, mean of two crops of PHerc1447, on 4 cores of an Intel Xeon (2.1 GHz, AMX), PyTorch 2.16, after the reader is compiled (about 25 seconds, once).

| | seconds per crop | |
|---|---|---|
| `--reference` | 42.6 | |
| fast, full precision | 35.0 | 1.2 times as fast |
| fast, bfloat16 (the default where the processor has it) | 20.8 | 2.0 times as fast |

**On a GPU** (30 December 2026, PyTorch 2.14.1 with CUDA 13.0, one GPU and 4 CPU cores): the whole program on 90 crops of PHerc1447, model loading and reading the CT over the network included.

| | Tesla T4 (16 GB) | A10 (24 GB) |
|---|---|---|
| `--reference` | 9 min 47 s | 2 min 42 s |
| fast, very first run, which compiles | 2 min 23 s | 1 min 39 s |
| fast, later runs | 1 min 48 s, 5.4 times as fast | 1 min 3 s, 2.6 times as fast |
| `--quick`, later runs | 1 min 12 s, 8 times as fast | 44 s, 3.7 times as fast |

On a long run the start hardly counts. Seconds per crop over the last 60 of these crops: 6.4, 1.0 and 0.6 on the T4, and 1.7, 0.5 and 0.3 on the A10, for `--reference`, fast and `--quick`.

**`--quick`** reads every sheet once, where the method reads it twice, the second time upside down, and averages the two. The output is not the same: correlation 0.987 with the full one. We measured what that costs on the four labelled windows of PHerc1447 that steady-mesh-free-ink reports: area under the curve 0.8567 against 0.8570, difference 0.000 (95% interval -0.005 to 0.005, blocks of 200 pixels). That is one scroll, so it is off unless you ask for it. Reading fewer of the overlapping crops was tried as well and left out: half of them lost 0.008 (0.004 to 0.012), a quarter of them lost 0.06.

An earlier version of the same day, without the improvements to surfaces, reading ahead and start, on an RTX 2080 SUPER (8 GB, Windows with WSL2, `--column 4`, 90 crops, second of two runs): `--reference` 5.0 seconds per crop, fast 1.7, start included; `--original --reference` 4.4, `--original` 1.8. The two runs of one setting differed a lot (fast: 3.1 and 1.7), because the CT is read over the network. At most 6.5 GB of GPU memory was in use. These runs had the same corrections as below, except that the precision setting was replaced by a valid one instead of removed.

The version of 29 December stopped with an error on every NVIDIA GPU (a precision setting that PyTorch refuses). This was corrected on 30 December, together with the sheet directions of `--original --reference`, whose solver asked for 66 GB of GPU memory and now runs on the CPU.

## What was made faster

| Step | Before | Now |
|---|---|---|
| Sheet directions | iterative eigenvalue solver on the CPU, in double precision, also when everything else is on the GPU | closed-form solution for symmetric 3 x 3 matrices, on the same device (2.5 to 1.0 seconds for the whole direction step on the CPU) |
| Blur before it | at full resolution, then halved | blur and halving in one strided pass per axis, which gives the same sums |
| Structure tensor | nine entries, one of the two scales computed twice | six different entries, each scale once |
| Ink reader | bfloat16 on every GPU, also those that only emulate it | compiled by PyTorch, channels-last, in the half precision the hardware has: bfloat16, or float16 on older GPUs such as the T4 |
| Sheet surfaces | 240 steps of conjugate gradients per crop, thousands of small GPU calls | the same steps, compiled five at a time (133 to 21 milliseconds per crop on the A10, 165 to 27 on the T4) |
| Places to read, grey scale, writing back | many full-size intermediate arrays | compiled into single passes; voxels without data are no longer picked out one by one |
| Volume sweep | every crop copied to the GPU, though neighbours share most voxels; one layer read ahead | each layer copied once; two layers and the start of the next column read ahead |
| Start | compiles on every machine restart | compiles while the first CT arrives, and keeps the result in `~/.cache/fast-mesh-free-ink` |

About 80% of the time is now the reader network itself, on every machine we tried, so that sets the limit. We tried TensorRT on the A10 (no faster than the compiled reader) and five other ways to arrange its three-dimensional convolutions (none faster).

## Is the output the same?

Compared with `--reference` on the same two crops. Ink runs from 0 to 1.

| | full precision | bfloat16 |
|---|---|---|
| mean difference | 0.0001 or less | 0.0005 or less |
| 99.9% of the voxels differ by less than | 0.005 | 0.008 |
| voxels that differ by more than 0.02 | 1 in 40,000 or fewer | 1 in 40,000 or fewer |

The few larger differences, up to 0.7, are single voxels. We think they lie where two neighbouring sheet surfaces touch, so that rounding decides which one a voxel belongs to, but have not proved it. The sheet directions agree to 0.001 degrees wherever their confidence is above 0.01. `python check.py` repeats the direction test on a synthetic crop, without any download, and tries the compiled reader; `python check.py cuda` does so on the GPU.

**Whole program.** From a fresh clone with the pinned packages, one block of 128 x 128 x 128 voxels of PHerc1447 (z 13568, y 2688, x 2688) took 4.1 minutes on 4 CPU cores, compilation included, against 7.9 minutes for the script in steady-mesh-free-ink. The two outputs differ by 0.17 of 255 on average and by 2 at most. Against the output that was scored there, which was made on a GPU, the correlation is 0.99995.

**On a GPU**, the same comparison with `--reference` on those 90 crops: correlation 0.99995 on the T4 and 0.99997 on the A10, mean difference 0.13 and 0.07 of 255, largest 7. The labelled windows of PHerc1447 give 0.857, as published in steady-mesh-free-ink.

`--original --reference` gives exactly the output of Yupeng Tang's code (checked on one crop on the CPU).

## What is in here

| | |
|---|---|
| `ink3d.py` | the program |
| `fast_math.py` | the faster mathematics |
| `sharpen.py`, `sharpen_iso.npz` | sharpening filter, by Xtardy, unchanged |
| `tang/` | the files of Yupeng Tang's repository that are needed to run, from commit ed4f05e. `ink3d_lift.py`, `ink3d_volume.py` and `fetch_reader.py` are changed, in the places marked `CHANGED` |
| `tang/umbilicus/` | his umbilicus files, unchanged |
| `tang/vesuvius/` | the part of the Vesuvius Challenge library that builds the reader network, unchanged |

## Credits and licences

The code is MIT. The parts of others keep their notices:

- Yupeng Tang: method and program (MIT, `tang/LICENSE`). His umbilicus files are CC BY-NC 4.0 (`tang/umbilicus/LICENSE.md`)
- Xtardy and Jamie McAllister, incrop-fast: the sharpening filter (MIT)
- ruiconte: argus-v3, the ink reader (MIT, `tang/weights/LICENSE-argus-v3`), which starts from Reader v3 by Domenico Russo (MIT, `tang/weights/LICENSE`). At 273 MB it is too large for GitHub, so the program downloads it from the author's page and checks its SHA-256
- Vesuvius Challenge: CT data (CC BY-NC 4.0) and the network code (MIT, with files derived from nnU-Net and dynamic-network-architectures of DKFZ under Apache 2.0, `tang/vesuvius/LICENSE-Apache-2.0`)
