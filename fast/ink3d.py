"""3D ink in a scroll volume, without a mesh: Yupeng Tang's method with steadier sheet directions and a sharpened reading, made faster.

    python ink3d.py PHerc1447 out.zarr --z 13000:14500            one of the scrolls listed by --list
    python ink3d.py VOLUME out.zarr --umbilicus umb.json --um 8.64   any other uint8 zarr, local or s3:// (one level, e.g. .../0)

The first run downloads the ink reader (argus-v3, 273 MB) and checks its SHA-256. OUT.zarr/0 is uint8, 255 = ink, on the voxel grid
of the volume. The same command continues a run that was stopped. --original leaves out the steadier directions
and the sharpening; --reference uses the slower mathematics of the published versions. Both together are Yupeng Tang's program.
--quick reads every sheet once instead of twice."""
import argparse, csv, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TANG = HERE / "tang"


def scrolls():
    """name -> (volume, voxel size in micrometres), for every scroll with an umbilicus file"""
    with open(TANG / "scrolls.tsv") as f: known = {r["scroll"]: (r["volume"], float(r["voxel_um"])) for r in csv.DictReader(f, delimiter="\t")}
    for p in sorted((TANG / "umbilicus").glob("umb_*.json")):
        name = p.stem[4:]
        if name not in known:
            volume = json.loads(p.read_text())["volume"]; known[name] = (volume + "/0", float(volume.split("-")[-4].removesuffix("um")))
    return known


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scroll", nargs="?", help="scroll name or volume address"); ap.add_argument("out", nargs="?", help="output folder, OUT.zarr")
    ap.add_argument("--list", action="store_true", help="list the known scrolls and stop")
    ap.add_argument("--umbilicus", help="umbilicus file, for a volume that is not listed"); ap.add_argument("--um", type=float, help="voxel size, for a volume that is not listed")
    ap.add_argument("--reader", help="another reader checkpoint (default: argus-v3)"); ap.add_argument("--original", action="store_true", help="without the steadier directions and the sharpening"); ap.add_argument("--reference", action="store_true", help="without the faster mathematics")
    ap.add_argument("--quick", action="store_true", help="read every sheet once instead of twice (also upside down): 1.7 times as fast, slightly different output")
    a, rest = ap.parse_known_args(); known = scrolls()                   # the rest (--z --y --x --device --shard --column ...) goes to ink3d_volume.py
    if a.list: print(*(f"{k}\t{um} um\t{v}" for k, (v, um) in sorted(known.items())), sep="\n"); return
    if not a.scroll or not a.out: ap.error("give a scroll and an output folder")
    volume, um = known.get(a.scroll, (a.scroll, a.um)); umbilicus = a.umbilicus or TANG / "umbilicus" / f"umb_{a.scroll}.json"
    if a.scroll not in known and not (a.umbilicus and a.um): ap.error(f"{a.scroll} is not a listed scroll (see --list); a volume address needs --umbilicus and --um")
    if not a.reader:
        a.reader = TANG / "weights" / "argus-v3.pth"; subprocess.run([sys.executable, TANG / "fetch_reader.py", a.reader], check=True)
    sys.path[:0] = [str(HERE), str(TANG)]
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path.home() / ".cache" / "fast-mesh-free-ink"))      # compiled code is kept, so that the next run starts sooner
    import ink3d_volume
    ink3d_volume.OPTS.update(steady=not a.original, fast=not a.reference, rot180=not a.quick)
    sys.argv = ["ink3d_volume.py", volume, str(umbilicus), a.out, "--reader", str(a.reader), "--um", str(um), *rest]; ink3d_volume.main()


if __name__ == "__main__":
    main()
