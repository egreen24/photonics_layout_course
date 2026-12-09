"""Part 1 mask: CPW lines, a nanobeam sweep, alignment marks and a manifest."""

import csv
from pathlib import Path

import gdsfactory as gf

from .cpw import cpw_line
from .layers import FLOORPLAN, MARK, TEXT
from .marks import alignment_cross
from .nanobeam import nanobeam_sweep, sweep_rows

CHIP_SIZE = (3000.0, 2000.0)
SWEEP_SCALES = (0.96, 0.98, 1.00, 1.02, 1.04)
SWEEP_POSITION = (540.0, -470.0)  # where the centre of the first nanobeam goes


@gf.cell
def part1_mask() -> gf.Component:
    """The assembled mask."""
    c = gf.Component()
    half_x, half_y = CHIP_SIZE[0] / 2, CHIP_SIZE[1] / 2
    c.add_polygon(
        [(-half_x, -half_y), (half_x, -half_y), (half_x, half_y), (-half_x, half_y)],
        layer=FLOORPLAN,
    )
    for sx in (-1, 1):
        for sy in (-1, 1):
            mark = c << alignment_cross(layer=MARK)
            mark.move((sx * (half_x - 150), sy * (half_y - 150)))

    through = c << cpw_line(length=1000.0)
    through.center = (0, 450)

    drive = c << cpw_line(length=800.0, shorted=True)
    drive.xmax = 400  # the short ends 100 um or so before the nanobeams
    drive.y = -450

    sweep = c << nanobeam_sweep(scales=SWEEP_SCALES)
    sweep.move(SWEEP_POSITION)

    title = c << gf.components.text("CHIPKIT P1", size=60, layer=TEXT)
    title.xmin = -half_x + 300
    title.ymax = half_y - 100
    return c


def manifest_rows() -> list[dict]:
    """One row per nanobeam, with positions on the mask instead of inside the sweep cell."""
    rows = sweep_rows(SWEEP_SCALES)
    for row in rows:
        row["x_um"] = round(row["x_um"] + SWEEP_POSITION[0], 3)
        row["y_um"] = round(row["y_um"] + SWEEP_POSITION[1], 3)
    return rows


def build_part1_mask(out_dir: str | Path = "build") -> Path:
    """Write part1_mask.gds and part1_manifest.csv into out_dir. Returns the GDS path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gds_path = out_dir / "part1_mask.gds"
    part1_mask().write_gds(gds_path)
    rows = manifest_rows()
    with open(out_dir / "part1_manifest.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return gds_path