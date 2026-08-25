"""Combine matched Retinex QC outputs into one before/after panel."""

from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "research" / "depth_udapose" / "results"
INITIAL = RESULTS / "retinex_qc_initial.png"
ADAPTED = RESULTS / "retinex_qc_adapted.png"
OUTPUT = RESULTS / "retinex_before_after.png"

COLUMN_WIDTH = 384
ROW_HEIGHT = 414
HEADER_HEIGHT = 30
TITLES = (
    "Low-light input",
    "Original RetinexFormer",
    "Depth-adapted RetinexFormer",
    "Well-lit target",
)


def main() -> None:
    initial = Image.open(INITIAL).convert("RGB")
    adapted = Image.open(ADAPTED).convert("RGB")
    if initial.size != adapted.size or initial.width != 3 * COLUMN_WIDTH:
        raise ValueError(f"Unexpected source panel sizes: initial={initial.size}, adapted={adapted.size}")
    if initial.height % ROW_HEIGHT:
        raise ValueError(f"Source height {initial.height} is not divisible by row height {ROW_HEIGHT}")

    rows = initial.height // ROW_HEIGHT
    canvas = Image.new("RGB", (4 * COLUMN_WIDTH, rows * ROW_HEIGHT), "white")
    draw = ImageDraw.Draw(canvas)
    for row in range(rows):
        source_y = row * ROW_HEIGHT + HEADER_HEIGHT
        destination_y = row * ROW_HEIGHT + HEADER_HEIGHT
        sources = (
            (initial, 0),
            (initial, COLUMN_WIDTH),
            (adapted, COLUMN_WIDTH),
            (adapted, 2 * COLUMN_WIDTH),
        )
        for column, ((source, source_x), title) in enumerate(zip(sources, TITLES, strict=True)):
            crop = source.crop(
                (source_x, source_y, source_x + COLUMN_WIDTH, (row + 1) * ROW_HEIGHT)
            )
            destination_x = column * COLUMN_WIDTH
            canvas.paste(crop, (destination_x, destination_y))
            draw.text((destination_x + 8, row * ROW_HEIGHT + 8), title, fill="black")

    canvas.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
