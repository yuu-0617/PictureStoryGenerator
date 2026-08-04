"""Generate deterministic PWA icons from the project's moon-and-book design."""

from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "static"


def generate(size: int) -> None:
    scale = size / 512

    def box(values: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(round(value * scale) for value in values)

    image = Image.new("RGB", (size, size), "#071117")
    draw = ImageDraw.Draw(image)
    draw.ellipse(box((294, 66, 446, 218)), fill="#e6c779")
    draw.ellipse(box((329, 37, 479, 187)), fill="#071117")
    draw.polygon(
        [box((64, 226)), box((256, 268)), box((256, 428)), box((64, 396))],
        fill="#f5ead3",
    )
    draw.polygon(
        [box((448, 226)), box((256, 268)), box((256, 428)), box((448, 396))],
        fill="#dfd0b5",
    )
    draw.line(box((256, 268, 256, 428)), fill="#8c7244", width=max(4, round(12 * scale)))
    draw.arc(box((105, 274, 230, 350)), 195, 342, fill="#b8995f", width=max(4, round(12 * scale)))
    draw.arc(box((282, 274, 407, 350)), 198, 345, fill="#b8995f", width=max(4, round(12 * scale)))
    image.save(STATIC_DIR / f"app-icon-{size}.png", optimize=True)


if __name__ == "__main__":
    for icon_size in (192, 512):
        generate(icon_size)
