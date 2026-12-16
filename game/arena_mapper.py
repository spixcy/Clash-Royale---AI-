
from PIL import Image, ImageDraw

SCREEN_WIDTH = 900
SCREEN_HEIGHT = 1600

def inspect_arena(image_path="clash_live.png"):
    image = Image.open(image_path).convert("RGB")

    print("Screenshot:", image.size)

    if image.size != (SCREEN_WIDTH, SCREEN_HEIGHT):
        raise ValueError("Unexpected screenshot dimensions!")

    draw = ImageDraw.Draw(image)

    # Draw vertical coordinate guides
    for x in range(0, SCREEN_WIDTH, 100):
        draw.line((x, 0, x, SCREEN_HEIGHT), fill="yellow", width=1)
        draw.text((x + 3, 5), str(x), fill="yellow")

    # Draw horizontal coordinate guides
    for y in range(0, SCREEN_HEIGHT, 100):
        draw.line((0, y, SCREEN_WIDTH, y), fill="yellow", width=1)
        draw.text((5, y + 3), str(y), fill="yellow")

    image.save("arena_grid.png")

    print("Saved coordinate grid: arena_grid.png")


if __name__ == "__main__":
    inspect_arena()
