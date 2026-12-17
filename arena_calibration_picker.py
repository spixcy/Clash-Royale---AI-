import json
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
IMAGE_PATH = ROOT / "output" / "live_latest.jpg"
OUTPUT_PATH = ROOT / "output" / "arena_calibration.json"

POINTS = [
    ("arena_top_left", "Click the TOP-LEFT corner of the playable arena"),
    ("arena_top_right", "Click the TOP-RIGHT corner of the playable arena"),
    ("arena_bottom_right", "Click the BOTTOM-RIGHT corner of the playable arena"),
    ("arena_bottom_left", "Click the BOTTOM-LEFT corner of the playable arena"),
    ("left_bridge_center", "Click the CENTER of the LEFT bridge"),
    ("right_bridge_center", "Click the CENTER of the RIGHT bridge"),
]

if not IMAGE_PATH.exists():
    raise SystemExit(
        f"Could not find {IMAGE_PATH}\n"
        "Run live_observer.py first and make sure output/live_latest.jpg exists."
    )

image = Image.open(IMAGE_PATH).convert("RGB")
original_width, original_height = image.size

app = tk.Tk()
app.title("Clash Royale Arena Calibration")
app.configure(bg="#202124")

screen_w = app.winfo_screenwidth()
screen_h = app.winfo_screenheight()
max_w = min(1100, screen_w - 100)
max_h = min(850, screen_h - 180)
scale = min(max_w / original_width, max_h / original_height, 1.0)
display_width = int(original_width * scale)
display_height = int(original_height * scale)

display_image = image.resize((display_width, display_height), Image.Resampling.LANCZOS)
photo = ImageTk.PhotoImage(display_image)

header = tk.Label(
    app, text="", bg="#202124", fg="white",
    font=("Segoe UI", 12), padx=12, pady=10
)
header.pack(fill="x")

canvas = tk.Canvas(
    app, width=display_width, height=display_height,
    bg="#111111", highlightthickness=0
)
canvas.pack(padx=12, pady=(0, 10))
canvas.create_image(0, 0, anchor="nw", image=photo)

footer = tk.Label(
    app,
    text="Click the requested point on the image. Press Backspace to undo the last point.",
    bg="#202124", fg="#cccccc", font=("Segoe UI", 10), pady=8
)
footer.pack(fill="x")

picked = []
markers = []

def update_header():
    if len(picked) >= len(POINTS):
        header.config(text="All points selected. Click Save calibration.")
        return
    name, instruction = POINTS[len(picked)]
    header.config(text=f"Point {len(picked)+1}/{len(POINTS)} — {instruction}")

def on_click(event):
    if len(picked) >= len(POINTS):
        return
    x = max(0, min(original_width - 1, round(event.x / scale)))
    y = max(0, min(original_height - 1, round(event.y / scale)))
    name, _ = POINTS[len(picked)]
    picked.append({"name": name, "x": x, "y": y})
    marker_id = canvas.create_oval(
        event.x - 5, event.y - 5, event.x + 5, event.y + 5,
        outline="#ff5252", width=3
    )
    text_id = canvas.create_text(
        event.x + 9, event.y - 9, anchor="sw",
        text=str(len(picked)), fill="#ffffff",
        font=("Segoe UI", 12, "bold")
    )
    markers.append((marker_id, text_id))
    update_header()

def undo(_event=None):
    if not picked:
        return
    picked.pop()
    marker_id, text_id = markers.pop()
    canvas.delete(marker_id)
    canvas.delete(text_id)
    update_header()

def save():
    if len(picked) != len(POINTS):
        messagebox.showwarning("Not finished", f"Select all {len(POINTS)} points first.")
        return
    result = {
        "image": "output/live_latest.jpg",
        "image_width": original_width,
        "image_height": original_height,
        "coordinates": {
            item["name"]: {
                "x": item["x"],
                "y": item["y"],
                "x_normalized": round(item["x"] / original_width, 6),
                "y_normalized": round(item["y"] / original_height, 6),
            }
            for item in picked
        },
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    messagebox.showinfo("Saved", f"Calibration saved to:\n{OUTPUT_PATH}")
    app.destroy()

def reset():
    picked.clear()
    for marker_id, text_id in markers:
        canvas.delete(marker_id)
        canvas.delete(text_id)
    markers.clear()
    update_header()

buttons = tk.Frame(app, bg="#202124")
buttons.pack(pady=(0, 12))
tk.Button(buttons, text="Undo last point", command=undo, padx=12).pack(side="left", padx=5)
tk.Button(buttons, text="Reset", command=reset, padx=12).pack(side="left", padx=5)
tk.Button(buttons, text="Save calibration", command=save, padx=12).pack(side="left", padx=5)

canvas.bind("<Button-1>", on_click)
app.bind("<BackSpace>", undo)
update_header()
app.mainloop()
