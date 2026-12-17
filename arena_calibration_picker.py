"""Interactive arena calibration from output/live_latest.jpg."""

import json
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
from PIL import Image, ImageDraw, ImageTk

ROOT = Path(__file__).resolve().parent
IMAGE_PATH = ROOT / "output" / "live_latest.jpg"
OUTPUT_PATH = ROOT / "output" / "arena_calibration.json"
POINTS = [
    ("arena_top_left", "1/6: TOP-LEFT outer corner of the playable arena floor"),
    ("arena_top_right", "2/6: TOP-RIGHT outer corner of the playable arena floor"),
    ("arena_bottom_right", "3/6: BOTTOM-RIGHT outer corner of the playable arena floor"),
    ("arena_bottom_left", "4/6: BOTTOM-LEFT outer corner of the playable arena floor"),
    ("left_bridge_center", "5/6: geometric center of the LEFT wooden bridge deck"),
    ("right_bridge_center", "6/6: geometric center of the RIGHT wooden bridge deck"),
]
if not IMAGE_PATH.exists():
    raise SystemExit(f"Missing {IMAGE_PATH}. Run live_observer.py first.")

image = Image.open(IMAGE_PATH).convert("RGB")
original_width, original_height = image.size
app = tk.Tk()
app.title("Clash Royale Arena Calibration")
app.configure(bg="#202124")
screen_w, screen_h = app.winfo_screenwidth(), app.winfo_screenheight()
max_w = min(900, screen_w - 80)
# Reserve room for the title bar, instructions, zoom lens, confirmation and buttons.
max_h = max(300, min(560, screen_h - 560))
scale = min(max_w / original_width, max_h / original_height, 1.0)
display_width, display_height = round(original_width * scale), round(original_height * scale)
display_image = image.resize((display_width, display_height), Image.Resampling.LANCZOS)
photo = ImageTk.PhotoImage(display_image)

header = tk.Label(app, bg="#202124", fg="white", font=("Segoe UI", 12), padx=8, pady=6)
header.pack(fill="x")
top = tk.Frame(app, bg="#202124")
top.pack(fill="x")
status = tk.Label(top, text="Move over the image to inspect pixel coordinates.", bg="#202124", fg="#dddddd", anchor="w")
status.pack(side="left", fill="x", expand=True, padx=10)
zoom_label = tk.Label(top, bg="#111111", fg="white", text="3x cursor zoom", compound="top")
zoom_label.pack(side="right", padx=10, pady=4)
canvas = tk.Canvas(app, width=display_width, height=display_height, bg="#111111", highlightthickness=0)
canvas.pack(padx=10, pady=5)
canvas.create_image(0, 0, anchor="nw", image=photo)
footer = tk.Label(app, text="Arena corners first (TL → TR → BR → BL), then bridge deck centers. Click the arena floor boundary, not tower edges.", bg="#202124", fg="#cccccc", wraplength=max_w, justify="left", pady=5)
footer.pack(fill="x")

picked = []
markers = []
previewed = False
drag_index = None
confirm_var = tk.BooleanVar(value=False)
confirm = tk.Checkbutton(app, text="I previewed the polygon; it encloses the complete playable arena floor and all six landmarks.", variable=confirm_var, bg="#202124", fg="white", selectcolor="#202124", activebackground="#202124", activeforeground="white", command=lambda: update_status())
confirm.pack(anchor="w", padx=12)

def inside(x, y, poly):
    inside_flag = False
    j = len(poly) - 1
    for i, (xi, yi) in enumerate(poly):
        xj, yj = poly[j]
        cross = (x-xi)*(yj-yi) - (y-yi)*(xj-xi)
        if abs(cross) < 1e-7 and min(xi,xj)-1e-7 <= x <= max(xi,xj)+1e-7 and min(yi,yj)-1e-7 <= y <= max(yi,yj)+1e-7:
            return True
        if ((yi > y) != (yj > y)) and x < (xj-xi)*(y-yi)/((yj-yi) or 1e-12)+xi:
            inside_flag = not inside_flag
        j = i
    return inside_flag

def polygon_status():
    if len(picked) < 4:
        return "Select all four arena corners in TL, TR, BR, BL order."
    poly = [(p["x"], p["y"]) for p in picked[:4]]
    crosses = []
    for i in range(4):
        a, b, c = poly[i], poly[(i+1)%4], poly[(i+2)%4]
        crosses.append((b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]))
    if any(abs(v) < 1 for v in crosses) or not (all(v > 0 for v in crosses) or all(v < 0 for v in crosses)):
        return "INVALID: corners are crossed, collinear, or not a convex TL/TR/BR/BL polygon. Undo and reselect."
    if abs(sum(poly[i][0]*poly[(i+1)%4][1]-poly[(i+1)%4][0]*poly[i][1] for i in range(4))) < original_width*original_height*0.05:
        return "INVALID: polygon is too small to represent the complete playable arena."
    if len(picked) >= 6:
        misses = [POINTS[i][0] for i in (4,5) if not inside(picked[i]["x"], picked[i]["y"], poly)]
        if misses:
            return "INVALID: bridge point outside arena: " + ", ".join(misses)
    return "Geometry checks pass. Visually confirm the boundary includes all towers and both bridges."

def update_status():
    header.config(text=POINTS[len(picked)][1] if len(picked) < 6 else "Six points selected. Preview the whole arena before saving.")
    msg = polygon_status()
    status.config(text=msg, fg="#ff7373" if msg.startswith("INVALID") else "#dddddd")

def draw_preview():
    canvas.delete("preview")
    if len(picked) >= 4:
        coords = [v for p in picked[:4] for v in (p["x"]*scale, p["y"]*scale)]
        canvas.create_polygon(*coords, fill="#26c66a", stipple="gray25", outline="#26e676", width=3, tags="preview")
    for i, p in enumerate(picked):
        x, y = p["x"]*scale, p["y"]*scale
        color = "#ff4545" if i < 4 else "#ffd740"
        canvas.create_oval(x-7,y-7,x+7,y+7,fill=color,outline="white",width=2,tags="preview")
        canvas.create_text(x+10,y-10,text=str(i+1),fill="white",font=("Segoe UI",12,"bold"),tags="preview")

def hover(event):
    x = max(0, min(original_width-1, round(canvas.canvasx(event.x)/scale)))
    y = max(0, min(original_height-1, round(canvas.canvasy(event.y)/scale)))
    status.config(text=f"Pixel x={x}, y={y} | {polygon_status()}")
    radius = 20
    crop = image.crop((max(0,x-radius), max(0,y-radius), min(original_width,x+radius), min(original_height,y+radius)))
    zoom = crop.resize((120,120), Image.Resampling.NEAREST)
    d = ImageDraw.Draw(zoom)
    d.line((60,0,60,120), fill="#ff3030", width=1); d.line((0,60,120,60), fill="#ff3030", width=1)
    zoom_photo = ImageTk.PhotoImage(zoom)
    zoom_label.configure(image=zoom_photo, text=f"3x around ({x}, {y})")
    zoom_label.image = zoom_photo

def on_click(event):
    global previewed
    if len(picked) >= 6: return
    x = max(0, min(original_width-1, round(canvas.canvasx(event.x)/scale)))
    y = max(0, min(original_height-1, round(canvas.canvasy(event.y)/scale)))
    name, _ = POINTS[len(picked)]
    picked.append({"name":name,"x":x,"y":y})
    previewed = False; confirm_var.set(False); confirm.configure(state="disabled")
    draw_preview(); update_status()

def on_press(event):
    """Start dragging an existing marker; otherwise add the next point."""
    global drag_index
    x, y = canvas.canvasx(event.x), canvas.canvasy(event.y)
    nearby = [(i, (p["x"]*scale-x)**2 + (p["y"]*scale-y)**2)
              for i,p in enumerate(picked)]
    nearby = [(i,d) for i,d in nearby if d <= 18**2]
    if nearby:
        drag_index = min(nearby, key=lambda item:item[1])[0]
    else:
        drag_index = None
        on_click(event)

def on_drag(event):
    global previewed
    if drag_index is None: return
    p = picked[drag_index]
    p["x"] = max(0,min(original_width-1,round(canvas.canvasx(event.x)/scale)))
    p["y"] = max(0,min(original_height-1,round(canvas.canvasy(event.y)/scale)))
    previewed=False; confirm_var.set(False); confirm.configure(state="disabled")
    draw_preview(); update_status()

def on_release(_event):
    global drag_index
    drag_index=None

def undo(_event=None):
    global previewed
    if picked: picked.pop()
    previewed = False; confirm_var.set(False); confirm.configure(state="disabled")
    draw_preview(); update_status()

def preview():
    global previewed
    if len(picked) < 6:
        messagebox.showwarning("Six points required", "Select four arena corners and both bridge centers first."); return
    draw_preview(); previewed = True; confirm.configure(state="normal"); confirm_var.set(False)
    update_status()

def save():
    if len(picked) != 6 or not previewed or not confirm_var.get():
        messagebox.showwarning("Preview and confirm", "Preview the complete polygon and confirm it encloses the whole playable arena before saving."); return
    msg = polygon_status()
    if msg.startswith("INVALID"):
        messagebox.showerror("Invalid calibration", msg); return
    result = {"image":"output/live_latest.jpg","image_width":original_width,"image_height":original_height,"coordinates":{
        p["name"]:{"x":p["x"],"y":p["y"],"x_normalized":round(p["x"]/original_width,6),"y_normalized":round(p["y"]/original_height,6)} for p in picked}}
    OUTPUT_PATH.write_text(json.dumps(result,indent=2),encoding="utf-8")
    messagebox.showinfo("Saved",f"Calibration saved to:\n{OUTPUT_PATH}"); app.destroy()

def reset():
    global previewed
    picked.clear(); previewed=False; confirm_var.set(False); confirm.configure(state="disabled"); draw_preview(); update_status()

buttons=tk.Frame(app,bg="#202124"); buttons.pack(pady=6)
tk.Button(buttons,text="Undo last point",command=undo,padx=10).pack(side="left",padx=4)
tk.Button(buttons,text="Reset",command=reset,padx=10).pack(side="left",padx=4)
tk.Button(buttons,text="Preview polygon",command=preview,padx=10).pack(side="left",padx=4)
tk.Button(buttons,text="Save calibration",command=save,padx=10).pack(side="left",padx=4)
canvas.bind("<ButtonPress-1>",on_press); canvas.bind("<B1-Motion>",on_drag); canvas.bind("<ButtonRelease-1>",on_release)
canvas.bind("<Motion>",hover); app.bind("<BackSpace>",undo); app.bind("<Control-s>",lambda _event:save())
confirm.configure(state="disabled")
update_status(); app.mainloop()
