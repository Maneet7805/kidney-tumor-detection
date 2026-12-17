"""The group's GUI. Run: python app.py          Self-check: python app.py --selftest [folder for pictures]

It only shows things. Each member's numbers come from their own code and result files (see adapters/).
"""
import importlib
import os
import sys
import textwrap
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")        # keep the laptop cool
sys.dont_write_bytecode = True                       # no new files inside teammates' folders

import tkinter as tk
from tkinter import filedialog, font as tkfont, ttk

import matplotlib
matplotlib.use("TkAgg")
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from adapters import common
from widgets import FONT, BOLD, ImageList, Table

PAPER, BLUE = "#f4f6fa", "#2155c4"                   # window background, selected button
MEMBER_FILES = ["tumourA", "kidney1", "kidney2", "tumourB"]
TABS = {1: [("P1-1", "Grey"), ("P1-2a", "Noise"), ("P1-2b", "Contrast"), ("P1-3", "Frequency"), ("P1-4", "Winner")],
        2: [("P2-1", "1. Morphology before"), ("P2-2", "2. Segmentation"), ("P2-3", "3. Morphology after"), ("P2-4", "4. Result")],
        3: [("P3-1", "This image"), ("P3-2", "All images"), ("P3-3", "Classifiers")]}
STYLES = ["solid", "dashed", "dotted", "dashdot"]    # ALL view: one line style per method
COUNTS = [("TN", "FP", "FN", "TP"), ("true_negatives", "false_positives", "false_negatives", "true_positives")]


def load_members():
    members, broken = {}, []
    for name in MEMBER_FILES:
        try:
            module = importlib.import_module(f"adapters.{name}")
            members[module.NAME] = module
        except Exception as error:                   # one broken member must not stop the others
            broken.append(f"{name}: {error}")
    return members, broken


def dice(mask, truth):
    """Only for the ALL view and the list; None when there is no truth to compare with."""
    if truth is None or not truth.any():
        return None
    return 2 * (mask & truth).sum() / (mask.sum() + truth.sum())


def truth_for(d, organ):
    if organ != "kidney":
        return d["tumor"]
    if d["kidney"] is None:
        return None
    return d["kidney"] | d["tumor"] if d["tumor"] is not None else d["kidney"]     # whole kidney


def opened_loader(path):
    """A file the user opens: a member's .npz, a 16-bit slice PNG (raw + offset) or an ordinary grey PNG."""
    def load():
        if path.suffix == ".npz":
            with np.load(path) as z:
                pick = lambda *keys: next((z[k] for k in keys if k in z), None)
                raw, kidney, tumor = pick("hu", "image", "original"), pick("kidney_mask", "kidney"), pick("tumor")
                labels = pick("label_map")
            if tumor is None and labels is not None:
                tumor = labels >= 2
            return common.data(raw, None if kidney is None else kidney > 0, None if tumor is None else tumor > 0)
        image = common.read_png(path)
        if image is None:
            raise ValueError(f"Cannot read {path.name}")
        if image.ndim == 3:
            image = image[..., :3].mean(axis=2).astype(image.dtype)
        kidney, tumor = (common.mask_png(path.with_name(f"{path.stem}_{n}.png")) for n in ("kidney", "tumor"))
        if kidney is None:
            kidney = common.mask_png(path.parent.parent / "masks" / path.name)
        if image.dtype == np.uint16:
            import phase1
            return common.data(image.astype(np.float32) - phase1.PNG_OFFSET, kidney, tumor)
        return common.data(image, kidney, tumor, grey=image)
    return load


def draw_panel(axis, panel):
    kind, title, values, extra = panel
    axis.set_title(textwrap.fill(title, 22), fontsize=9, fontweight="bold")
    if kind == "img":
        array = np.asarray(values)
        if array.dtype == bool:
            limits = (0, 1)
        elif array.dtype == np.uint8:
            limits = (0, 255)
        else:                                        # raw values: stretch for the screen only
            body = array[array > array.min()]
            limits = tuple(np.percentile(body, [1, 99])) if body.size else (None, None)
        axis.imshow(array, cmap="gray", vmin=limits[0], vmax=limits[1])
        for mask, colour in extra:
            axis.contour(mask, levels=[0.5], colors=colour, linewidths=0.8)
        axis.axis("off")
    elif kind == "hist":
        axis.hist(values, bins=100, color=BLUE)
        for x in extra:
            axis.axvline(x, color="red", linewidth=1)
        axis.tick_params(labelsize=7)
        axis.set_yticks([])
    elif kind == "bar":
        labels, numbers = values
        axis.barh([str(x) for x in labels], numbers, color="#3b6ea5")
        axis.invert_yaxis()
        axis.tick_params(labelsize=7)
    else:                                            # confusion matrix
        axis.imshow(values, cmap="Blues")
        for (r, c), n in np.ndenumerate(values):
            axis.text(c, r, f"{n:g}", ha="center", va="center", color="white" if n > values.max() / 2 else "black")
        axis.set_xticks([0, 1], ["said no", "said yes"], fontsize=7)
        axis.set_yticks([0, 1], ["is no", "is yes"], fontsize=7)


def matrices(tables):
    """Confusion matrix panels from any table that has the four counts."""
    found = []
    for headers, rows in tables:
        for names in COUNTS:
            if all(n in headers for n in names):
                for row in rows:
                    tn, fp, fn, tp = (float(row[headers.index(n)]) for n in names)
                    found.append(("matrix", " ".join(row[:2]), np.array([[tn, fp], [fn, tp]]), None))
    return found[:4]


class App:
    def __init__(self, root):
        self.root = root
        self.members, broken = load_members()
        self.items = {name: [] for name in self.members}     # nothing is preloaded: images come from Open image / Open folder
        self.pages, self.dice, self.failed = {}, {}, {}
        self.page_worker, self.dice_worker, self.now_worker = ThreadPoolExecutor(1), ThreadPoolExecutor(1), ThreadPoolExecutor(1)
        self.pending = {}
        for name in ("TkDefaultFont", "TkTextFont"):
            tkfont.nametofont(name).configure(family=FONT[0], size=FONT[1])
        self.look()
        self.drawn = None
        root.title("CT036-3-IPPR  Kidney and tumour segmentation")
        root.geometry("1100x700")
        root.state("zoomed")                             # fill the screen, whatever its size

        top = ttk.Frame(root, padding=4)
        top.pack(fill="x")
        self.member = tk.StringVar(value=next(iter(self.members), ""))
        box = ttk.Combobox(top, textvariable=self.member, values=list(self.members), state="readonly", width=24)
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda e: self.change_list())
        self.phase, self.tab, self.all_view = tk.IntVar(value=1), tk.StringVar(value="P1-1"), tk.BooleanVar(value=False)
        for n in (1, 2, 3):
            ttk.Radiobutton(top, text=f"Phase {n}", value=n, variable=self.phase, style="Toolbutton", width=9,
                            command=self.change_phase).pack(side="left", padx=(8, 0))
        ttk.Checkbutton(top, text="All organs", variable=self.all_view, style="Toolbutton", width=11,
                        command=self.show).pack(side="left", padx=16)
        for text, command in (("Recalculate", self.recalculate), ("Open folder", self.open_folder), ("Open image", self.open_image)):
            ttk.Button(top, text=text, command=command, width=13).pack(side="right", padx=(4, 0))

        self.bar = ttk.LabelFrame(root, text="Averages from the saved results (reference only, not recalculated)", padding=4)
        self.bar.pack(side="bottom", fill="x", padx=4, pady=4)
        left = ttk.Frame(root, padding=4)
        left.pack(side="left", fill="y")
        box = ttk.LabelFrame(left, text="This image", padding=6)
        box.pack(fill="x")
        self.info = ttk.Frame(box)
        self.info.pack(anchor="w", fill="x")
        ttk.Label(left, text="Opened images").pack(anchor="w", pady=(8, 0))
        self.listing = ImageList(left, self.picked)
        self.listing.pack(fill="x")
        self.count = ttk.Label(left, foreground="#555")
        self.count.pack(anchor="w")
        buttons = ttk.Frame(left)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="< Prev", command=lambda: self.step(-1)).pack(side="left", expand=True, fill="x", padx=(0, 2))
        ttk.Button(buttons, text="Next >", command=lambda: self.step(1)).pack(side="left", expand=True, fill="x")

        right = ttk.Frame(root, padding=4)
        right.pack(side="left", fill="both", expand=True)
        self.tab_bar = ttk.Frame(right)
        self.tab_bar.pack(fill="x")
        self.status = ttk.Label(right, foreground="#555", wraplength=900)
        self.status.pack(fill="x")
        holder = ttk.Frame(right)                        # the whole page scrolls: big pictures, then the tables
        holder.pack(fill="both", expand=True)
        self.scroller = tk.Canvas(holder, highlightthickness=0, background=PAPER)
        bar = ttk.Scrollbar(holder, command=self.scroller.yview)
        self.scroller.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.scroller.pack(side="left", fill="both", expand=True)
        page_box = ttk.Frame(self.scroller)
        window = self.scroller.create_window((0, 0), window=page_box, anchor="nw")
        page_box.bind("<Configure>", lambda e: self.scroller.configure(scrollregion=self.scroller.bbox("all")))
        self.scroller.bind("<Configure>", lambda e: self.scroller.itemconfigure(window, width=e.width))
        self.scroller.bind_all("<MouseWheel>", lambda e: str(e.widget).startswith(str(holder)) and
                               self.scroller.yview_scroll(-int(e.delta / 120), "units"))
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, page_box)
        self.canvas.get_tk_widget().config(width=200, height=640)
        self.canvas.get_tk_widget().pack(fill="x")
        NavigationToolbar2Tk(self.canvas, page_box).pack(fill="x")
        self.lower = ttk.Frame(page_box)
        self.lower.pack(fill="x")
        self.panels = {}                                 # axis -> panel, so a double-click can enlarge it
        self.canvas.mpl_connect("button_press_event", self.enlarge)
        self.ticks = {name: tk.BooleanVar(value=True) for name in self.members}
        if broken:
            self.status.config(text="Not loaded: " + "; ".join(broken))
        self.change_phase()
        self.change_list()

    def look(self):
        """One font, one button size, one colour scheme (blue = selected), like the wireframe."""
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=PAPER, font=FONT)
        style.configure("TButton", padding=(10, 6), background="#e3e7ee", relief="flat", borderwidth=0)
        style.configure("Toolbutton", padding=(8, 7), background="#e3e7ee", anchor="center", relief="flat", borderwidth=0)
        style.map("Toolbutton", background=[("selected", BLUE), ("active", "#cfd9ef")], foreground=[("selected", "white")])
        style.map("TButton", background=[("active", "#cfd9ef")])
        style.configure("TLabelframe", background=PAPER, relief="flat", borderwidth=0)
        style.configure("TLabelframe.Label", background=PAPER, font=BOLD, foreground=BLUE)
        style.configure("Treeview", rowheight=int(tkfont.Font(font=FONT).metrics("linespace") * 1.4))
        style.configure("Treeview.Heading", font=BOLD, background="#dbe7f3")
        self.root.configure(background=PAPER)

    # ---------- the image list ----------
    def shown(self):
        return self.items.get(self.member.get(), [])

    def current(self):
        n, found = self.listing.chosen(), self.shown()
        return found[n] if n is not None and n < len(found) else None

    def picked(self):                                    # Tk also reports selections the program made itself
        if self.current() is not None and (self.member.get(), self.current()["label"]) != self.drawn:
            self.show()

    def score(self, member, it):
        value = self.dice.get((member, it["label"]), "")
        return "N/A" if value is None else value if isinstance(value, str) else f"{value:.3f}"

    def change_list(self, select=0):
        member = self.member.get()
        self.listing.fill([(it["label"], self.score(member, it)) for it in self.shown()])
        if self.shown():
            self.listing.choose(select)
        self.show_averages()
        self.show()

    def show_averages(self):
        """The member's saved training and test averages, for reference."""
        for child in self.bar.winfo_children():
            child.destroy()
        make = getattr(self.members.get(self.member.get()), "averages", None)
        try:
            Table(self.bar, *make(), 3).pack(fill="x") if make else ttk.Label(
                self.bar, text="This member has not supplied averages yet.").pack(anchor="w")
        except Exception as error:                       # a missing result file must not stop the window
            ttk.Label(self.bar, text=f"Averages not available: {error}").pack(anchor="w")

    def update_info(self):
        """The left panel: everything about the image on screen, name on the left and value on the right."""
        for child in self.info.winfo_children():
            child.destroy()
        it, member = self.current(), self.member.get()
        if it is None:
            rows = [("", "Nothing opened yet.\nClick Open image or Open folder.\nNothing is preloaded.")]
            self.count.config(text="")
        else:
            page = self.pages.get((member, it["label"], "pages"))
            extra = page.get("INFO") if isinstance(page, dict) else None
            rows = [("Image", it["label"])] + (list(extra) if extra else [("Dice (final method)", self.score(member, it) or "...")])
            if page is None:
                rows.append(("", "Working on it ..."))
            self.count.config(text=f"Image {self.listing.chosen() + 1} of {self.listing.size()}")
        for r, (name, value) in enumerate(rows):
            ttk.Label(self.info, text=name, foreground="#555", wraplength=120, justify="left").grid(row=r, column=0, sticky="nw", padx=(0, 8), pady=1)
            ttk.Label(self.info, text=value, wraplength=150, justify="left").grid(row=r, column=1, sticky="nw", pady=1)

    def step(self, by):
        n = self.listing.chosen()
        if n is None:
            return
        self.listing.choose(min(max(n + by, 0), self.listing.size() - 1))
        self.show()

    def ask_dice(self, member, it):
        key, module = (member, it["label"]), self.members[member]
        if key in self.dice or ("dice", key) in self.pending:
            return
        def work():
            d = it["load"]()
            truth = d["kidney"] if module.ORGAN == "kidney" else d["tumor"]
            if truth is not None and not truth.any():     # the doctor marked nothing, so Dice has no meaning
                return "no kidney" if module.ORGAN == "kidney" else "no tumour"
            return dice(module.segment(d), truth)
        self.pending[("dice", key)] = self.dice_worker.submit(work)
        self.watch(("dice", key), lambda value, error: self.got_dice(key, "error" if error else value))

    def got_dice(self, key, value):
        self.dice[key] = value
        member, label = key
        if member == self.member.get():
            for n, it in enumerate(self.shown()):
                if it["label"] == label:
                    self.listing.set_dice(n, self.score(member, it))
            self.update_info()

    # ---------- background work ----------
    def watch(self, job, done):
        future = self.pending[job]
        if not future.done():
            self.root.after(150, self.watch, job, done)
            return
        self.pending.pop(job, None)
        error = future.exception()
        if error:
            traceback.print_exception(error)
        done(None if error else future.result(), error)

    def compute(self, key, job, background=False):
        """Run a page calculation once, keep the result, then redraw. The page you look at never waits behind the preload."""
        mine = ("preload" if background else "page", key)
        if key in self.pages or key in self.failed or mine in self.pending or ("page", key) in self.pending:
            return
        self.pending[mine] = (self.page_worker if background else self.now_worker).submit(job)
        def done(result, error):
            if key in self.pages or key in self.failed:     # the other worker got there first
                return
            if error:
                self.failed[key] = f"{type(error).__name__}: {error}"
            else:
                self.pages[key] = result
            it = self.current()
            if it and key[:2] == (self.member.get(), it["label"]):    # other images finishing must not redraw this page
                self.show()
        self.watch(mine, done)

    # ---------- drawing ----------
    def change_phase(self):
        for child in self.tab_bar.winfo_children():
            child.destroy()
        for code, text in TABS[self.phase.get()]:
            ttk.Radiobutton(self.tab_bar, text=text, value=code, variable=self.tab, style="Toolbutton", width=20,
                            command=self.show).pack(side="left", padx=2, pady=2)
        if self.tab.get() not in [c for c, _ in TABS[self.phase.get()]]:
            self.tab.set(TABS[self.phase.get()][0][0])
        if hasattr(self, "figure"):
            self.all_view.set(False)
            self.show()

    def clear(self, message=""):
        self.figure.clear()
        self.panels.clear()
        for child in self.lower.winfo_children():
            child.destroy()
        self.status.config(text=message)

    def show(self):
        it = self.current()
        self.drawn = None if it is None else (self.member.get(), it["label"])
        if self.all_view.get():                                  # the combined view ignores the tabs, so hide them
            self.tab_bar.pack_forget()
        elif not self.tab_bar.winfo_ismapped():
            self.tab_bar.pack(fill="x", before=self.status)
        view = (self.drawn, self.phase.get(), self.tab.get(), self.all_view.get())
        if view != getattr(self, "last_view", None):             # scroll to the top only when the page itself changes
            self.scroller.yview_moveto(0)
        self.last_view = view
        self.update_info()
        if it is None:
            self.clear("No image yet. Use Open image or Open folder.")
        else:
            member = self.member.get()
            self.ask_dice(member, it)
            key = (member, it["label"], "ALL" if self.all_view.get() else "pages")
            if key in self.failed:
                self.clear(f"Could not process {it['label']}. {self.failed[key]}")
            elif key not in self.pages:
                self.clear(f"Working on {it['label']} ...")
                self.compute(key, self.all_job(member, it) if self.all_view.get() else
                             lambda m=self.members[member], it=it: m.pages(it["load"]()))
            elif self.all_view.get():
                self.draw_all(it, self.pages[key])
            else:
                self.draw_page(self.pages[key][self.tab.get()])
        self.fit()
        self.canvas.draw_idle()

    def fit(self):
        """Picture as tall as the window allows (380 to 640 px): short pages show everything at once, tall ones scroll."""
        self.root.update_idletasks()
        room = self.scroller.winfo_height() - self.lower.winfo_reqheight() - 50      # 50 = the zoom toolbar
        tall = self.tab.get() == "P3-2" and not self.all_view.get()      # four tables: keep the charts big and scroll to the tables
        self.canvas.get_tk_widget().config(height=640 if tall else int(max(380, min(room, 640))))

    def draw_page(self, page):
        self.clear(page["note"])
        rows = [r for r in page["panels"] if r]
        if not rows and not page["tables"]:              # say it where the pictures would be
            self.figure.text(0.5, 0.5, "Nothing to show here\n\n" + page["note"], ha="center", va="center", fontsize=14)
        if self.tab.get() == "P3-2" and matrices(page["tables"]):
            rows.append(matrices(page["tables"]))
        if rows:
            grid = self.figure.add_gridspec(len(rows), 1)
            for r, row in enumerate(rows):
                if len(row) == 1 and row[0][0] == "bar":          # a lone bar chart does not need the full width
                    self.paint(self.figure.add_subplot(grid[r].subgridspec(1, 3, width_ratios=[1, 2, 1])[1]), row[0])
                    continue
                cells = grid[r].subgridspec(1, len(row))
                for c, panel in enumerate(row):
                    self.paint(self.figure.add_subplot(cells[c]), panel)
        self.add_tables(page["tables"])

    def paint(self, axis, panel):
        self.panels[axis] = panel
        draw_panel(axis, panel)

    def enlarge(self, event):
        """Double-click a picture or chart: open it big in its own window."""
        panel = self.panels.get(event.inaxes)
        if not (event.dblclick and panel):
            return
        win = tk.Toplevel(self.root)
        win.title(panel[1])
        win.geometry("900x900")
        figure = Figure(layout="constrained")
        canvas = FigureCanvasTkAgg(figure, win)
        NavigationToolbar2Tk(canvas, win).pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(fill="both", expand=True)
        draw_panel(figure.add_subplot(), panel)
        canvas.draw()

    def add_tables(self, tables, parent=None):
        """Side by side when they fit, otherwise one under the other with fewer visible rows."""
        parent = parent or self.lower
        def build(max_rows):
            made = []
            for headers, rows in tables:
                jump = None
                if "case" in headers and "slice" in headers:     # wrong images: double-click opens the image
                    jump = lambda row, h=headers: self.jump(row[h.index("case")], row[h.index("slice")])
                made.append(Table(parent, headers, rows, max_rows, jump))
            return made
        self.root.update_idletasks()
        made = build(8)
        if sum(t.wanted + 30 for t in made) <= max(parent.winfo_width(), 600):
            for t in made:
                t.pack(side="left", anchor="n", fill="x", expand=True, padx=6, pady=4)
        else:
            for t in made:
                t.destroy()
            for t in build(8 if len(tables) == 1 else 4):
                t.pack(side="top", fill="x", padx=6, pady=3)

    def jump(self, case, z):
        member = self.member.get()
        for it in self.items[member]:
            if f"case_{int(float(case)):05d}" in it["label"] and it["label"].endswith(f"{int(float(z)):03d}"):
                self.change_list([i["label"] for i in self.shown()].index(it["label"]))
                return
        self.status.config(text=f"Case {case} slice {z} is not among the opened images. Open it first.")

    # ---------- all organs on one slice ----------
    def all_job(self, member, it):
        def work():
            d = it["load"]()
            found = {}
            for name, module in self.members.items():
                try:
                    found[name] = module.segment(d)
                except Exception as error:
                    traceback.print_exc()
                    found[name] = str(error)
            return d, found
        return work

    def draw_all(self, it, result):
        d, found = result
        self.clear(f"{it['label']} (from {self.member.get()}): every member's final method on the same original slice. "
                   "Green = doctor's mask (light green = kidney, dark green = tumour).")
        axis = self.figure.add_subplot()
        self.paint(axis, common.img(it["label"], d["raw"]))
        legend, rows = [], []
        for organ, truth, colour in (("kidney", truth_for(d, "kidney"), "lime"), ("tumour", d["tumor"], "darkgreen")):
            if truth is not None and truth.any():
                axis.contour(truth, levels=[0.5], colors=colour, linewidths=1.0)
                legend.append(Line2D([], [], color=colour, label=f"doctor: {organ}"))
        for n, (name, module) in enumerate(self.members.items()):
            mask = found[name]
            if isinstance(mask, str):
                rows.append([name, module.ORGAN, "failed: " + mask])
                continue
            value = dice(mask, truth_for(d, module.ORGAN))
            rows.append([name, module.ORGAN, "N/A" if value is None else f"{value:.3f}"])
            if self.ticks[name].get() and mask.any():
                axis.contour(mask, levels=[0.5], colors="red", linewidths=1.2, linestyles=STYLES[n % 4])
                legend.append(Line2D([], [], color="red", linestyle=STYLES[n % 4], label=name))
        axis.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
        boxes = ttk.Frame(self.lower)
        boxes.pack(side="left", padx=8)
        for name in self.members:
            ttk.Checkbutton(boxes, text=name, variable=self.ticks[name], command=self.show).pack(anchor="w")
        self.add_tables([(["Member", "Organ", "Dice"], rows)])

    # ---------- buttons ----------
    def recalculate(self):
        it, member = self.current(), self.member.get()
        if it is None:
            return
        for key in [(member, it["label"], kind) for kind in ("pages", "ALL")]:
            self.pages.pop(key, None)
            self.failed.pop(key, None)
        self.dice.pop((member, it["label"]), None)
        self.change_list(self.listing.chosen())

    def add_files(self, paths):
        member = self.member.get()
        paths = [p for p in map(Path, paths)
                 if p.suffix.lower() in (".png", ".npz") and not p.stem.endswith(("_kidney", "_tumor"))]
        if not paths:
            self.status.config(text="No .png or .npz images found there.")
            return
        for p in paths:
            label = f"{p.parent.name}/{p.stem}"
            self.items[member] = [i for i in self.items[member] if i["label"] != label]
            self.items[member].append(common.item(label, "opened", opened_loader(p)))
        self.change_list([i["label"] for i in self.shown()].index(f"{paths[0].parent.name}/{paths[0].stem}"))
        module = self.members[member]
        for it in self.items[member]:                    # calculate every opened image now, in the background
            if it["split"] == "opened":
                self.ask_dice(member, it)
                self.compute((member, it["label"], "pages"), lambda it=it: module.pages(it["load"]()), background=True)

    def open_image(self):
        paths = filedialog.askopenfilenames(filetypes=[("CT slice", "*.png *.npz")])
        if paths:
            self.add_files(paths)

    def open_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.add_files(sorted(Path(folder).iterdir()))


def selftest(app, folder):
    """Draw every tab for every member on one image, the ALL view, the averages bar and Open image / Open folder."""
    assert len(app.members) == 4, app.members.keys()
    assert all(not v for v in app.items.values()), "nothing may be preloaded"
    for name, module in app.members.items():
        app.member.set(name)
        found = module.items()                       # only the test uses a member's own image list
        it = next((i for i in found if i["split"] == "test"), found[0])
        app.items[name] = [it]
        app.change_list()
        app.pages[(name, it["label"], "pages")] = module.pages(it["load"]())
        app.pages[(name, it["label"], "ALL")] = app.all_job(name, it)()
        for phase, tabs in TABS.items():
            app.phase.set(phase)
            app.change_phase()
            for code, _ in tabs:
                app.tab.set(code)
                app.show()
                app.figure.savefig(folder / f"{module.__name__.split('.')[-1]}_{code}.png", dpi=80)
        app.all_view.set(True)
        app.show()
        app.figure.savefig(folder / f"{module.__name__.split('.')[-1]}_ALL.png", dpi=80)
        app.all_view.set(False)
        print(name, "ok:", it["label"], "| averages bar:", len(app.bar.winfo_children()), "widget(s)", flush=True)
    app.member.set(next(n for n in app.members if n.startswith("Tumour A")))
    app.items[app.member.get()] = []
    pictures = sorted((common.DATA / "tumourA" / "slices").glob("case_*_z???.png"))[:3]
    app.add_files(pictures)
    it = app.current()
    assert it is not None and len(app.shown()) == 3
    app.pages[(app.member.get(), it["label"], "pages")] = app.members[app.member.get()].pages(it["load"]())
    app.update_info()
    print("open image ok:", it["label"], "|", " ".join(w.cget("text") for w in app.info.winfo_children()), flush=True)


if __name__ == "__main__":
    window = tk.Tk()
    application = App(window)
    if "--selftest" in sys.argv:
        out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__import__("tempfile").mkdtemp())
        out.mkdir(parents=True, exist_ok=True)
        selftest(application, out)
        os._exit(0)                                  # do not wait for the list's background Dice jobs
    window.mainloop()
    os._exit(0)
