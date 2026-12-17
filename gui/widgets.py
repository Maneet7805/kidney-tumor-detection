"""The two things Tk does not do well by itself: a table with grid lines and an image list in columns."""
import tkinter as tk
from tkinter import ttk

LINE, HEAD, STRIPE, HAIR = "#9a9a9a", "#f1f4f9", "#f3f6fa", "#e3e7ee"
FONT, BOLD = ("Segoe UI", 10), ("Segoe UI", 10, "bold")
NAMES = {"psnr": "PSNR", "cnr": "CNR", "psnr_mean": "PSNR (mean)", "cnr_mean": "CNR (mean)", "rank_sum": "Rank total",
         "dice_mean": "Dice (mean)", "iou_mean": "IoU (mean)", "n_slices": "Slices", "slices": "Slices",
         "at_least_075": "Slices at 0.75+", "macro_F1": "F1 (both classes)", "f1": "F1", "cv_accuracy": "Training CV accuracy",
         "true_negatives": "TN", "false_positives": "FP", "false_negatives": "FN", "true_positives": "TP",
         "has_tumor": "Has tumour", "p_tumour": "Chance of tumour", "": "Result"}


def heading(name):
    return NAMES.get(name, name if name[:1].isupper() else name.replace("_", " ").capitalize())


def is_number(text):
    try:
        float(text.split("/")[0])
        return True
    except ValueError:
        return text in ("-", "N/A")


class Table(ttk.Frame):
    """Header row shaded, a line between every cell, numbers and their headings right-aligned, scrolls when long."""

    def __init__(self, parent, headers, rows, max_rows, on_row=None):
        super().__init__(parent)
        canvas = tk.Canvas(self, highlightthickness=0, width=1, height=1)
        inner = tk.Frame(canvas, bg=HAIR)     # the 1 px gap under each row shows as a faint line
        window = canvas.create_window(0, 0, window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(window, width=max(e.width, self.wanted)))   # full width
        for c in range(len(headers)):
            inner.columnconfigure(c, weight=1)
        numeric = [all(is_number(r[i]) for r in rows) for i in range(len(headers))]
        cells = []
        for r, row in enumerate([[heading(h) for h in headers]] + rows):
            for c, text in enumerate(row):
                cell = tk.Label(inner, text=text, font=BOLD if r == 0 else FONT, padx=8, pady=3,
                                bg=HEAD if r == 0 else "white", fg="#1f3d7a" if r == 0 else "#222",
                                anchor="e" if numeric[c] else "w")
                cell.grid(row=r, column=c, sticky="nsew", pady=(0, 1))
                cells.append(cell)
                if on_row and r:
                    cell.config(cursor="hand2")
                    cell.bind("<Double-1>", lambda e, row=row: on_row(row))
        inner.update_idletasks()
        line = inner.winfo_reqheight() / (len(rows) + 1)
        self.wanted = inner.winfo_reqwidth()
        height = int(min(inner.winfo_reqheight(), line * (max_rows + 1) + 2))
        canvas.config(width=self.wanted, height=height, scrollregion=(0, 0, self.wanted, inner.winfo_reqheight()))
        canvas.grid(row=0, column=0, sticky="nsew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        if height < inner.winfo_reqheight():
            bar = ttk.Scrollbar(self, command=canvas.yview)
            bar.grid(row=0, column=1, sticky="ns")
            canvas.config(yscrollcommand=bar.set)
            for widget in [canvas, inner] + cells:
                widget.bind("<MouseWheel>", lambda e: canvas.yview_scroll(-e.delta // 120, "units"))
        if self.wanted > parent.winfo_width() > 1:
            bar = ttk.Scrollbar(self, orient="horizontal", command=canvas.xview)
            bar.grid(row=1, column=0, sticky="ew")
            canvas.config(xscrollcommand=bar.set)


class ImageList(ttk.Frame):
    """Image name and Dice in two straight columns. Rows are numbered like a Listbox."""

    def __init__(self, parent, on_select):
        super().__init__(parent)
        self.view = ttk.Treeview(self, columns=("image", "dice"), show="headings", selectmode="browse", height=8)
        for column, text, width, anchor, stretch in (("image", "Image", 170, "w", True), ("dice", "Dice", 60, "e", False)):
            self.view.heading(column, text=text, anchor=anchor)
            self.view.column(column, width=width, anchor=anchor, stretch=stretch)
        self.view.tag_configure("odd", background=STRIPE)
        self.bar = ttk.Scrollbar(self, command=self.view.yview)
        self.view.config(yscrollcommand=self.scrolled)
        self.view.grid(row=0, column=0, sticky="nsew")
        self.columnconfigure(0, weight=1)
        self.view.bind("<<TreeviewSelect>>", lambda e: on_select())

    def scrolled(self, low, high):
        """The scrollbar only appears when the list is longer than the box."""
        self.bar.set(low, high)
        if float(low) <= 0 and float(high) >= 1:
            self.bar.grid_remove()
        else:
            self.bar.grid(row=0, column=1, sticky="ns")

    def fill(self, rows):
        self.view.delete(*self.view.get_children())
        for n, row in enumerate(rows):
            self.view.insert("", "end", iid=str(n), values=row, tags=("odd",) if n % 2 else ())

    def chosen(self):
        picked = self.view.selection()
        return int(picked[0]) if picked else None

    def choose(self, n):
        self.view.selection_set(str(n))
        self.view.see(str(n))

    def set_dice(self, n, text):
        self.view.set(str(n), "dice", text)

    def size(self):
        return len(self.view.get_children())
