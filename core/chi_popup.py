import tkinter as tk
from tkinter import ttk, messagebox


def open_second_categorical_popup(parent, df, first_col, style, on_submit):
    popup = tk.Toplevel(parent)
    popup.title("Chi-square Test")
    popup.geometry("350x220")
    popup.transient(parent)
    popup.grab_set()

    tk.Label(popup, text=f"First column: {first_col}", font=("Helvetica", 13)).pack(pady=10)
    tk.Label(popup, text="Choose second categorical column:", font=("Helvetica", 12)).pack()

    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    cat_cols = [c for c in cat_cols if c != first_col]

    cat2_var = tk.StringVar()

    combo = ttk.Combobox(
        popup,
        textvariable=cat2_var,
        values=cat_cols,
        state="readonly",
        style=style
    )
    combo.pack(pady=10, fill="x", padx=20)

    def run():
        value = cat2_var.get()
        if not value:
            messagebox.showinfo("Select", "Choose the second categorical column")
            return

        on_submit(value)
        popup.destroy()

    ttk.Button(popup, text="Run Chi-square", command=run).pack(pady=15)
