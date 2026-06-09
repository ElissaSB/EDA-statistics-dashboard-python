import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText
import pandas as pd
from core.ml_models import run_basic_classification, MLNotApplicable
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from core.eda_plots import missing_heatmap_figure, pairplot_figure
from core.chi_popup import open_second_categorical_popup
from core.insights import create_success_banner
from core.stats_tests import run_anova_table
from core.stats_tests import run_ttest_table
from core.stats_tests import run_shapiro_table
from core.stats_tests import StatsNotApplicable
from core.stats_tests import run_chi_square_table
from core.ml_models import compute_feature_importance_table
from core.eda_plots import mint_table

from core.insights import insights_table

MINT = "#6AA89F"
MINT_LIGHT = "#D7EEEA"

mint_cmap = LinearSegmentedColormap.from_list(
    "mint_cmap", [MINT_LIGHT, MINT]
)

from core.loader import load_csv_file
from core.cleaning import clean_dataframe, detect_outliers_iqr_text
from core.eda_plots import (
    numeric_hist_box_figure,
    categorical_count_figure,
    corr_heatmap_figure,
    normal_fit_figure
)

from core.timeseries import (
    detect_datetime_columns,
    timeseries_overview,
)


class ScrollableFrame(ttk.Frame):
    def __init__(self, container, *args, **kwargs):
        super().__init__(container, *args, **kwargs)

        canvas = tk.Canvas(self)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.canvas = canvas


class EDAApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Advanced EDA & Statistics Dashboard")

        BIGGER_FONT = ("Helvetica", 14)
        TITLE_FONT = ("Helvetica", 16, "bold")
        TEXT_FONT = ("Helvetica", 12)

        self.root.option_add("*Font", BIGGER_FONT)
        self.root.option_add("*TCombobox*Listbox*Font", BIGGER_FONT)
        plt.rcParams.update({
            "font.size": 14,
            "axes.titlesize": 18,
            "axes.labelsize": 15,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "figure.titlesize": 20,
        })

        header = tk.Frame(root, bg="#BCD0CE", height=55)
        header.pack(fill="x", side="top")

        title_label = tk.Label(
            header,
            text="Advanced EDA & Statistics Dashboard",
            font=("Helvetica", 18, "bold"),
            bg="#BCD0CE"
        )
        title_label.pack(side="left", padx=15)

        icon_canvas = tk.Canvas(header, bg="#BCD0CE", highlightthickness=0, width=120, height=55)
        icon_canvas.pack(side="right", padx=15)

        info_circle = icon_canvas.create_oval(10, 10, 40, 40, outline="#333", width=4)
        info_text = icon_canvas.create_text(
            25, 25, text="i", font=("Helvetica", 18, "bold"), fill="#333"
        )

        def on_info_click(event):
            self.show_about_popup()

        icon_canvas.tag_bind(info_circle, "<Button-1>", on_info_click)
        icon_canvas.tag_bind(info_text, "<Button-1>", on_info_click)

        help_circle = icon_canvas.create_oval(60, 10, 90, 40, outline="#333", width=4)
        help_text = icon_canvas.create_text(
            75, 25, text="?", font=("Helvetica", 18, "bold"), fill="#333")

        def on_help_click(event):
            self.show_help_popup()

        icon_canvas.tag_bind(help_circle, "<Button-1>", on_help_click)
        icon_canvas.tag_bind(help_text, "<Button-1>", on_help_click)

        self.root.geometry("1200x750")
        self.root.configure(bg="#BCD0CE")

        self.df = None
        self.canvas = None
        self.last_fig = None
        self.figures = []
        self.num_vars = []
        self.num_combos = []
        self.cat_vars = []
        self.cat_combos = []


        style = ttk.Style()
        MINT = "#6AA89F"

        style.configure(
            "MintCombobox.TCombobox",
            fieldbackground="white",
            background="white",
            foreground="#333",
            bordercolor=MINT,
            arrowsize=22,
            relief="flat",
            padding=8
        )

        style.map(
            "MintCombobox.TCombobox",
            fieldbackground=[("readonly", "white")],
            background=[("readonly", "white")],
            bordercolor=[("focus", MINT)],
            arrowcolor=[("!disabled", MINT)]
        )

        root.option_add("*TCombobox*Font", ("Helvetica", 14))

        style.configure("TLabelframe", background="#BCD0CE")
        style.configure("TLabelframe.Label", background="#BCD0CE")
        default_font = ("Helvetica", 9)
        root.option_add("*Font", default_font)

        self.left_panel = ttk.Frame(root, padding=10)
        self.left_panel.pack(side=tk.LEFT, fill=tk.Y, expand=False)

        ttk.Button(self.left_panel, text="➡ Upload Dataset", command=self.load_csv).pack(fill=tk.X, pady=5)
        self.dropdown_frame = ttk.Frame(self.left_panel)
        self.dropdown_frame.pack(fill=tk.X, pady=5)

        self.frame_overview = ttk.LabelFrame(self.left_panel, text="Data Overview & Cleaning", padding=5)
        self.frame_overview.pack(fill=tk.X, pady=5)

        self.frame_overview_buttons = {}

        for text, func in [
            ("Overview", self.action_overview),
            ("Insights", self.action_insights),
            ("Missing Heatmap", self.action_missing_heatmap),
            ("Clean data", self.action_clean),
        ]:
            btn = ttk.Button(self.frame_overview, text=text, command=func)
            btn.pack(fill=tk.X, pady=2)
            self.frame_overview_buttons[text] = btn

        self.frame_exports = ttk.LabelFrame(self.left_panel, text="Exports", padding=5)
        self.frame_exports.pack(fill=tk.X, pady=5)

        for text, func in [
            ("Export Plot", self.export_plot),
            ("Export Text", self.export_text),
        ]:
            ttk.Button(self.frame_exports, text=text, command=func).pack(fill=tk.X, pady=2)

        self.center_panel = ttk.Frame(root, padding=10)
        self.center_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.content_frame = tk.Frame(self.center_panel, bg="#BCD0CE")

        self.content_frame.pack(fill=tk.BOTH, expand=True, pady=10, padx=10)
        self.text = tk.Label(
            self.content_frame,
            text="",
            bg="white",
            fg="#333",
            justify="left",
            anchor="nw",
            font=("Helvetica", 14),
            wraplength=850
        )

        self.text.pack(fill="both", expand=True, padx=20, pady=20)

        self.right_panel = ttk.Frame(root, padding=10)
        self.right_panel.pack(side=tk.RIGHT, fill=tk.Y, expand=False)

        self.frame_eda = ttk.LabelFrame(self.right_panel, text="Exploratory Data Analysis", padding=5)
        self.frame_eda.pack(fill=tk.X, pady=5)

        for text, func in [
            ("Numeric EDA", self.action_numeric_eda),
            ("Categorical EDA", self.action_categorical_eda),
            ("Categorical Summary", self.action_categorical_summary),
            ("Correlation", self.action_corr),
            ("Normal Fit", self.action_normal),
            ("Outliers (IQR)", self.action_outliers),
            ("Pairplot", self.action_pairplot),
            ("Time-Series", self.action_timeseries_advanced),
        ]:
            ttk.Button(self.frame_eda, text=text, command=func).pack(fill=tk.X, pady=2)

        self.frame_stats = ttk.LabelFrame(self.right_panel, text="Statistical Tests", padding=5)
        self.frame_stats.pack(fill=tk.X, pady=5)

        for text, func in [
            ("Shapiro test", self.action_shapiro),
            ("Chi-square", self.action_chi),
            ("t-test", self.action_ttest),
            ("ANOVA", self.action_anova)
        ]:
            ttk.Button(self.frame_stats, text=text, command=func).pack(fill=tk.X, pady=2)

        self.frame_ml = ttk.LabelFrame(self.right_panel, text="Machine Learning ", padding=5)
        self.frame_ml.pack(fill=tk.X, pady=5)

        for text, func in [
            ("Train ML - Classification", self.action_train_ml),
            ("Feature Importance", self.action_feature_importance),
        ]:
            ttk.Button(self.frame_ml, text=text, command=func).pack(fill=tk.X, pady=2)

        self.root.after(100, self.update_dynamic_backgrounds)

    def make_scrollable_frame(self):
        container = tk.Frame(self.content_frame, bg="white")

        canvas = tk.Canvas(container, bg="white", highlightthickness=0)

        scrollbar_y = tk.Scrollbar(container, orient="vertical", command=canvas.yview)
        scrollbar_x = tk.Scrollbar(container, orient="horizontal", command=canvas.xview)

        canvas.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)

        scroll_frame = tk.Frame(canvas, bg="white")
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")

        container.pack(fill="both", expand=True)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar_y.pack(side="right", fill="y")
        scrollbar_x.pack(side="bottom", fill="x")

        def _on_configure(event):
            canvas.configure(scrollregion=canvas.bbox("all"))

        scroll_frame.bind("<Configure>", _on_configure)

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _on_shift_wheel(event):
            canvas.xview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind_wheel(event):
            self.root.bind_all("<MouseWheel>", _on_mousewheel)
            self.root.bind_all("<Shift-MouseWheel>", _on_shift_wheel)

        def _unbind_wheel(event):
            self.root.unbind_all("<MouseWheel>")
            self.root.unbind_all("<Shift-MouseWheel>")

        scroll_frame.bind("<Enter>", _bind_wheel)
        scroll_frame.bind("<Leave>", _unbind_wheel)

        return scroll_frame

    def ts_section_header(self, text, parent=None):
        if parent is None:
            parent = self.content_frame

        header = tk.Label(
            parent,
            text=text,
            bg="#BCD0CE",
            fg="#333",
            font=("Helvetica", 16, "bold"),
            anchor="w",
            pady=6
        )
        header.pack(fill="x", padx=5, pady=(10, 4))

    def action_timeseries_advanced(self):
        """Runs the advanced time-series module."""
        if not self.require_df():
            return

        try:
            self.clear_content()

            ts_frame = self.make_scrollable_frame()

            dt_col = self.datetime_var.get()
            val_col = self.num_var.get()

            if not dt_col or not val_col:
                self.write("Please select BOTH a datetime column and a numeric value column.")
                return

            from core.timeseries import advanced_timeseries_analysis
            results = advanced_timeseries_analysis(self.df, dt_col, val_col)

            self.ts_section_header("Stationarity Test (ADF)", parent=ts_frame)
            adf_box = tk.Label(
                ts_frame,
                text=results["adf_summary"],
                bg="white",
                fg="#333",
                justify="left",
                anchor="nw",
                font=("Helvetica", 14),
                bd=2,
                relief="groove",
                padx=10,
                pady=10,
                wraplength=850
            )
            adf_box.pack(fill="x", padx=10, pady=(0, 20))

            self.ts_section_header("Line Plot", parent=ts_frame)
            self.show_fig(results["fig_line"], parent=ts_frame, scroll=False)

            self.ts_section_header("Rolling Statistics", parent=ts_frame)
            self.show_fig(results["fig_roll_mean"], parent=ts_frame, scroll=False)
            self.show_fig(results["fig_roll_std"], parent=ts_frame, scroll=False)

            if results["fig_decomp"] is not None:
                self.ts_section_header("Seasonal Decomposition", parent=ts_frame)
                self.show_fig(results["fig_decomp"], parent=ts_frame, scroll=False)

        except Exception as e:
            self.write(f"Time-series error:\n{e}")

    def clear_content(self):
        for widget in self.content_frame.winfo_children():
            widget.destroy()
        self.figures = []

    def show_about_popup(self):
        self._make_callout_popup(
            "ABOUT US",
            "This dashboard was created by:\n"
            "• Elissa Sbeity\n"
            "• Sara El Habhab\n"
            "• Elissa El Haber\n\n"
            "Our goal: to make Exploratory Data Analysis (EDA) faster, easier, and more intuitive for everyone."
        )

    def show_help_popup(self):
        self._make_callout_popup(
            "HELP",
            "Follow these simple steps to get started:\n\n"
            "1. Upload your CSV file.\n"
            "2. Select the numeric and categorical columns you want to analyze.\n"
            "3. Run EDA or ML functions.\n\n"
        )

    def _make_callout_popup(self, title, text):
        popup = tk.Toplevel(self.root)
        popup.overrideredirect(True)
        popup.attributes("-topmost", True)

        w, h = 420, 300
        x = self.root.winfo_rootx() + 380
        y = self.root.winfo_rooty() + 150
        popup.geometry(f"{w}x{h}+{x}+{y}")

        outer = tk.Frame(popup, bg="#d0d0d0")
        outer.pack(fill="both", expand=True)

        inner = tk.Frame(outer, bg="white", bd=0)
        inner.place(relx=0.02, rely=0.02, relwidth=0.96, relheight=0.96)

        header = tk.Frame(inner, bg="#6AA89F", height=50)
        header.pack(fill="x")

        tk.Label(
            header,
            text=title,
            bg="#6AA89F",
            fg="white",
            font=("Helvetica", 16, "bold")
        ).pack(pady=10)

        content = tk.Label(
            inner,
            text=text,
            bg="white",
            fg="#333",
            justify="left",
            font=("Helvetica", 11),
            wraplength=w - 60
        )
        content.pack(pady=20)

        close_btn = tk.Button(
            inner,
            text="Close",
            bg="#6AA89F",
            fg="white",
            activebackground="#5A948D",
            activeforeground="white",
            highlightbackground="#6AA89F",
            highlightthickness=0,
            borderwidth=0,
            font=("Helvetica", 12, "bold"),
            padx=25,
            pady=10,
            relief="flat",
            default="active",
            command=popup.destroy
        )
        close_btn.pack(pady=15)

    def action_categorical_summary(self):
        if not self.require_df(): return

        col = self.cat_var.get()
        if not col:
            messagebox.showinfo("Select column", "Choose a categorical column")
            return

        counts = self.df[col].value_counts()
        pct = (counts / counts.sum() * 100).round(2)

        txt = [f"Categorical Summary for '{col}'", "-" * 50]
        for val in counts.index:
            txt.append(f"{val}: {counts[val]} ({pct[val]}%)")

        txt.append("")
        txt.append(f"Unique categories: {counts.size}")
        txt.append(f"Most common: {counts.idxmax()}")

        self.write("\n".join(txt))
        self.clear_plot()

    def highlight_button(self, button):
        original_color = button.cget("background")

        def pulse(count=0):
            if count % 2 == 0:
                button.config(background="#A8D5CF")
            else:
                button.config(background=original_color)

            if count < 6:
                self.root.after(400, lambda: pulse(count + 1))
            else:
                button.config(background=original_color)

        pulse()

    def action_missing_heatmap(self):
        if not self.require_df():
            return
        try:
            fig = missing_heatmap_figure(self.df)
        except ValueError as e:
            self.show_error(e)
            return

        self.write("Missing heatmap displayed below.\n")
        self.show_fig(fig)

    def action_pairplot(self):
        if not self.require_df(): return
        try:
            fig = pairplot_figure(self.df)
            self.write("Pairplot displayed below.")
            self.show_fig(fig)
        except ValueError as e:
            self.write(str(e))

    def action_feature_importance(self):
        if not self.require_df():
            return

        target = self.cat_var.get()
        if not target:
            messagebox.showinfo(
                "Select target column",
                "Please choose a categorical column to use as the target for feature importance."
            )
            return

        self.clear_content()
        self.clear_plot()

        try:
            full_table = compute_feature_importance_table(self.df, target)

            rows = full_table.tolist()[:15]

            headers = ["Feature", "Importance"]
            fig = mint_table(headers, rows, fig_w=7, fig_h=0.6 + 0.3 * len(rows))

            self.show_fig(fig, parent=self.content_frame, scroll=False)

        except Exception as e:
            self.show_error(str(e))

    def update_dynamic_backgrounds(self):
        def recursive_set_bg(widget):
            if isinstance(widget, (tk.Frame, ttk.Frame, ttk.LabelFrame)):
                try:
                    widget.configure(background="#BCD0CE")
                except tk.TclError:
                    pass
            for child in widget.winfo_children():
                recursive_set_bg(child)

        recursive_set_bg(self.root)

    def show_error(self, msg):
        """
        Show an error dialog and also write the message in the center panel.
        """
        messagebox.showerror("Error", str(msg))
        self.write(f"Error:\n{msg}")

    def require_df(self):
        if self.df is None:
            messagebox.showinfo("No dataset", "Please load a CSV file first.")
            return False
        return True

    def clear_plot(self):
        if self.canvas:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None

    def write(self, msg):
        self.clear_content()

        self.text = tk.Label(
            self.content_frame,
            text=msg,
            bg="white",
            fg="#333",
            justify="left",
            anchor="nw",
            font=("Helvetica", 14),
            wraplength=850,
            bd=2,
            relief="groove",
            padx=10,
            pady=10
        )
        self.text.pack(fill="x", padx=20, pady=20)

    def show_fig(self, fig, parent=None, scroll=True):
        if parent is None:
            parent = self.content_frame

        self.last_fig = fig
        self.figures.append(fig)

        if scroll:
            container = tk.Frame(parent, bg="#BCD0CE")
            container.pack(fill="both", expand=True, pady=5)

            plot_canvas = tk.Canvas(
                container,
                bg="#BCD0CE",
                highlightthickness=0
            )
            vscroll = tk.Scrollbar(
                container,
                orient="vertical",
                command=plot_canvas.yview
            )
            hscroll = tk.Scrollbar(
                container,
                orient="horizontal",
                command=plot_canvas.xview
            )

            plot_canvas.configure(
                yscrollcommand=vscroll.set,
                xscrollcommand=hscroll.set
            )

            container.grid_rowconfigure(0, weight=1)
            container.grid_columnconfigure(0, weight=1)

            plot_canvas.grid(row=0, column=0, sticky="nsew")
            vscroll.grid(row=0, column=1, sticky="ns")
            hscroll.grid(row=1, column=0, sticky="ew")

            inner = tk.Frame(plot_canvas, bg="#BCD0CE")
            plot_canvas.create_window((0, 0), window=inner, anchor="nw")

            def _on_configure(event):
                plot_canvas.configure(scrollregion=plot_canvas.bbox("all"))

            inner.bind("<Configure>", _on_configure)

            def _on_mousewheel(event):
                plot_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

            def _on_shift_wheel(event):
                plot_canvas.xview_scroll(int(-1 * (event.delta / 120)), "units")

            def _bind_wheel(event):
                self.root.bind_all("<MouseWheel>", _on_mousewheel)
                self.root.bind_all("<Shift-MouseWheel>", _on_shift_wheel)

            def _unbind_wheel(event):
                self.root.unbind_all("<MouseWheel>")
                self.root.unbind_all("<Shift-MouseWheel>")

            inner.bind("<Enter>", _bind_wheel)
            inner.bind("<Leave>", _unbind_wheel)

            mpl_canvas = FigureCanvasTkAgg(fig, master=inner)
            mpl_canvas.draw()
            widget = mpl_canvas.get_tk_widget()
            widget.pack(fill="both", expand=True)

            plt.close(fig)
            return

        simple_container = tk.Frame(parent, bg="#BCD0CE")
        simple_container.pack(fill="x", expand=False, pady=5)

        canvas = FigureCanvasTkAgg(fig, master=simple_container)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="x", expand=False)

        plt.close(fig)

    def load_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if not path:
            return

        self.df = load_csv_file(path)
        self.update_columns()

        self.clear_content()
        banner = create_success_banner(self.content_frame, self.df, path)
        banner.pack(fill="x", padx=40, pady=30)

    def update_columns(self):
        for child in self.dropdown_frame.winfo_children():
            child.destroy()

        self.num_var = tk.StringVar()
        self.cat_var = tk.StringVar()

        if self.df is None:
            return

        numeric_cols = self.df.select_dtypes(include="number").columns.tolist()
        categorical_cols = self.df.select_dtypes(exclude="number").columns.tolist()

        if numeric_cols:
            num_box = ttk.LabelFrame(self.dropdown_frame, text="Numeric columns", padding=5)
            num_box.pack(fill=tk.X, pady=5)

            self.num_combo = ttk.Combobox(
                num_box,
                textvariable=self.num_var,
                values=numeric_cols,
                state="readonly",
                style="MintCombobox.TCombobox",
                width=18,
            )
            self.num_combo.pack(anchor="w", pady=4)

        if categorical_cols:
            cat_box = ttk.LabelFrame(self.dropdown_frame, text="Categorical columns", padding=5)
            cat_box.pack(fill=tk.X, pady=5)

            self.cat_combo = ttk.Combobox(
                cat_box,
                textvariable=self.cat_var,
                values=categorical_cols,
                state="readonly",
                style="MintCombobox.TCombobox",
                width=18,
            )
            self.cat_combo.pack(anchor="w", pady=4)

        from core.timeseries import detect_datetime_columns

        self.datetime_var = tk.StringVar()
        dt_cols = detect_datetime_columns(self.df)

        if dt_cols:
            dt_box = ttk.LabelFrame(self.dropdown_frame, text="Datetime columns", padding=5)
            dt_box.pack(fill=tk.X, pady=5)

            self.datetime_combo = ttk.Combobox(
                dt_box,
                textvariable=self.datetime_var,
                values=dt_cols,
                state="readonly",
                style="MintCombobox.TCombobox",
                width=18,
            )
            self.datetime_combo.pack(anchor="w", pady=4)



    def action_overview(self):
        if not self.require_df():
            return

        from core.insights import generate_overview_tables

        self.clear_content()

        container = tk.Frame(self.content_frame, bg="#BCD0CE")
        container.pack(fill="both", expand=True)

        canvas = tk.Canvas(container, bg="#BCD0CE", highlightthickness=0)

        scrollbar_y = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        scrollbar_x = ttk.Scrollbar(container, orient="horizontal", command=canvas.xview)

        canvas.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)

        scrollable_frame = tk.Frame(canvas, bg="#BCD0CE")
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar_y.pack(side="right", fill="y")
        scrollbar_x.pack(side="bottom", fill="x")

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _on_shift_mousewheel(event):
            canvas.xview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind_wheel(event):
            self.root.bind_all("<MouseWheel>", _on_mousewheel)
            self.root.bind_all("<Shift-MouseWheel>", _on_shift_mousewheel)

        def _unbind_wheel(event):
            self.root.unbind_all("<MouseWheel>")
            self.root.unbind_all("<Shift-MouseWheel>")

        scrollable_frame.bind("<Enter>", _bind_wheel)
        scrollable_frame.bind("<Leave>", _unbind_wheel)

        title1 = tk.Label(scrollable_frame, text="DATA OVERVIEW",
                          font=("Helvetica", 20, "bold"),
                          bg="#BCD0CE", fg="black")
        title1.pack(anchor="w", padx=10, pady=10)

        fig1, fig2, fig3 = generate_overview_tables(self.df)
        self.show_fig(fig1, parent=scrollable_frame, scroll=False)

        tk.Frame(scrollable_frame, height=20, bg="#BCD0CE").pack()

        title2 = tk.Label(scrollable_frame, text="NUMERICAL SUMMARY",
                          font=("Helvetica", 20, "bold"),
                          bg="#BCD0CE", fg="black")
        title2.pack(anchor="w", padx=10, pady=10)

        self.show_fig(fig2, parent=scrollable_frame, scroll=False)

        tk.Frame(scrollable_frame, height=20, bg="#BCD0CE").pack()

        title3 = tk.Label(scrollable_frame, text="CATEGORICAL SUMMARY",
                          font=("Helvetica", 20, "bold"),
                          bg="#BCD0CE", fg="black")
        title3.pack(anchor="w", padx=10, pady=10)

        self.show_fig(fig3, parent=scrollable_frame, scroll=False)

    def action_clean(self):
        if not self.require_df(): return
        self.df, txt = clean_dataframe(self.df)
        self.update_columns()
        self.clear_plot()
        self.write(txt)

    def action_outliers(self):
        if not self.require_df():
            return

        col = self.num_var.get()
        if not col:
            messagebox.showinfo("Select column", "Choose a numeric column")
            return

        self.clear_content()

        txt = detect_outliers_iqr_text(self.df[[col]])

        text_label = tk.Label(
            self.content_frame,
            text=txt,
            bg="#BCD0CE",
            fg="#333",
            justify="left",
            anchor="w",
            font=("Helvetica", 16),
            pady=10
        )
        text_label.pack(fill="x", padx=10, pady=(5, 15))

        fig, ax = plt.subplots(figsize=(7, 3))
        sns.boxplot(x=self.df[col].dropna(), ax=ax, color="#6AA89F")

        ax.set_title(f"IQR Outlier Detection for {col}", fontsize=18, weight="bold")
        ax.set_xlabel(col, fontsize=14)

        fig.tight_layout()

        self.show_fig(fig, scroll=False)

    def action_numeric_eda(self):
        if not self.require_df():
            return

        col = self.num_var.get()
        if not col:
            messagebox.showinfo("Select column", "Choose numeric column")
            return

        fig = numeric_hist_box_figure(self.df, col)
        self.write(f"Numeric EDA for '{col}'")
        self.show_fig(fig, scroll=False)

    def action_categorical_eda(self):
        if not self.require_df():
            return

        col = self.cat_var.get()
        if not col:
            messagebox.showinfo("Select column", "Choose categorical column")
            return

        try:
            fig = categorical_count_figure(self.df, col)
        except ValueError as e:
            self.show_error(e)
            return

        self.write(f"Categorical EDA for '{col}'")
        self.show_fig(fig)

    def action_corr(self):
        if not self.require_df(): return
        try:
            fig = corr_heatmap_figure(self.df)
            self.write("Correlation Heatmap")
            self.show_fig(fig)
        except ValueError as e:
            self.write(str(e))

    def action_shapiro(self):
        if not self.require_df():
            return

        col = self.num_var.get()
        if not col:
            messagebox.showinfo("Select column", "Choose numeric")
            return

        try:
            self.clear_content()

            fig, shapiro_results = run_shapiro_table(
                self.df,
                col,
                return_results=True
            )

            self.show_fig(fig, scroll=False)

            W_stat = shapiro_results["W"]
            p_value = shapiro_results["p"]
            decision = shapiro_results.get("decision", "")

            explanation = (
                f"\nShapiro–Wilk Normality Test for '{col}'\n"
                f"H₀ (Null Hypothesis): The data in '{col}' come from a normal distribution.\n"
                f"H₁ (Alternative Hypothesis): The data in '{col}' do not come from a normal distribution.\n\n"
                f"Test statistic (W): {W_stat:.4f}\n"
                f"p-value          : {p_value:.4f}\n\n"
                "Interpretation:\n"
            )

            if p_value < 0.05:
                explanation += (
                    "The p-value is below 0.05, so we reject H₀.\n"
                    f"This suggests that '{col}' is likely not normally distributed.\n\n"
                    "► Interpretation in simple terms:\n"
                    f"  The distribution of '{col}' deviates from a bell-shaped (normal) curve.\n"
                )
            else:
                explanation += (
                    "The p-value is greater than 0.05, so we fail to reject H₀.\n"
                    f"There is no strong evidence that '{col}' differs from a normal distribution.\n\n"
                    "► Interpretation in simple terms:\n"
                    f"  '{col}' can reasonably be treated as normally distributed.\n"
                )

            if decision:
                explanation += f"\nAutomatic decision: {decision}\n"

            self.text = tk.Text(self.content_frame, wrap="word", bg="#BCD0CE", font=("Helvetica", 12))
            self.text.tag_configure("padded", lmargin1=20, lmargin2=20)
            self.text.insert("1.0", explanation, "padded")
            self.text.config(state="disabled")
            self.text.pack(fill="both", expand=True, padx=10, pady=10)


        except StatsNotApplicable as e:
            self.write(str(e))

    def action_chi(self):
        if not self.require_df():
            return

        cat1 = self.cat_var.get()
        if not cat1:
            messagebox.showinfo("Select", "Choose a categorical column first")
            return

        def on_submit(cat2):
            self.clear_content()

            fig, chi_results = run_chi_square_table(
                self.df,
                cat1,
                cat2,
                return_results=True
            )
            self.show_fig(fig)

            chi2 = chi_results["chi2"]
            p_value = chi_results["p"]
            dof = chi_results["dof"]

            explanation = (
                f"\nChi-square Test of Independence\n"
                f"Variables: '{cat1}' and '{cat2}'\n\n"
                "Hypotheses:\n"
                f"  H₀: '{cat1}' and '{cat2}' are independent (no association).\n"
                f"  H₁: '{cat1}' and '{cat2}' are associated (not independent).\n\n"
                f"Test statistic (χ²): {chi2:.4f}\n"
                f"Degrees of freedom : {dof}\n"
                f"p-value            : {p_value:.4f}\n\n"
                "Interpretation:\n"
            )

            if p_value < 0.05:
                explanation += (
                    "The p-value is below 0.05, so we reject H₀.\n"
                    f"This suggests a statistically significant association between '{cat1}' and '{cat2}'.\n\n"
                    "► Interpretation in simple terms:\n"
                    f"  Knowing the value of '{cat1}' gives information about '{cat2}'.\n"
                )
            else:
                explanation += (
                    "The p-value is greater than 0.05, so we fail to reject H₀.\n"
                    f"There is no strong evidence of an association between '{cat1}' and '{cat2}'.\n\n"
                    "► Interpretation in simple terms:\n"
                    f"  '{cat1}' and '{cat2}' appear to be unrelated in this dataset.\n"
                )

            self.text = tk.Text(self.content_frame, wrap="word", bg="#BCD0CE", font=("Helvetica", 12))
            self.text.tag_configure("padded", lmargin1=20, lmargin2=20)
            self.text.insert("1.0", explanation, "padded")
            self.text.config(state="disabled")
            self.text.pack(fill="both", expand=True, padx=10, pady=10)

            self.clear_plot()

        open_second_categorical_popup(
            parent=self.root,
            df=self.df,
            first_col=cat1,
            style="MintCombobox.TCombobox",
            on_submit=on_submit
        )

    def action_anova(self):
        if not self.require_df():
            return

        num = self.num_var.get()
        cat = self.cat_var.get()

        if not num:
            messagebox.showinfo("Select column", "Choose a numeric column for ANOVA.")
            return

        if not cat:
            messagebox.showinfo(
                "Select column",
                "Choose a categorical column (with 2 or more groups) for ANOVA."
            )
            return

        if num not in self.df.columns:
            messagebox.showinfo("Column not found",
                                f"The numeric column '{num}' is not in the dataset anymore.")
            return

        if cat not in self.df.columns:
            messagebox.showinfo("Column not found",
                                f"The categorical column '{cat}' is not in the dataset anymore.")
            return

        try:
            self.clear_content()

            fig, anova_results = run_anova_table(self.df, num, cat, return_results=True)

            self.show_fig(fig, scroll=False)

            f_stat = anova_results["F"]
            p_value = anova_results["p"]
            decision = anova_results["decision"]

            explanation = (
                f"\nANOVA Hypotheses:\n"
                f"  H₀ (Null Hypothesis): The mean of '{num}' is the same across all '{cat}' groups.\n"
                f"  H₁ (Alternative Hypothesis): At least one group mean is different.\n\n"

                "Interpretation:\n"
            )

            if p_value < 0.05:
                explanation += (
                    f"The p-value is below 0.05, meaning there is a statistically significant difference\n"
                    f"in '{num}' between one or more groups of '{cat}'.\n"
                    f"This leads us to reject H₀ and accept that at least one mean differs.\n\n"
                    "► Interpretation in simple terms:\n"
                    f"  The category variable '{cat}' likely has an effect on the numeric variable '{num}'.\n"
                )
            else:
                explanation += (
                    f"The p-value is greater than 0.05, showing no significant evidence that\n"
                    f"the means of '{num}' differ between the groups of '{cat}'.\n"
                    f"We fail to reject H₀ — group differences can be explained by chance.\n\n"
                    "► Interpretation in simple terms:\n"
                    f"  The category variable '{cat}' probably does not influence '{num}' values.\n"
                )

            self.text = tk.Text(self.content_frame, wrap="word", bg="#BCD0CE", font=("Helvetica", 12))
            self.text.tag_configure("padded", lmargin1=20, lmargin2=20)
            self.text.insert("1.0", explanation, "padded")
            self.text.config(state="disabled")
            self.text.pack(fill="both", expand=True, padx=10, pady=10)

        except StatsNotApplicable as e:
            self.write(str(e))


    def action_ttest(self):
        if not self.require_df():
            return

        num = self.num_var.get()
        cat = self.cat_var.get()

        if not num:
            messagebox.showinfo("Select column", "Choose a numeric column for the t-test.")
            return

        if not cat:
            messagebox.showinfo(
                "Select column",
                "Choose a categorical column with exactly 2 groups for the t-test."
            )
            return

        if num not in self.df.columns:
            messagebox.showinfo("Column not found",
                                f"The numeric column '{num}' is not in the dataset anymore.")
            return

        if cat not in self.df.columns:
            messagebox.showinfo("Column not found",
                                f"The categorical column '{cat}' is not in the dataset anymore.")
            return

        try:
            self.clear_content()

            fig, ttest_results = run_ttest_table(
                self.df,
                num,
                cat,
                return_results=True
            )
            self.show_fig(fig, scroll=False)

            t_stat = ttest_results["t"]
            df_ = ttest_results["df"]
            p_value = ttest_results["p"]
            group1_name = ttest_results.get("group1", "Group 1")
            group2_name = ttest_results.get("group2", "Group 2")
            mean1 = ttest_results.get("mean1", None)
            mean2 = ttest_results.get("mean2", None)

            explanation = (
                f"\nIndependent Samples t-test\n"
                f"Numeric variable: '{num}'\n"
                f"Grouping variable: '{cat}' ({group1_name} vs {group2_name})\n\n"
                "Hypotheses:\n"
                f"  H₀: The mean of '{num}' is the same for {group1_name} and {group2_name}.\n"
                f"  H₁: The mean of '{num}' is different between the two groups.\n\n"
                f"Test statistic (t): {t_stat:.4f}\n"
                f"Degrees of freedom: {df_:.1f}\n"
                f"p-value           : {p_value:.4f}\n\n"
                "Interpretation:\n"
            )

            if p_value < 0.05:
                explanation += (
                    "The p-value is below 0.05, indicating a statistically significant difference\n"
                    f"in '{num}' between {group1_name} and {group2_name}.\n"
                    "We reject H₀ and conclude that the group means are different.\n\n"
                    "► Interpretation in simple terms:\n"
                    f"  The category '{cat}' seems to have an effect on '{num}'.\n"
                )
            else:
                explanation += (
                    "The p-value is greater than 0.05, so there is no strong evidence of a difference\n"
                    f"in '{num}' between {group1_name} and {group2_name}.\n"
                    "We fail to reject H₀ — any difference can be due to random variation.\n\n"
                    "► Interpretation in simple terms:\n"
                    f"  The category '{cat}' probably does not change '{num}' very much.\n"
                )

            if mean1 is not None and mean2 is not None:
                explanation += (
                    f"\nGroup means:\n"
                    f"  {group1_name}: {mean1:.3f}\n"
                    f"  {group2_name}: {mean2:.3f}\n"
                )

            self.text = tk.Text(self.content_frame, wrap="word", bg="#BCD0CE", font=("Helvetica", 12))
            self.text.tag_configure("padded", lmargin1=20, lmargin2=20)
            self.text.insert("1.0", explanation, "padded")
            self.text.config(state="disabled")
            self.text.pack(fill="both", expand=True, padx=10, pady=10)


        except StatsNotApplicable as e:
            self.write(str(e))

    def action_normal(self):
        if not self.require_df():
            return

        col = self.num_var.get()
        if not col:
            messagebox.showinfo("Select column", "Choose numeric")
            return

        try:
            fig, mu, sigma = normal_fit_figure(self.df, col)
            self.write(f"μ={mu:.3f}, σ={sigma:.3f}")
            self.show_fig(fig, scroll=False)
        except StatsNotApplicable as e:
            self.write(str(e))
        except:
            self.write("Normal fit unavailable")

    def action_insights(self):
        self.clear_content()

        table = insights_table(self.df)

        headers = ["Column", "Missing %"]
        fig = mint_table(headers, table, fig_w=6, fig_h=0.5 + 0.25 * len(table))

        canvas = FigureCanvasTkAgg(fig, master=self.content_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def action_train_ml(self):
        if not self.require_df():
            return

        target = self.cat_var.get()
        if not target:
            messagebox.showinfo(
                "Select target column",
                "Please choose a categorical target column before training."
            )
            return

        self.clear_content()
        self.clear_plot()

        try:
            summary_dict, report_table, cm, names = run_basic_classification(self.df, target)

            ml_frame = self.make_scrollable_frame()

            summary_text = (
                f"Classification Summary for '{summary_dict['target']}'\n"
                f"Number of classes: {summary_dict['num_classes']}\n"
                f"Class labels: {', '.join(summary_dict['class_labels'])}\n\n"
                f"Train/Test split: 75% / 25%\n\n"
                f"Model Accuracies:\n"
                f"• Logistic Regression: {summary_dict['model_accuracies']['Logistic Regression']:.4f}\n"
                f"• Random Forest: {summary_dict['model_accuracies']['Random Forest']:.4f}\n\n"
            )

            self.text = tk.Text(
                ml_frame,
                wrap="word",
                bg="white",
                fg="#333",
                font=("Helvetica", 12),
                height=10,
                padx=5,
                pady=5,
                borderwidth=0,
                highlightthickness=0
            )

            self.text.tag_configure("padded", lmargin1=10, lmargin2=10)
            self.text.insert("1.0", summary_text, "padded")
            self.text.config(state="disabled")

            self.text.pack(fill="both", expand=True, padx=10, pady=10)

            import matplotlib.pyplot as plt
            from matplotlib.colors import LinearSegmentedColormap

            MINT = "#6AA89F"
            MINT_LIGHT = "#D7EEEA"

            fig_table, ax_table = plt.subplots(figsize=(7, 2.8))
            ax_table.axis("off")

            col_labels = ["Class", "Precision", "Recall", "F1-score", "Support"]

            table = ax_table.table(
                cellText=report_table,
                colLabels=col_labels,
                loc="center",
                cellLoc="center"
            )

            table.auto_set_font_size(False)
            table.set_fontsize(11)

            for key, cell in table.get_celld().items():
                cell.set_edgecolor(MINT)
                if key[0] == 0:
                    cell.set_facecolor(MINT_LIGHT)
                    cell.set_text_props(weight="bold")

            fig_table.tight_layout(pad=0.3)

            self.show_fig(fig_table, parent=ml_frame, scroll=False)

            mint_cmap = LinearSegmentedColormap.from_list("mint_cmap", [MINT_LIGHT, MINT])

            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                xticklabels=names,
                yticklabels=names,
                cmap=mint_cmap,
                linewidths=1,
                linecolor="white",
                cbar=False,
                ax=ax,
                annot_kws={"size": 16, "weight": "bold", "color": "#333"}
            )

            ax.set_title("Confusion Matrix", fontsize=20, weight="bold")
            ax.set_xlabel("Predicted", fontsize=16)
            ax.set_ylabel("Actual", fontsize=16)

            fig.tight_layout()
            self.show_fig(fig, parent=ml_frame, scroll=False)

        except MLNotApplicable as e:
            self.show_error(e)
            return

    def export_plot(self):
        if not self.figures:
            messagebox.showinfo("No plots", "There are no plots to export.")
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")],
            title="Save all plots as one PNG"
        )
        if not path:
            return

        import io
        from PIL import Image

        pil_images = []

        for fig in self.figures:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
            buf.seek(0)
            pil_images.append(Image.open(buf))

        widths = [img.width for img in pil_images]
        heights = [img.height for img in pil_images]

        final_width = max(widths)
        final_height = sum(heights)

        final_img = Image.new("RGB", (final_width, final_height), color=(255, 255, 255))

        y_offset = 0
        for img in pil_images:
            final_img.paste(img, (0, y_offset))
            y_offset += img.height

        final_img.save(path)

        messagebox.showinfo(
            "Export Complete",
            f"All plots were combined into ONE PNG:\n{path}"
        )

    def export_text(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text File", "*.txt"), ("All Files", "*.*")]
        )
        if not path:
            return

        text_content = ""

        try:
            if isinstance(self.text, tk.Label):
                text_content = (self.text.cget("text") or "").strip()
            else:
                text_content = self.text.get("1.0", tk.END).strip()
        except Exception:
            text_content = ""

        if text_content:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text_content)
            messagebox.showinfo("Export", f"Text exported successfully to:\n{path}")
        else:
            messagebox.showinfo("No text", "There is no text to export right now.")


if __name__ == "__main__":
    root = tk.Tk()
    app = EDAApp(root)
    root.mainloop()