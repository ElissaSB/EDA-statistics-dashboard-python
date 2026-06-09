ttk.Label(panel, text="Target column (for ML)").pack()
self.target_var = tk.StringVar()
self.target_combo = ttk.Combobox(panel, textvariable=self.target_var, state="readonly")
self.target_combo.pack(fill=tk.X, pady=5)
