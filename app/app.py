"""Desktop app: load a table, train a model, see how well it predicts."""
import customtkinter as ctk
import pandas as pd
from tkinter import filedialog, messagebox
from tkinter import ttk 

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np 
import queue
import threading
import json 
from PIL import Image 
import os 

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

import xgboost as xgb

from genetic_search import FOREST_GRID, XGBOOST_GRID, GeneticAlgorithmOptimizer

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("Data Analysis & Visualization Tool")
        self.geometry("1200x750")

        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=0)
        self.grid_rowconfigure(2, weight=1) 
        self.grid_columnconfigure(0, weight=1)

        self.precomputed_ai_results = self.load_precomputed_ai_data(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "metrics_data.json"))

        # Jobs from the training thread (only the main thread may touch the window)
        self.window_jobs = queue.Queue()
        self.check_window_jobs()

        # Feature importances of the last model that was run: (names, values)
        self.last_importances = None

        self.file_frame = ctk.CTkFrame(self)
        self.file_frame.grid(row=0, column=0, padx=20, pady=(10, 0), sticky="ew")
        self.file_frame.grid_columnconfigure(1, weight=5)
        self.file_frame.grid_columnconfigure(2, weight=0)
        self.file_frame.grid_columnconfigure(3, weight=0)

        self.file_label = ctk.CTkLabel(self.file_frame, text="Selected File:")
        self.file_label.grid(row=0, column=0, padx=(0, 10))

        self.file_path_entry = ctk.CTkEntry(self.file_frame, placeholder_text="No file selected")
        self.file_path_entry.grid(row=0, column=1, sticky="ew")

        self.browse_button = ctk.CTkButton(self.file_frame, text="Browse", command=self.browse_file, width=140)
        self.browse_button.grid(row=0, column=2, padx=(10, 0))

        self.feature_importance_button = ctk.CTkButton(self.file_frame, text="Feature Importance", 
                                                        command=self.show_feature_importance, width=140)
        self.feature_importance_button.grid(row=0, column=3, padx=(10, 0))

        self.dataset = None

        self.ai_display_frame = ctk.CTkFrame(self)
        self.ai_display_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        self.ai_display_frame.grid_columnconfigure(0, weight=0)
        self.ai_display_frame.grid_columnconfigure(1, weight=1)
        self.ai_display_frame.grid_columnconfigure(2, weight=0)
        self.ai_display_frame.grid_columnconfigure(3, weight=1)
        self.ai_display_frame.grid_columnconfigure(4, weight=0)
        self.ai_display_frame.grid_columnconfigure(5, weight=1)
        self.ai_display_frame.grid_columnconfigure(6, weight=0)
        self.ai_display_frame.grid_columnconfigure(7, weight=0)


        self.ai_model_label = ctk.CTkLabel(self.ai_display_frame, text="AI Model Type:")
        self.ai_model_label.grid(row=0, column=0, padx=(0,5), pady=10, sticky="w")
        self.ai_model_combobox = ctk.CTkComboBox(self.ai_display_frame, 
                                                   values=["Random Forest", "Random Forest (GA)", 
                                                           "XGBoost", "XGBoost (GA)"])
        self.ai_model_combobox.grid(row=0, column=1, padx=(0, 20), pady=10, sticky="ew")
        self.ai_model_combobox.set("Random Forest")

        self.eval_metric_label = ctk.CTkLabel(self.ai_display_frame, text="Eval Metric:")
        self.eval_metric_label.grid(row=0, column=2, padx=(0, 5), pady=10, sticky="w")
        self.eval_metric_combobox = ctk.CTkComboBox(self.ai_display_frame, values=["R-squared"])
        self.eval_metric_combobox.grid(row=0, column=3, padx=(0, 20), pady=10, sticky="ew") 
        self.eval_metric_combobox.set("R-squared")
        
        self.target_var_label = ctk.CTkLabel(self.ai_display_frame, text="Target Variable:")
        self.target_var_label.grid(row=0, column=4, padx=(0, 5), pady=10, sticky="w")
        self.target_var_combobox = ctk.CTkComboBox(self.ai_display_frame, values=[""])
        self.target_var_combobox.grid(row=0, column=5, padx=(0, 20), pady=10, sticky="ew") 
        self.target_var_combobox.set("")

        self.view_metrics_button = ctk.CTkButton(self.ai_display_frame, text="View Metrics", 
                                                 command=self.on_view_metrics, width=140)
        self.view_metrics_button.grid(row=0, column=6, padx=(10, 10), pady=10, sticky="ew") 

        self.run_ai_model_button = ctk.CTkButton(self.ai_display_frame, text="Run", 
                                                 command=self.on_run_ai_model, width=140)
        self.run_ai_model_button.grid(row=0, column=7, padx=(0, 0), pady=10, sticky="ew") 
        
        # New frame to display the loaded data
        self.data_display_frame = ctk.CTkFrame(self)
        self.data_display_frame.grid(row=2, column=0, padx=0, pady=0, sticky="nsew")
        self.data_display_frame.grid_columnconfigure(0, weight=1)
        self.data_display_frame.grid_rowconfigure(0, weight=1)
        self.tree = None
        self.vsb = None
        self.hsb = None

        # AI Results Frame moved to row 2, and placed on top
        self.ai_results_frame = ctk.CTkFrame(self)
        self.ai_results_frame.grid(row=2, column=0, padx=0, pady=0, sticky="nsew")
        self.ai_results_frame.grid_columnconfigure(0, weight=2, uniform="group1") 
        self.ai_results_frame.grid_columnconfigure(1, weight=1, uniform="group1")
        self.ai_results_frame.grid_rowconfigure(0, weight=1)

        self.ai_plot_frame = ctk.CTkFrame(self.ai_results_frame)
        self.ai_plot_frame.grid(row=0, column=0, padx=(10, 5), pady=10, sticky="nsew")
        self.ai_plot_frame.grid_rowconfigure(0, weight=1)
        self.ai_plot_frame.grid_columnconfigure(0, weight=1)

        self.figure = plt.Figure(figsize=(6, 5), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.ai_plot_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(side=ctk.TOP, fill=ctk.BOTH, expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.ai_plot_frame)
        self.toolbar.update()
        self.toolbar.pack(side=ctk.BOTTOM, fill=ctk.X)

        self.ai_info_frame = ctk.CTkFrame(self.ai_results_frame)
        self.ai_info_frame.grid(row=0, column=1, padx=(5, 10), pady=10, sticky="nsew")
        self.ai_info_frame.grid_rowconfigure(0, weight=0)
        self.ai_info_frame.grid_rowconfigure(1, weight=1)
        self.ai_info_frame.grid_columnconfigure(0, weight=1)
        self.ai_info_frame.grid_columnconfigure(1, weight=1)

        self.stats_frame = ctk.CTkFrame(self.ai_info_frame)
        self.stats_frame.grid(row=0, column=0, columnspan=2, padx=5, pady=5, sticky="ew")
        self.stats_frame.grid_columnconfigure((0, 1), weight=1)
        self.stats_frame.grid_rowconfigure((0, 1), weight=1)
        
        self.r2_label = ctk.CTkLabel(self.stats_frame, text="R-squared: N/A", font=ctk.CTkFont(weight="bold"))
        self.r2_label.grid(row=0, column=0, padx=5, pady=5, sticky="w")
        self.mse_label = ctk.CTkLabel(self.stats_frame, text="MSE: N/A", font=ctk.CTkFont(weight="bold"))
        self.mse_label.grid(row=0, column=1, padx=5, pady=5, sticky="w")
        self.rmse_label = ctk.CTkLabel(self.stats_frame, text="RMSE: N/A", font=ctk.CTkFont(weight="bold"))
        self.rmse_label.grid(row=1, column=0, padx=5, pady=5, sticky="w")
        self.mae_label = ctk.CTkLabel(self.stats_frame, text="MAE: N/A", font=ctk.CTkFont(weight="bold"))
        self.mae_label.grid(row=1, column=1, padx=5, pady=5, sticky="w")
        
        self.stats_frame.grid_remove()

        self.target_var_display_label = ctk.CTkLabel(self.ai_info_frame, text="Target Variable: N/A", font=ctk.CTkFont(weight="bold"), anchor="w")
        self.target_var_display_label.grid(row=1, column=0, columnspan=2, padx=5, pady=5, sticky="w")

        self.input_vars_label = ctk.CTkLabel(self.ai_info_frame, text="Input Variables:", font=ctk.CTkFont(weight="bold"), anchor="w")
        self.input_vars_label.grid(row=2, column=0, padx=5, pady=(5,0), sticky="w")

        self.feature_percentages_label = ctk.CTkLabel(self.ai_info_frame, text="Percentages:", font=ctk.CTkFont(weight="bold"), anchor="w")
        self.feature_percentages_label.grid(row=2, column=1, padx=5, pady=(5,0), sticky="w")

        self.input_vars_left_textbox = ctk.CTkTextbox(self.ai_info_frame, height=200, wrap="word", state="disabled")
        self.input_vars_left_textbox.grid(row=3, column=0, padx=5, pady=(0,5), sticky="nsew")

        self.feature_percentages_textbox = ctk.CTkTextbox(self.ai_info_frame, height=200, wrap="word", state="disabled") 
        self.feature_percentages_textbox.grid(row=3, column=1, padx=5, pady=(0,5), sticky="nsew")

        self.ai_info_frame.grid_rowconfigure(3, weight=1)

        self.pie_chart_frame = ctk.CTkFrame(self.ai_info_frame)
        self.pie_chart_frame.grid(row=4, column=0, columnspan=2, padx=5, pady=(5, 5), sticky="nsew")
        self.pie_chart_frame.grid_columnconfigure(0, weight=1)
        self.pie_chart_frame.grid_rowconfigure(0, weight=1)
        self.ai_info_frame.grid_rowconfigure(4, weight=1)
        
        self.pie_chart_figure = plt.Figure(figsize=(3.5, 3.5), dpi=80) 
        self.pie_chart_ax = self.pie_chart_figure.add_subplot(111)
        self.pie_chart_canvas = FigureCanvasTkAgg(self.pie_chart_figure, master=self.pie_chart_frame)
        self.pie_chart_canvas_widget = self.pie_chart_canvas.get_tk_widget()
        self.pie_chart_canvas_widget.pack(fill=ctk.BOTH, expand=True)
        self.pie_chart_frame.grid_remove()
        
        self.clear_plot()
        self.clear_stats()
        self.clear_data_view()
        self.ai_results_frame.tkraise()

    def load_precomputed_ai_data(self, file_path):
        """Loads pre-computed AI results from a JSON file."""
        try:
            with open(file_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            messagebox.showwarning("Data Load Error", f"Pre-computed AI data file not found at: {file_path}\n"
                                                      "Please ensure 'metrics_data.json' exists and is correctly formatted.")
            return {}
        except json.JSONDecodeError:
            messagebox.showwarning("Data Load Error", f"Error decoding JSON from: {file_path}\n"
                                                      "Please ensure the file is a valid JSON.")
            return {}
        except Exception as e:
            messagebox.showwarning("Data Load Error", f"An unexpected error occurred while loading pre-computed data: {e}")
            return {}

    def browse_file(self):
        """Opens a file dialog to select CSV or XLSX files and loads them."""
        file_path = filedialog.askopenfilename(
            filetypes=[("Data files", "*.csv *.xlsx"), ("All files", "*.*")]
        )
        if file_path:
            self.file_path_entry.delete(0, ctk.END)
            self.file_path_entry.insert(0, file_path)
            self.load_file(file_path)

    def load_file(self, file_path):
        """Loads the selected file into a pandas DataFrame and updates the GUI."""
        try:
            if file_path.endswith('.csv'):
                self.dataset = pd.read_csv(file_path)
            elif file_path.endswith('.xlsx'):
                self.dataset = pd.read_excel(file_path)
            else:
                messagebox.showerror("Error", "Unsupported file type. Please select a .csv or .xlsx file.")
                self.dataset = None
                self.clear_stats()
                self.clear_data_view()
                return

            if self.dataset is not None:
                self.populate_target_combobox(self.dataset.select_dtypes(include=np.number).columns.tolist())
                messagebox.showinfo("Success", "File loaded successfully!")
                self.toggle_display("data")
                self.display_dataset()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load file: {e}")
            self.dataset = None
            self.clear_stats()
            self.clear_data_view()

    def toggle_display(self, view):
        """Toggles between the data display and AI results frames."""
        if view == "data":
            self.data_display_frame.tkraise()
        elif view == "ai":
            self.ai_results_frame.tkraise()

    def display_dataset(self):
        """Populates the Treeview with DataFrame content within the main window."""
        if self.dataset is None:
            return
            
        if self.tree:
            self.tree.destroy()
            self.vsb.destroy()
            self.hsb.destroy()
        
        self.data_display_frame.grid_rowconfigure(0, weight=1)
        self.data_display_frame.grid_columnconfigure(0, weight=1)

        columns = list(self.dataset.columns)
        self.tree = ttk.Treeview(self.data_display_frame, columns=columns, show='headings')
        self.tree.grid(row=0, column=0, sticky="nsew")

        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, anchor="center")

        self.vsb = ttk.Scrollbar(self.data_display_frame, orient="vertical", command=self.tree.yview)
        self.vsb.grid(row=0, column=1, sticky='ns')
        self.hsb = ttk.Scrollbar(self.data_display_frame, orient="horizontal", command=self.tree.xview)
        self.hsb.grid(row=1, column=0, sticky='ew')
        self.tree.configure(yscrollcommand=self.vsb.set, xscrollcommand=self.hsb.set)

        for index, row in self.dataset.iterrows():
            self.tree.insert("", "end", values=list(row))
            
    def clear_data_view(self):
        """Clears the data display Treeview and hides the frame."""
        if self.tree:
            self.tree.destroy()
            self.vsb.destroy()
            self.hsb.destroy()

    def populate_target_combobox(self, columns):
        """
        Populates the target variable combobox with numeric columns.
        """
        self.target_var_combobox.configure(values=[""] + columns)
        self.target_var_combobox.set("")
        self.update_idletasks()

    def clear_plot(self):
        """Clears the Matplotlib plot area and displays a placeholder message."""
        self.ax.clear()
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.text(0.5, 0.5, "Actual vs. Predicted Plot\nWill be shown here.",
                     horizontalalignment='center', verticalalignment='center',
                     transform=self.ax.transAxes, fontsize=12, color='gray')
        self.canvas.draw()
    
    def clear_stats(self):
        """Resets the statistics labels and hides the stats frames."""
        self.r2_label.configure(text="R-squared: N/A")
        self.mse_label.configure(text="MSE: N/A")
        self.rmse_label.configure(text="RMSE: N/A")
        self.mae_label.configure(text="MAE: N/A")
        self.target_var_display_label.configure(text="Target Variable: N/A")
        
        self.input_vars_left_textbox.configure(state="normal")
        self.input_vars_left_textbox.delete("1.0", ctk.END)
        self.input_vars_left_textbox.configure(state="disabled")

        self.feature_percentages_textbox.configure(state="normal")
        self.feature_percentages_textbox.delete("1.0", ctk.END)
        self.feature_percentages_textbox.configure(state="disabled")

        self.stats_frame.grid_remove()
        self.pie_chart_frame.grid_remove()


    def show_feature_importance(self):
        """
        Displays a bar chart and a radar chart of the last model's feature importances.
        """
        # No model has been run yet
        if self.last_importances is None:
            messagebox.showinfo("Feature Importance", "Run a model first.")
            return

        try:
            plot_window = ctk.CTkToplevel(self)
            plot_window.title("Feature Importance Charts")
            plot_window.geometry("1000x600")
            plot_window.transient(self)
            plot_window.grab_set()
            plot_window.protocol("WM_DELETE_WINDOW", lambda: self.on_metrics_window_close(plot_window))
            
            plot_window.grid_columnconfigure(0, weight=1)
            plot_window.grid_rowconfigure(0, weight=1)

            plot_frame = ctk.CTkFrame(plot_window)
            plot_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
            plot_frame.grid_rowconfigure(0, weight=1)
            plot_frame.grid_columnconfigure(0, weight=1)

            feature_importance_figure = plt.Figure(figsize=(10, 5), dpi=100)
            canvas = FigureCanvasTkAgg(feature_importance_figure, master=plot_frame)
            canvas_widget = canvas.get_tk_widget()
            canvas_widget.pack(side=ctk.TOP, fill=ctk.BOTH, expand=True)

            toolbar = NavigationToolbar2Tk(canvas, plot_frame)
            toolbar.update()
            toolbar.pack(side=ctk.BOTTOM, fill=ctk.X)

            # Biggest importance first, top 8 only so the labels stay readable
            feature_names, feature_values = self.last_importances
            order = np.argsort(-feature_values)[:8]
            top_names = np.array(feature_names)[order]
            top_values = feature_values[order]

            # Bar chart of the importances
            ax_bar = feature_importance_figure.add_subplot(121)
            ax_bar.barh(top_names[::-1], top_values[::-1], color='teal')
            ax_bar.set_title('Feature Importances (Bar Chart)', fontsize=12, pad=20)

            # Radar chart: angle(k) = 2 pi k / n, first point repeated to close the shape
            ax_radar = feature_importance_figure.add_subplot(122, polar=True)
            angles = np.linspace(0, 2 * np.pi, len(top_names), endpoint=False)
            closed_angles = np.append(angles, angles[0])
            closed_values = np.append(top_values, top_values[0])
            ax_radar.plot(closed_angles, closed_values, linewidth=2, color='teal')
            ax_radar.fill(closed_angles, closed_values, alpha=0.25, color='teal')
            ax_radar.set_xticks(angles)
            ax_radar.set_xticklabels(top_names, size=8)
            ax_radar.set_title('Feature Importances (Radar Chart)', fontsize=12, y=1.05, pad=20)

            feature_importance_figure.subplots_adjust(left=0.2, top=0.82, wspace=0.45)
            canvas.draw_idle()

        except Exception as e:
            messagebox.showerror("Plotting Error", f"An error occurred while displaying feature importance charts: {e}")
            
    def on_view_metrics(self):
        """
        Displays model metrics, hyperparameters (search space), and best parameters
        along with a scatter plot (or image) of actual vs. predicted values in a new Toplevel window.
        """
        selected_model = self.ai_model_combobox.get()
        model_data = self.precomputed_ai_results.get(selected_model)

        if not model_data:
            messagebox.showwarning("Data Not Found", f"No pre-computed data found for '{selected_model}'.")
            return

        metrics_window = ctk.CTkToplevel(self)
        metrics_window.title(f"{selected_model} Model Metrics & Plots")
        metrics_window.geometry("900x650") 
        metrics_window.transient(self) 
        metrics_window.grab_set()       
        metrics_window.protocol("WM_DELETE_WINDOW", lambda: self.on_metrics_window_close(metrics_window))

        metrics_window.grid_columnconfigure(0, weight=1) 
        metrics_window.grid_columnconfigure(1, weight=1) 
        metrics_window.grid_rowconfigure(0, weight=1)    

        plot_frame = ctk.CTkFrame(metrics_window)
        plot_frame.grid(row=0, column=0, padx=5, pady=5, sticky="nsew") 
        plot_frame.grid_rowconfigure(0, weight=1)
        plot_frame.grid_columnconfigure(0, weight=1)

        plot_data = model_data.get("plot_data", {}) 
        image_path_relative = plot_data.get("image_path")

        if image_path_relative:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            full_image_path = os.path.join(script_dir, image_path_relative)

            try:
                img = Image.open(full_image_path)
                
                max_width = 550  
                max_height = 600 
                
                img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
                
                ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(img.width, img.height))
                
                image_label = ctk.CTkLabel(plot_frame, image=ctk_img, text="")
                image_label.image = ctk_img 
                image_label.pack(expand=True, fill="both")

            except FileNotFoundError:
                messagebox.showwarning("Image Not Found", f"Plot image not found at: {full_image_path}. Falling back to dynamic plot if data available.")
                self._display_dynamic_scatter_plot(plot_frame, plot_data, selected_model)
            except Exception as e:
                messagebox.showwarning("Image Load Error", f"Error loading image '{full_image_path}': {e}. Falling back to dynamic plot if data available.")
                self._display_dynamic_scatter_plot(plot_frame, plot_data, selected_model)
        elif "actual_values" in plot_data and "predicted_values" in plot_data:
            self._display_dynamic_scatter_plot(plot_frame, plot_data, selected_model)
        else:
            no_plot_label = ctk.CTkLabel(plot_frame, text="No plot data or image available for this model.", font=ctk.CTkFont(size=12))
            no_plot_label.pack(expand=True, fill="both", padx=20, pady=20)


        right_info_frame = ctk.CTkFrame(metrics_window)
        right_info_frame.grid(row=0, column=1, padx=5, pady=5, sticky="nsew") 
        right_info_frame.grid_rowconfigure((0, 1, 2), weight=1) 
        right_info_frame.grid_columnconfigure(0, weight=1)


        metrics_section_frame = ctk.CTkFrame(right_info_frame)
        metrics_section_frame.grid(row=0, column=0, padx=5, pady=(5, 2), sticky="nsew")
        metrics_section_frame.grid_columnconfigure(0, weight=1) 
        metrics_section_frame.grid_rowconfigure(1, weight=1) 

        metrics_label = ctk.CTkLabel(metrics_section_frame, text="Metrics:", font=ctk.CTkFont(weight="bold", size=14))
        metrics_label.grid(row=0, column=0, padx=5, pady=(0, 5), sticky="w")
        
        metrics_text = ""
        for metric, value in model_data.get("metrics", {}).items():
            if value is not None:
                metrics_text += f"{metric}: {value:.4f}\n"
            else:
                metrics_text += f"{metric}: N/A\n"
        
        metrics_display = ctk.CTkTextbox(metrics_section_frame, height=80, wrap="word", activate_scrollbars=True)
        metrics_display.insert("end", metrics_text)
        metrics_display.configure(state="disabled") 
        metrics_display.grid(row=1, column=0, padx=5, pady=(0, 0), sticky="nsew")


        hp_search_section_frame = ctk.CTkFrame(right_info_frame)
        hp_search_section_frame.grid(row=1, column=0, padx=5, pady=2, sticky="nsew")
        hp_search_section_frame.grid_columnconfigure(0, weight=1)
        hp_search_section_frame.grid_rowconfigure(1, weight=1)

        hp_search_label = ctk.CTkLabel(hp_search_section_frame, text="Hyperparameters (Search Space):", font=ctk.CTkFont(weight="bold", size=14))
        hp_search_label.grid(row=0, column=0, padx=5, pady=(0, 5), sticky="w")

        # Show the same settings the genetic search chooses from
        param_grid = {}
        if selected_model == "XGBoost (GA)":
            param_grid = XGBOOST_GRID
        elif selected_model == "Random Forest (GA)":
            param_grid = FOREST_GRID

        param_grid_text = ""
        for param, values in param_grid.items():
            param_grid_text += f"{param}: {values}\n"
        
        hp_search_display = ctk.CTkTextbox(hp_search_section_frame, height=80, wrap="word", activate_scrollbars=True)
        hp_search_display.insert("end", param_grid_text)
        hp_search_display.configure(state="disabled") 
        hp_search_display.grid(row=1, column=0, padx=5, pady=(0, 0), sticky="nsew")

        best_params_section_frame = ctk.CTkFrame(right_info_frame)
        best_params_section_frame.grid(row=2, column=0, padx=5, pady=(2, 5), sticky="nsew")
        best_params_section_frame.grid_columnconfigure(0, weight=1)
        best_params_section_frame.grid_rowconfigure(1, weight=1)

        best_params_label = ctk.CTkLabel(best_params_section_frame, text="Best Parameters:", font=ctk.CTkFont(weight="bold", size=14))
        best_params_label.grid(row=0, column=0, padx=5, pady=(0, 5), sticky="w") 

        best_params_text = ""
        best_hp_data = model_data.get("hyperparameters", {})
        if best_hp_data:
            for hp, value in best_hp_data.items():
                best_params_text += f"{hp}: {value}\n"
        else:
            best_params_text = "N/A (No best parameters found in data)\n"

        best_params_display = ctk.CTkTextbox(best_params_section_frame, height=80, wrap="word", activate_scrollbars=True)
        best_params_display.insert("end", best_params_text)
        best_params_display.configure(state="disabled") 
        best_params_display.grid(row=1, column=0, padx=5, pady=(0, 0), sticky="nsew")
        
    def on_metrics_window_close(self, window):
        """
        Handles the closing of the metrics window by destroying it and
        releasing the grab, allowing the main window to be used again.
        """
        window.grab_release()
        window.destroy()

    def on_run_ai_model(self):
        """
        Starts a new thread to run the AI model analysis.
        """
        if self.dataset is None or self.dataset.empty:
            messagebox.showerror("Error", "Please load a file first.")
            return
        
        target_variable = self.target_var_combobox.get()
        if not target_variable:
            messagebox.showerror("Error", "Please select a target variable.")
            return
        
        numeric_cols = self.dataset.select_dtypes(include=np.number).columns.tolist()
        if target_variable not in numeric_cols:
            messagebox.showerror("Error", f"'{target_variable}' is not a valid numeric column. Please select a valid target variable.")
            return

        self.run_ai_model_button.configure(state="disabled", text="Running...")
        self.clear_plot()
        self.clear_stats()
        
        self.toggle_display("ai")
        
        selected_model_type = self.ai_model_combobox.get()
        threading.Thread(target=self.run_model_and_plot, args=(target_variable, selected_model_type), daemon=True).start()


    def run_on_window(self, function, *arguments):
        """Ask the window's own thread to call function(*arguments)."""
        self.window_jobs.put((function, arguments))

    def check_window_jobs(self):
        """Do the jobs the training thread left, then look again in 100 ms."""
        while not self.window_jobs.empty():
            function, arguments = self.window_jobs.get()
            function(*arguments)
        self.after(100, self.check_window_jobs)

    def run_model_and_plot(self, target_variable, selected_model_type):
        """
        Performs the AI model analysis and plots the results.
        Runs in a separate thread.
        """
        try:
            data_for_model = self.dataset.select_dtypes(include=np.number).dropna()

            if target_variable not in data_for_model.columns:
                self.run_on_window(lambda: messagebox.showerror("Error", f"Target variable '{target_variable}' is not present in the numeric data after handling NaNs."))
                return
            
            X = data_for_model.drop(columns=[target_variable])
            y = data_for_model[target_variable]

            if X.empty or y.empty:
                self.run_on_window(lambda: messagebox.showwarning("Warning", "No sufficient clean numeric data to run the model after handling missing values."))
                return
            
            # Keep the row order (time order): first 80% train, last 20% test
            test_start = int(0.8 * len(X))
            X_train, X_test = X[:test_start], X[test_start:]
            y_train, y_test = y[:test_start], y[test_start:]

            # Genetic search: fit on the first 60%, choose on the next 20%, never on the test rows
            valid_start = int(0.6 * len(X))

            model = None
            best_hyperparameters = {}
            model_instance_for_feature_importance = None

            if selected_model_type == "Random Forest":
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                model_instance_for_feature_importance = model
                best_hyperparameters = {'n_estimators': 100, 'random_state': 42}
            elif selected_model_type == "Random Forest (GA)":
                ga_optimizer = GeneticAlgorithmOptimizer(
                    model_class=RandomForestRegressor,
                    param_grid=FOREST_GRID,
                    n_generations=5,
                    population_size=10
                )
                
                best_hyperparameters = ga_optimizer.optimize(
                    X_train[:valid_start], y_train[:valid_start],
                    X_train[valid_start:], y_train[valid_start:])

                # Refit the best settings on all the training rows
                model = RandomForestRegressor(**best_hyperparameters, random_state=42)
                model.fit(X_train, y_train)
                model_instance_for_feature_importance = model
            elif selected_model_type == "XGBoost":
                model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                model_instance_for_feature_importance = model
                best_hyperparameters = {'objective': 'reg:squarederror', 'n_estimators': 100, 'random_state': 42}
            elif selected_model_type == "XGBoost (GA)":
                ga_optimizer = GeneticAlgorithmOptimizer(
                    model_class=xgb.XGBRegressor,
                    param_grid=XGBOOST_GRID,
                    n_generations=5,
                    population_size=10
                )
                best_hyperparameters = ga_optimizer.optimize(
                    X_train[:valid_start], y_train[:valid_start],
                    X_train[valid_start:], y_train[valid_start:])

                # Refit the best settings on all the training rows
                model = xgb.XGBRegressor(**best_hyperparameters, random_state=42)
                model.fit(X_train, y_train)
                model_instance_for_feature_importance = model
            
            y_pred = model.predict(X_test)

            r2 = r2_score(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            
            input_variables = list(X.columns)
            feature_importances = model_instance_for_feature_importance.feature_importances_ if model_instance_for_feature_importance else np.array([])

            self.last_importances = (input_variables, feature_importances)

            self.run_on_window(self._display_model_results, y_test, y_pred, r2, mse, rmse, mae, 
                       target_variable, input_variables, feature_importances, best_hyperparameters)

        except Exception as e:
            error_message = f"An error occurred during AI model analysis: {e}"
            self.run_on_window(lambda: messagebox.showerror("AI Model Error", error_message))
        finally:
            self.run_on_window(lambda: self.run_ai_model_button.configure(state="normal", text="Run"))

    def _display_model_results(self, y_test, y_pred, r2, mse, rmse, mae, target_variable, input_variables, feature_importances, best_hyperparameters=None):
        """
        Updates the GUI with the calculated metrics, R-squared plot, and feature importance pie chart.
        Also prints these results to the console.
        """
        try:
            self.ai_results_frame.grid()
            self.stats_frame.grid()
            self.pie_chart_frame.grid()

            self.r2_label.configure(text=f"R-squared: {r2:.4f}")
            self.mse_label.configure(text=f"MSE: {mse:.4f}")
            self.rmse_label.configure(text=f"RMSE: {rmse:.4f}")
            self.mae_label.configure(text=f"MAE: {mae:.4f}")
            
            self.target_var_display_label.configure(text=f"Target Variable: {target_variable}")
            
            if feature_importances.size > 0 and len(input_variables) == feature_importances.size:
                sorted_indices = np.argsort(feature_importances)[::-1]
                sorted_importances = feature_importances[sorted_indices]
                sorted_features = [input_variables[i] for i in sorted_indices]
            else:
                sorted_features = input_variables
                sorted_importances = np.ones(len(input_variables)) / len(input_variables) if input_variables else np.array([])


            feature_names_only = "\n".join(sorted_features)

            percentage_values_only = []
            for importance in sorted_importances:
                percentage_text = f"{importance*100:.2f}%"
                padding = max(0, (20 - len(percentage_text)) // 2) 
                percentage_values_only.append(" " * padding + percentage_text + " " * padding)
            percentage_string = "\n".join(percentage_values_only)

            self.input_vars_left_textbox.configure(state="normal")
            self.input_vars_left_textbox.delete("1.0", ctk.END)
            self.input_vars_left_textbox.insert("1.0", feature_names_only)
            self.input_vars_left_textbox.configure(state="disabled")

            self.feature_percentages_textbox.configure(state="normal")
            self.feature_percentages_textbox.delete("1.0", ctk.END)
            self.feature_percentages_textbox.insert("1.0", percentage_string)
            self.feature_percentages_textbox.configure(state="disabled")

            self.figure.clear()
            self.ax = self.figure.add_subplot(111)
            self.ax.scatter(y_test, y_pred, color='blue', alpha=0.5)

            max_val = max(y_test.max(), y_pred.max())
            min_val = min(y_test.min(), y_pred.min())
            self.ax.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', linewidth=2)

            self.ax.set_title(f"Actual vs. Predicted Values (R-squared: {r2:.4f})", fontsize=12)
            self.ax.set_xlabel(f"Actual {target_variable} Values", fontsize=10)
            self.ax.set_ylabel(f"Predicted {target_variable} Values", fontsize=10)
            self.ax.grid(True)
            self.figure.tight_layout()
            self.canvas.draw_idle()
            
            self.pie_chart_figure.clear()
            self.pie_chart_ax = self.pie_chart_figure.add_subplot(111)
            
            def abbreviate_label(label):
                if len(label) > 15:
                    parts = label.split('_')
                    return f"{parts[0]}... ({parts[-1]})" if len(parts) > 1 else label[:12] + '...'
                return label

            abbreviated_labels = [abbreviate_label(f) for f in sorted_features]
            
            # Slices under 5% get no label (they would overlap), their numbers are in the list above
            for i in range(len(abbreviated_labels)):
                if sorted_importances[i] < 0.05:
                    abbreviated_labels[i] = ""

            def show_percentage(percentage):
                return f"{percentage:.1f}%" if percentage >= 5 else ""

            self.pie_chart_ax.pie(sorted_importances, labels=abbreviated_labels, autopct=show_percentage, startangle=90, textprops={'fontsize': 7})
            self.pie_chart_ax.set_title("Feature Importance Pie Chart", fontsize=10, pad=5)
            self.pie_chart_ax.axis('equal') 
            
            self.pie_chart_figure.tight_layout()
            self.pie_chart_canvas.draw_idle()

            print("\n--- AI Model Results ---")
            print(f"R-squared: {r2:.4f}")
            print(f"MSE: {mse:.4f}")
            print(f"RMSE: {rmse:.4f}")
            print(f"MAE: {mae:.4f}")
            if best_hyperparameters:
                print("\nBest Hyperparameters:")
                for hp, value in best_hyperparameters.items():
                    print(f"  {hp}: {value}")
            print("\nFeature Importances (Percentage):")
            max_feature_name_len = max(len(f) for f in sorted_features) if sorted_features else 0
            percentage_display_width = 7 
            for i, feature in enumerate(sorted_features):
                percentage = sorted_importances[i] * 100
                print(f"{feature:<{max_feature_name_len}} : {percentage:>{percentage_display_width}.2f}%")
            print("--------------------------\n")


        except Exception as e:
            messagebox.showerror("Plotting Error", f"An error occurred while displaying model results: {e}")
            self.clear_plot()
            self.clear_stats()

if __name__ == "__main__":
    ctk.set_appearance_mode("System")
    ctk.set_default_color_theme("blue")

    app = App()
    app.mainloop()
