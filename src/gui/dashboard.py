"""
AI Resume Screening Dashboard - Integrated Pipeline Execution
A complete desktop application with pipeline execution, real-time progress, and results visualization.
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import json
import os
import sys
import threading
import queue
import subprocess
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.figure


class PipelineRunner:
    """Handles pipeline execution in background thread"""
    
    def __init__(self, progress_callback, completion_callback):
        self.progress_callback = progress_callback
        self.completion_callback = completion_callback
        self.process = None
        self.is_running = False
    
    def run_pipeline(self, resumes_path: str, jobs_path: str, **kwargs):
        """Run pipeline with given parameters"""
        self.is_running = True
        
        # Build command
        cmd = [
            sys.executable, "-m", "src.cli.run_pipeline",
            "--resumes", resumes_path,
            "--jobs", jobs_path,
            "--top_k", str(kwargs.get('top_k', 5)),
            "--threshold", str(kwargs.get('threshold', 0.7)),
            "--relevance_threshold", str(kwargs.get('relevance_threshold', 0.5)),
            "--batch_size", str(kwargs.get('batch_size', 32)),
            "--model", kwargs.get('model', 'all-MiniLM-L6-v2'),
            "--random_seed", str(kwargs.get('random_seed', 42))
        ]
        
        # Run in thread
        thread = threading.Thread(target=self._execute_pipeline, args=(cmd,))
        thread.daemon = True
        thread.start()
    
    def _execute_pipeline(self, cmd):
        """Execute pipeline command and track progress"""
        try:
            self.progress_callback("Starting pipeline execution...")
            
            # Start process
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                universal_newlines=True
            )
            
            # Monitor progress
            self.progress_callback("Loading models and data...")
            
            # Wait for completion
            stdout, stderr = self.process.communicate()
            
            if self.process.returncode == 0:
                self.progress_callback("Pipeline completed successfully!")
                self.completion_callback(True, stdout, None)
            else:
                self.progress_callback(f"Pipeline failed with error code {self.process.returncode}")
                self.completion_callback(False, stdout, stderr)
                
        except Exception as e:
            self.progress_callback(f"Error running pipeline: {str(e)}")
            self.completion_callback(False, None, str(e))
        finally:
            self.is_running = False
    
    def stop_pipeline(self):
        """Stop running pipeline"""
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.is_running = False


class IntegratedDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Resume Screening - Integrated Dashboard")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')
        
        # Data storage
        self.metrics_data = None
        self.artifacts_path = Path("artifacts/metrics.json")
        self.run_history = []
        
        # Pipeline runner
        self.pipeline_runner = PipelineRunner(
            progress_callback=self.update_progress,
            completion_callback=self.on_pipeline_complete
        )
        
        # Progress tracking
        self.progress_queue = queue.Queue()
        
        self.setup_menu()
        self.setup_main_interface()
        
        # Start progress monitoring
        self.check_progress_queue()
        
        # Try to load existing results
        self.load_results()
    
    def setup_menu(self):
        """Create the menu bar"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Load Results", command=self.load_results_dialog)
        file_menu.add_command(label="Export Results", command=self.export_results)
        file_menu.add_command(label="Clear History", command=self.clear_history)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Tools menu
        tools_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Tools", menu=tools_menu)
        tools_menu.add_command(label="Install Dependencies", command=self.install_dependencies)
        tools_menu.add_command(label="Check Environment", command=self.check_environment)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)
    
    def setup_main_interface(self):
        """Create the main interface with tabs"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="AI Resume Screening - Integrated Dashboard", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, pady=(0, 10))
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Create tabs
        self.create_run_pipeline_tab()
        self.create_results_tab()
        self.create_job_details_tab()
        self.create_explanations_tab()
        self.create_charts_tab()
        self.create_history_tab()
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready - Configure pipeline parameters and run")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, 
                              relief=tk.SUNKEN, anchor=tk.W)
        status_bar.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
    
    def create_run_pipeline_tab(self):
        """Create the pipeline execution tab"""
        run_frame = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(run_frame, text="Run Pipeline")
        
        # File selection section
        files_frame = ttk.LabelFrame(run_frame, text="Data Files", padding="10")
        files_frame.pack(fill="x", pady=(0, 10))
        
        # Resume file selection
        ttk.Label(files_frame, text="Resume File:").grid(row=0, column=0, sticky="w", pady=2)
        self.resume_path_var = tk.StringVar(value="data/samples/UpdatedResumeDataSet.csv")
        ttk.Entry(files_frame, textvariable=self.resume_path_var, width=60).grid(row=0, column=1, padx=(5, 5), pady=2)
        ttk.Button(files_frame, text="Browse File...", command=self.browse_resume_file).grid(row=0, column=2, pady=2)
        ttk.Button(files_frame, text="Browse Folder...", command=self.browse_resume_folder).grid(row=0, column=3, padx=(5,0), pady=2)
        
        # Job file selection
        ttk.Label(files_frame, text="Job File:").grid(row=1, column=0, sticky="w", pady=2)
        self.job_path_var = tk.StringVar(value="data/samples/jobs.jsonl")
        ttk.Entry(files_frame, textvariable=self.job_path_var, width=60).grid(row=1, column=1, padx=(5, 5), pady=2)
        ttk.Button(files_frame, text="Browse...", command=self.browse_job_file).grid(row=1, column=2, pady=2)
        
        # Configure grid weights for file frame
        files_frame.columnconfigure(1, weight=1)
        
        # Parameters section
        params_frame = ttk.LabelFrame(run_frame, text="Pipeline Parameters", padding="10")
        params_frame.pack(fill="x", pady=(0, 10))
        
        # Left column
        left_params = ttk.Frame(params_frame)
        left_params.pack(side="left", fill="x", expand=True)
        
        # Top K
        ttk.Label(left_params, text="Top K Candidates:").grid(row=0, column=0, sticky="w", pady=2)
        self.top_k_var = tk.IntVar(value=5)
        ttk.Entry(left_params, textvariable=self.top_k_var, width=5).grid(row=0, column=1, sticky="w", padx=(5, 0), pady=2)

        # Threshold
        ttk.Label(left_params, text="Score Threshold:").grid(row=1, column=0, sticky="w", pady=2)
        self.threshold_var = tk.DoubleVar(value=0.7)
        threshold_frame = ttk.Frame(left_params)
        threshold_frame.grid(row=1, column=1, sticky="w", padx=(5, 0), pady=2)
        ttk.Scale(threshold_frame, from_=0.0, to=1.0, variable=self.threshold_var, orient="horizontal", length=150).pack(side="left")
        threshold_label = ttk.Label(threshold_frame, text="0.70", width=5)
        threshold_label.pack(side="left", padx=(5, 0))
        
        # Update threshold label
        def update_threshold_label(*args):
            threshold_label.config(text=f"{self.threshold_var.get():.2f}")
        self.threshold_var.trace('w', update_threshold_label)
        
        # Relevance Threshold
        ttk.Label(left_params, text="Relevance Threshold:").grid(row=2, column=0, sticky="w", pady=2)
        self.relevance_threshold_var = tk.DoubleVar(value=0.5)
        relevance_frame = ttk.Frame(left_params)
        relevance_frame.grid(row=2, column=1, sticky="w", padx=(5, 0), pady=2)
        ttk.Scale(relevance_frame, from_=0.0, to=1.0, variable=self.relevance_threshold_var, orient="horizontal", length=150).pack(side="left")
        relevance_label = ttk.Label(relevance_frame, text="0.50", width=5)
        relevance_label.pack(side="left", padx=(5, 0))
        
        # Update relevance threshold label
        def update_relevance_label(*args):
            relevance_label.config(text=f"{self.relevance_threshold_var.get():.2f}")
        self.relevance_threshold_var.trace('w', update_relevance_label)
        
        # Right column
        right_params = ttk.Frame(params_frame)
        right_params.pack(side="right", fill="x", expand=True)
        
        # Model selection
        ttk.Label(right_params, text="Model:").grid(row=0, column=0, sticky="w", pady=2)
        self.model_var = tk.StringVar(value="all-MiniLM-L6-v2")
        model_combo = ttk.Combobox(right_params, textvariable=self.model_var, width=30, state="readonly")
        model_combo['values'] = [
            "all-MiniLM-L6-v2",
            "all-mpnet-base-v2",
            "multi-qa-MiniLM-L6-cos-v1",
            "paraphrase-MiniLM-L6-v2"
        ]
        model_combo.grid(row=0, column=1, padx=(5, 0), pady=2)
        
        # Batch size
        ttk.Label(right_params, text="Batch Size:").grid(row=1, column=0, sticky="w", pady=2)
        self.batch_size_var = tk.IntVar(value=32)
        batch_combo = ttk.Combobox(right_params, textvariable=self.batch_size_var, width=10, state="readonly")
        batch_combo['values'] = [8, 16, 32, 64, 128]
        batch_combo.grid(row=1, column=1, padx=(5, 0), pady=2, sticky="w")
        
        # Execution section
        exec_frame = ttk.LabelFrame(run_frame, text="Execution", padding="10")
        exec_frame.pack(fill="both", expand=True)
        
        # Control buttons
        button_frame = ttk.Frame(exec_frame)
        button_frame.pack(fill="x", pady=(0, 10))
        
        self.run_button = ttk.Button(button_frame, text="Run Pipeline", 
                                    command=self.run_pipeline, style="Accent.TButton")
        self.run_button.pack(side="left", padx=(0, 5))
        
        self.stop_button = ttk.Button(button_frame, text="Stop", 
                                     command=self.stop_pipeline, state="disabled")
        self.stop_button.pack(side="left", padx=(0, 5))
        
        ttk.Button(button_frame, text="Refresh Results", 
                  command=self.load_results).pack(side="left", padx=(10, 0))
        
        # Progress section
        progress_frame = ttk.Frame(exec_frame)
        progress_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Label(progress_frame, text="Progress:").pack(anchor="w")
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, mode="indeterminate")
        self.progress_bar.pack(fill="x", pady=(2, 0))
        
        # Status text
        self.progress_text_var = tk.StringVar(value="Ready to run pipeline")
        ttk.Label(exec_frame, textvariable=self.progress_text_var, font=('Arial', 9)).pack(anchor="w")
        
        # Output section
        output_frame = ttk.LabelFrame(exec_frame, text="Output Log", padding="5")
        output_frame.pack(fill="both", expand=True, pady=(10, 0))
        
        self.output_text = tk.Text(output_frame, height=8, wrap=tk.WORD, font=('Consolas', 9))
        output_scroll = ttk.Scrollbar(output_frame, orient="vertical", command=self.output_text.yview)
        self.output_text.configure(yscrollcommand=output_scroll.set)
        
        self.output_text.pack(side="left", fill="both", expand=True)
        output_scroll.pack(side="right", fill="y")
    
    def create_results_tab(self):
        """Create the results overview tab"""
        results_frame = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(results_frame, text="Results")
        
        # Summary metrics frame
        summary_frame = ttk.LabelFrame(results_frame, text="Summary Metrics", padding="10")
        summary_frame.pack(fill="x", pady=(0, 10))
        
        self.summary_text = tk.Text(summary_frame, height=6, wrap=tk.WORD)
        summary_scroll = ttk.Scrollbar(summary_frame, orient="vertical", command=self.summary_text.yview)
        self.summary_text.configure(yscrollcommand=summary_scroll.set)
        
        self.summary_text.pack(side="left", fill="both", expand=True)
        summary_scroll.pack(side="right", fill="y")
        
        # Results table
        table_frame = ttk.LabelFrame(results_frame, text="Job Results Overview", padding="10")
        table_frame.pack(fill="both", expand=True)
        
        columns = ("Job ID", "Job Title", "Top Candidate", "Score", "Precision@K", "NDCG@K")
        self.results_tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=12)
        
        for col in columns:
            self.results_tree.heading(col, text=col)
            if col in ["Score", "Precision@K", "NDCG@K"]:
                self.results_tree.column(col, width=80)
            else:
                self.results_tree.column(col, width=120)
        
        results_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.results_tree.yview)
        self.results_tree.configure(yscrollcommand=results_scroll.set)
        
        self.results_tree.pack(side="left", fill="both", expand=True)
        results_scroll.pack(side="right", fill="y")
    
    def create_job_details_tab(self):
        """Create the job details tab"""
        job_frame = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(job_frame, text="Job Details")
        
        # Job selection
        selection_frame = ttk.Frame(job_frame)
        selection_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Label(selection_frame, text="Select Job:").pack(side="left", padx=(0, 5))
        self.job_var = tk.StringVar()
        self.job_combo = ttk.Combobox(selection_frame, textvariable=self.job_var, state="readonly", width=40)
        self.job_combo.pack(side="left", padx=(0, 10))
        self.job_combo.bind("<<ComboboxSelected>>", self.on_job_selected)
        
        # Job info
        info_frame = ttk.LabelFrame(job_frame, text="Job Information", padding="10")
        info_frame.pack(fill="x", pady=(0, 10))
        
        self.job_info_text = tk.Text(info_frame, height=4, wrap=tk.WORD)
        self.job_info_text.pack(fill="x")
        
        # Candidates table
        candidates_frame = ttk.LabelFrame(job_frame, text="Candidate Rankings", padding="10")
        candidates_frame.pack(fill="both", expand=True)
        
        candidate_columns = ("Rank", "Resume ID", "Name", "Role", "Score", "Snippet")
        self.candidates_tree = ttk.Treeview(candidates_frame, columns=candidate_columns, show="headings")
        
        for col in candidate_columns:
            self.candidates_tree.heading(col, text=col)
            if col == "Snippet":
                self.candidates_tree.column(col, width=300)
            elif col in ["Rank", "Score"]:
                self.candidates_tree.column(col, width=60)
            else:
                self.candidates_tree.column(col, width=100)
        
        candidates_scroll = ttk.Scrollbar(candidates_frame, orient="vertical", command=self.candidates_tree.yview)
        self.candidates_tree.configure(yscrollcommand=candidates_scroll.set)
        
        self.candidates_tree.pack(side="left", fill="both", expand=True)
        candidates_scroll.pack(side="right", fill="y")
    
    def create_explanations_tab(self):
        """Create the token-level explanations tab"""
        explanations_frame = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(explanations_frame, text="Explanations")
        
        # Title
        ttk.Label(explanations_frame, text="Token-Level Explanations", 
                 font=('Arial', 12, 'bold')).pack(pady=(0, 10))
        
        # Info label
        info_label = ttk.Label(explanations_frame, 
                              text="Shows which words in resumes contribute most to similarity scores",
                              foreground="gray")
        info_label.pack(pady=(0, 10))
        
        # Create main container with scrolling
        explanations_container = ttk.Frame(explanations_frame)
        explanations_container.pack(fill="both", expand=True)
        
        # Scrolled text widget for explanations
        self.explanations_text = tk.Text(explanations_container, 
                                        wrap=tk.WORD, 
                                        font=('Courier', 10),
                                        state=tk.DISABLED)
        
        explanations_scroll = ttk.Scrollbar(explanations_container, orient="vertical", 
                                          command=self.explanations_text.yview)
        self.explanations_text.configure(yscrollcommand=explanations_scroll.set)
        
        self.explanations_text.pack(side="left", fill="both", expand=True)
        explanations_scroll.pack(side="right", fill="y")
    
    
    def create_charts_tab(self):
        """Create the charts and visualizations tab"""
        charts_frame = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(charts_frame, text="Charts")
        
        # Chart controls
        control_frame = ttk.Frame(charts_frame)
        control_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Label(control_frame, text="Chart Type:").pack(side="left", padx=(0, 5))
        self.chart_var = tk.StringVar(value="Score Distribution")
        chart_options = ["Score Distribution", "Precision by Job", "Score Comparison"]
        self.chart_combo = ttk.Combobox(control_frame, textvariable=self.chart_var, 
                                       values=chart_options, state="readonly")
        self.chart_combo.pack(side="left", padx=(0, 10))
        self.chart_combo.bind("<<ComboboxSelected>>", self.update_chart)
        
        ttk.Button(control_frame, text="Update Chart", command=self.update_chart).pack(side="left")
        ttk.Button(control_frame, text="Save Chart", command=self.save_chart).pack(side="left", padx=(10, 0))
        
        # Chart canvas
        self.chart_frame = ttk.Frame(charts_frame)
        self.chart_frame.pack(fill="both", expand=True)
        
        # Initialize chart
        self.fig = matplotlib.figure.Figure(figsize=(12, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, self.chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
    
    def create_history_tab(self):
        """Create the run history tab"""
        history_frame = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(history_frame, text="History")
        
        # Controls
        control_frame = ttk.Frame(history_frame)
        control_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Button(control_frame, text="Clear History", command=self.clear_history).pack(side="left")
        ttk.Button(control_frame, text="Export History", command=self.export_history).pack(side="left", padx=(10, 0))
        
        # History table
        history_columns = ("Timestamp", "Resume File", "Job File", "Model", "Top K", "Threshold", "Avg Precision", "Status")
        self.history_tree = ttk.Treeview(history_frame, columns=history_columns, show="headings", height=15)
        
        for col in history_columns:
            self.history_tree.heading(col, text=col)
            if col in ["Top K", "Threshold", "Avg Precision"]:
                self.history_tree.column(col, width=80)
            elif col == "Timestamp":
                self.history_tree.column(col, width=120)
            else:
                self.history_tree.column(col, width=150)
        
        history_scroll = ttk.Scrollbar(history_frame, orient="vertical", command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=history_scroll.set)
        
        self.history_tree.pack(side="left", fill="both", expand=True)
        history_scroll.pack(side="right", fill="y")
    
    # File selection methods
    def browse_resume_file(self):
        """Browse for resume file"""
        filename = filedialog.askopenfilename(
            title="Select Resume File",
            filetypes=[("CSV files", "*.csv"), ("JSONL files", "*.jsonl"), ("All files", "*.*")]
        )
        if filename:
            self.resume_path_var.set(filename)

    def browse_resume_folder(self):
        """Browse for a folder containing PDF resumes"""
        folder = filedialog.askdirectory(title="Select Folder with PDF resumes")
        if folder:
            self.resume_path_var.set(folder)
    
    def browse_job_file(self):
        """Browse for job file"""
        filename = filedialog.askopenfilename(
            title="Select Job File",
            filetypes=[("JSONL files", "*.jsonl"), ("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filename:
            self.job_path_var.set(filename)
    
    # Pipeline execution methods
    def run_pipeline(self):
        """Start pipeline execution"""
        # Validate inputs
        resume_path = self.resume_path_var.get()
        job_path = self.job_path_var.get()
        
        if not resume_path or not os.path.exists(resume_path):
            messagebox.showerror("Error", "Please select a valid resume file")
            return
        
        if not job_path or not os.path.exists(job_path):
            messagebox.showerror("Error", "Please select a valid job file")
            return
        
        # Prepare parameters
        params = {
            'top_k': self.top_k_var.get(),
            'threshold': self.threshold_var.get(),
            'relevance_threshold': self.relevance_threshold_var.get(),
            'batch_size': self.batch_size_var.get(),
            'model': self.model_var.get(),
            'random_seed': 42
        }
        
        # Update UI
        self.run_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.progress_bar.config(mode="indeterminate")
        self.progress_bar.start()
        
        # Clear output
        self.output_text.delete(1.0, tk.END)
        
        # Start pipeline
        self.pipeline_runner.run_pipeline(resume_path, job_path, **params)
        
        # Record run start
        self.add_to_history(resume_path, job_path, params, "Running...")
    
    def stop_pipeline(self):
        """Stop pipeline execution"""
        self.pipeline_runner.stop_pipeline()
        self.progress_bar.stop()
        self.run_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.update_progress("Pipeline stopped by user")
    
    def update_progress(self, message: str):
        """Update progress display"""
        self.progress_queue.put(message)
    
    def check_progress_queue(self):
        """Check for progress updates"""
        try:
            while True:
                message = self.progress_queue.get_nowait()
                self.progress_text_var.set(message)
                self.output_text.insert(tk.END, f"{datetime.now().strftime('%H:%M:%S')} - {message}\n")
                self.output_text.see(tk.END)
                self.status_var.set(message)
        except queue.Empty:
            pass
        
        # Schedule next check
        self.root.after(100, self.check_progress_queue)
    
    def on_pipeline_complete(self, success: bool, stdout: str, stderr: str):
        """Handle pipeline completion"""
        self.progress_bar.stop()
        self.run_button.config(state="normal")
        self.stop_button.config(state="disabled")
        
        if success:
            self.update_progress("Pipeline completed successfully! Loading results...")
            self.output_text.insert(tk.END, f"\n--- Pipeline Output ---\n{stdout}\n")
            
            # Load new results
            self.root.after(1000, self.load_results)  # Small delay to ensure file is written
            
            # Update history
            self.update_history_status("Completed")
            
            # Switch to results tab
            self.notebook.select(1)  # Results tab
            
        else:
            self.update_progress("Pipeline failed - check output for details")
            if stderr:
                self.output_text.insert(tk.END, f"\n--- Error Output ---\n{stderr}\n")
            
            # Update history
            self.update_history_status("Failed")
        
        self.output_text.see(tk.END)
    
    # Results loading and display methods
    def load_results(self):
        """Load results from artifacts"""
        try:
            if self.artifacts_path.exists():
                with open(self.artifacts_path, 'r') as f:
                    self.metrics_data = json.load(f)
                self.update_all_displays()
                self.status_var.set(f"Results loaded successfully")
            else:
                self.status_var.set("No results found - run pipeline first")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load results: {str(e)}")
    
    def load_results_dialog(self):
        """Load results from file dialog"""
        filename = filedialog.askopenfilename(
            title="Select Results File",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filename:
            try:
                with open(filename, 'r') as f:
                    self.metrics_data = json.load(f)
                self.update_all_displays()
                self.status_var.set(f"Results loaded from {filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load results: {str(e)}")
    
    def update_all_displays(self):
        """Update all display elements"""
        if not self.metrics_data:
            return
        
        self.update_summary()
        self.update_results_table()
        self.update_job_combo()
        self.update_explanations_display()
        self.update_chart()
    
    def update_summary(self):
        """Update summary metrics"""
        if not self.metrics_data:
            return
        
        self.summary_text.delete(1.0, tk.END)
        
        summary = f"PERFORMANCE METRICS\n"
        summary += f"Average Precision@K: {self.metrics_data.get('avg_precision_at_k', 'N/A'):.3f}\n\n"
        
        fairness = self.metrics_data.get('fairness', {})
        if fairness:
            summary += f"FAIRNESS METRICS\n"
            summary += f"Demographic Parity Difference: {fairness.get('demographic_parity_difference', 'N/A')}\n"
            summary += f"Demographic Parity Ratio: {fairness.get('demographic_parity_ratio', 'N/A')}\n"
            summary += f"Equalized Odds Ratio: {fairness.get('equalized_odds_ratio', 'N/A')}\n\n"
        
        summary += f"SUMMARY\n"
        summary += f"Total Jobs Processed: {len(self.metrics_data.get('per_job', []))}\n"
        
        # Calculate average scores
        all_scores = []
        for job_data in self.metrics_data.get('per_job', []):
            for candidate in job_data.get('top_k', []):
                all_scores.append(candidate.get('score', 0))
        
        if all_scores:
            summary += f"Average Similarity Score: {sum(all_scores)/len(all_scores):.3f}\n"
            summary += f"Highest Score: {max(all_scores):.3f}\n"
            summary += f"Lowest Score: {min(all_scores):.3f}\n"
        
        self.summary_text.insert(tk.END, summary)
    
    def update_results_table(self):
        """Update results overview table"""
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)
        
        if not self.metrics_data:
            return
        
        for job_data in self.metrics_data.get('per_job', []):
            job_id = job_data.get('job_id', 'Unknown')
            job_title = job_data.get('job_title', 'Unknown')
            top_candidates = job_data.get('top_k', [])
            
            if top_candidates:
                top_candidate = top_candidates[0]
                top_name = top_candidate.get('name', 'Unknown')
                top_score = f"{top_candidate.get('score', 0):.3f}"
            else:
                top_name = "No candidates"
                top_score = "0.000"
            
            precision = f"{job_data.get('precision_at_k', 0):.3f}"
            ndcg = f"{job_data.get('ndcg_at_k', 0):.3f}"
            
            self.results_tree.insert("", tk.END, values=(job_id, job_title, top_name, top_score, precision, ndcg))
    
    def update_job_combo(self):
        """Update job selection combo"""
        if not self.metrics_data:
            return
        
        job_options = []
        for job_data in self.metrics_data.get('per_job', []):
            job_id = job_data.get('job_id', 'Unknown')
            job_title = job_data.get('job_title', 'Unknown')
            job_options.append(f"{job_id} - {job_title}")
        
        self.job_combo['values'] = job_options
        if job_options:
            self.job_combo.set(job_options[0])
            self.on_job_selected()
    
    def update_explanations_display(self):
        """Update the explanations tab with token-level explanations"""
        # Clear existing content
        self.explanations_text.config(state=tk.NORMAL)
        self.explanations_text.delete(1.0, tk.END)
        
        if not self.metrics_data:
            self.explanations_text.insert(tk.END, "No results available. Run the pipeline first.")
            self.explanations_text.config(state=tk.DISABLED)
            return
        
        explanations_content = []
        explanations_content.append("Token-Level Explanations")
        explanations_content.append("=" * 50)
        explanations_content.append("")
        
        for job_data in self.metrics_data.get('per_job', []):
            job_id = job_data.get('job_id', 'Unknown')
            explanations = job_data.get('explanations', [])
            
            explanations_content.append(f"Job: {job_id}")
            explanations_content.append("-" * 30)
            
            if not explanations:
                explanations_content.append("  No explanations available")
                explanations_content.append("")
                continue
            
            for i, exp in enumerate(explanations[:3], 1):  # Show top 3 candidates
                name = exp.get('name', 'Unknown')
                score = exp.get('score', 0)
                token_explanations = exp.get('token_explanations', [])
                
                explanations_content.append(f"  {i}. {name} (Score: {score:.3f})")
                
                if token_explanations:
                    explanations_content.append("     Key contributing words:")
                    for te in token_explanations[:6]:  # Show top 6 words
                        token = te.get('token', '')
                        importance = te.get('importance', 0)
                        if importance > 0:  # Only show positive contributions
                            explanations_content.append(f"       '{token}' → +{importance:.3f}")
                else:
                    explanations_content.append("     No word-level explanations available")
                
                explanations_content.append("")
            
            explanations_content.append("")
        
        # Add interpretation guide
        explanations_content.append("Interpretation Guide:")
        explanations_content.append("-" * 20)
        explanations_content.append("• Higher values indicate words that contribute more to similarity")
        explanations_content.append("• Words with +0.050+ are strong contributors")
        explanations_content.append("• Words with +0.020+ are moderate contributors")
        explanations_content.append("• This helps understand why candidates scored high/low")
        
        # Display all content
        self.explanations_text.insert(tk.END, "\n".join(explanations_content))
        self.explanations_text.config(state=tk.DISABLED)
    
    def on_job_selected(self, event=None):
        """Handle job selection"""
        selected = self.job_var.get()
        if not selected or not self.metrics_data:
            return
        
        job_id = selected.split(' - ')[0]
        
        # Find job data
        job_data = None
        for data in self.metrics_data.get('per_job', []):
            if data.get('job_id') == job_id:
                job_data = data
                break
        
        if not job_data:
            return
        
        # Update job info
        self.job_info_text.delete(1.0, tk.END)
        info = f"Job ID: {job_data.get('job_id', 'Unknown')}\n"
        info += f"Title: {job_data.get('job_title', 'Unknown')}\n"
        info += f"Precision@K: {job_data.get('precision_at_k', 0):.3f} | "
        info += f"NDCG@K: {job_data.get('ndcg_at_k', 0):.3f}\n"
        info += f"Total Candidates Ranked: {len(job_data.get('top_k', []))}"
        self.job_info_text.insert(tk.END, info)
        
        # Update candidates
        for item in self.candidates_tree.get_children():
            self.candidates_tree.delete(item)
        
        for i, candidate in enumerate(job_data.get('top_k', []), 1):
            snippet = candidate.get('snippet', '')
            if len(snippet) > 100:
                snippet = snippet[:100] + "..."
            
            values = (
                str(i),
                candidate.get('resume_id', 'Unknown'),
                candidate.get('name', 'Unknown'),
                candidate.get('role', 'Unknown'),
                f"{candidate.get('score', 0):.3f}",
                snippet
            )
            self.candidates_tree.insert("", tk.END, values=values)
    
    
    # Chart methods
    def update_chart(self, event=None):
        """Update chart based on selection"""
        if not self.metrics_data:
            return
        
        self.fig.clear()
        chart_type = self.chart_var.get()
        
        try:
            if chart_type == "Score Distribution":
                self.create_score_distribution_chart()
            elif chart_type == "Precision by Job":
                self.create_precision_chart()
            elif chart_type == "Score Comparison":
                self.create_score_comparison_chart()
        except Exception as e:
            # Show error in chart
            ax = self.fig.add_subplot(111)
            ax.text(0.5, 0.5, f'Error creating chart:\n{str(e)}', 
                   transform=ax.transAxes, ha='center', va='center')
        
        self.canvas.draw()
    
    def create_score_distribution_chart(self):
        """Create score distribution histogram"""
        ax = self.fig.add_subplot(111)
        
        all_scores = []
        for job_data in self.metrics_data.get('per_job', []):
            for candidate in job_data.get('top_k', []):
                all_scores.append(candidate.get('score', 0))
        
        if all_scores:
            ax.hist(all_scores, bins=20, alpha=0.7, edgecolor='black', color='skyblue')
            ax.set_xlabel('Similarity Score')
            ax.set_ylabel('Frequency')
            ax.set_title('Distribution of Resume-Job Similarity Scores')
            ax.grid(True, alpha=0.3)
            
            # Add statistics
            mean_score = sum(all_scores) / len(all_scores)
            ax.axvline(mean_score, color='red', linestyle='--', label=f'Mean: {mean_score:.3f}')
            ax.legend()
        else:
            ax.text(0.5, 0.5, 'No score data available', transform=ax.transAxes, 
                   ha='center', va='center', fontsize=12)
    
    def create_precision_chart(self):
        """Create precision by job bar chart"""
        ax = self.fig.add_subplot(111)
        
        job_ids = []
        precisions = []
        
        for job_data in self.metrics_data.get('per_job', []):
            job_ids.append(job_data.get('job_id', 'Unknown'))
            precisions.append(job_data.get('precision_at_k', 0))
        
        if job_ids:
            bars = ax.bar(job_ids, precisions, alpha=0.7, color='lightgreen')
            ax.set_xlabel('Job ID')
            ax.set_ylabel('Precision@K')
            ax.set_title('Precision@K by Job')
            ax.set_ylim(0, 1)
            
            # Add value labels
            for bar, precision in zip(bars, precisions):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{precision:.3f}', ha='center', va='bottom')
            
            # Rotate labels if many jobs
            if len(job_ids) > 5:
                ax.tick_params(axis='x', rotation=45)
        else:
            ax.text(0.5, 0.5, 'No precision data available', transform=ax.transAxes, 
                   ha='center', va='center', fontsize=12)
    
    def create_score_comparison_chart(self):
        """Create score comparison across jobs"""
        ax = self.fig.add_subplot(111)
        
        job_scores = {}
        for job_data in self.metrics_data.get('per_job', []):
            job_id = job_data.get('job_id', 'Unknown')
            scores = [candidate.get('score', 0) for candidate in job_data.get('top_k', [])]
            if scores:
                job_scores[job_id] = scores
        
        if job_scores:
            # Create box plot
            data = list(job_scores.values())
            labels = list(job_scores.keys())
            
            box_plot = ax.boxplot(data, labels=labels, patch_artist=True)
            
            # Color boxes
            colors = plt.cm.Set3(range(len(box_plot['boxes'])))
            for patch, color in zip(box_plot['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax.set_xlabel('Job ID')
            ax.set_ylabel('Similarity Scores')
            ax.set_title('Score Distribution Comparison Across Jobs')
            ax.grid(True, alpha=0.3)
            
            # Rotate labels if many jobs
            if len(labels) > 5:
                ax.tick_params(axis='x', rotation=45)
        else:
            ax.text(0.5, 0.5, 'No score data available for comparison', 
                   transform=ax.transAxes, ha='center', va='center', fontsize=12)
    
    def save_chart(self):
        """Save current chart to file"""
        filename = filedialog.asksaveasfilename(
            title="Save Chart",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("SVG files", "*.svg")]
        )
        if filename:
            try:
                self.fig.savefig(filename, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Success", f"Chart saved to {filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save chart: {str(e)}")
    
    # History management
    def add_to_history(self, resume_path: str, job_path: str, params: dict, status: str):
        """Add run to history"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        history_entry = {
            'timestamp': timestamp,
            'resume_file': os.path.basename(resume_path),
            'job_file': os.path.basename(job_path),
            'model': params.get('model', 'Unknown'),
            'top_k': params.get('top_k', 'N/A'),
            'threshold': params.get('threshold', 'N/A'),
            'avg_precision': 'N/A',
            'status': status
        }
        
        self.run_history.append(history_entry)
        self.update_history_display()
    
    def update_history_status(self, status: str, avg_precision: float = None):
        """Update status of latest history entry"""
        if self.run_history:
            self.run_history[-1]['status'] = status
            if avg_precision is not None:
                self.run_history[-1]['avg_precision'] = f"{avg_precision:.3f}"
            self.update_history_display()
    
    def update_history_display(self):
        """Update history table"""
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        
        for entry in reversed(self.run_history):  # Show newest first
            values = (
                entry['timestamp'],
                entry['resume_file'],
                entry['job_file'],
                entry['model'],
                entry['top_k'],
                entry['threshold'],
                entry['avg_precision'],
                entry['status']
            )
            self.history_tree.insert("", tk.END, values=values)
    
    def clear_history(self):
        """Clear run history"""
        if messagebox.askyesno("Confirm", "Clear all run history?"):
            self.run_history.clear()
            self.update_history_display()
    
    def export_history(self):
        """Export history to CSV"""
        if not self.run_history:
            messagebox.showinfo("Info", "No history to export")
            return
        
        filename = filedialog.asksaveasfilename(
            title="Export History",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )
        if filename:
            try:
                import csv
                with open(filename, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=self.run_history[0].keys())
                    writer.writeheader()
                    writer.writerows(self.run_history)
                messagebox.showinfo("Success", f"History exported to {filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export history: {str(e)}")
    
    # Utility methods
    def export_results(self):
        """Export current results"""
        if not self.metrics_data:
            messagebox.showinfo("Info", "No results to export")
            return
        
        filename = filedialog.asksaveasfilename(
            title="Export Results",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("CSV files", "*.csv")]
        )
        if filename:
            try:
                if filename.endswith('.json'):
                    with open(filename, 'w', encoding='utf-8') as f:
                        json.dump(self.metrics_data, f, indent=2)
                else:  # CSV
                    import csv
                    with open(filename, 'w', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow(['Job ID', 'Job Title', 'Candidate Name', 'Score', 'Precision@K'])
                        for job in self.metrics_data.get('per_job', []):
                            for candidate in job.get('top_k', []):
                                writer.writerow([
                                    job.get('job_id'),
                                    job.get('job_title'),
                                    candidate.get('name'),
                                    candidate.get('score'),
                                    job.get('precision_at_k')
                                ])
                messagebox.showinfo("Success", f"Results exported to {filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export results: {str(e)}")
    
    def install_dependencies(self):
        """Install required dependencies"""
        def run_install():
            try:
                subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                             check=True, capture_output=True, text=True)
                messagebox.showinfo("Success", "Dependencies installed successfully!")
            except subprocess.CalledProcessError as e:
                messagebox.showerror("Error", f"Failed to install dependencies:\n{e.stderr}")
        
        if messagebox.askyesno("Confirm", "Install/update all dependencies from requirements.txt?"):
            threading.Thread(target=run_install, daemon=True).start()
    
    def check_environment(self):
        """Check environment status"""
        try:
            import sentence_transformers
            import sklearn
            import fairlearn
            import matplotlib
            
            info = f"Environment Check Results:\n\n"
            info += f"[OK] Python: {sys.version.split()[0]}\n"
            info += f"[OK] sentence-transformers: {sentence_transformers.__version__}\n"
            info += f"[OK] scikit-learn: {sklearn.__version__}\n"
            info += f"[OK] matplotlib: {matplotlib.__version__}\n"
            
            try:
                info += f"[OK] fairlearn: {fairlearn.__version__}\n"
            except:
                info += f"[WARNING] fairlearn: version unknown\n"
            
            info += f"\nCurrent Directory: {os.getcwd()}\n"
            info += f"Artifacts Path: {self.artifacts_path.absolute()}\n"
            info += f"Artifacts Exists: {'[OK]' if self.artifacts_path.exists() else '[MISSING]'}\n"
            
            messagebox.showinfo("Environment Check", info)
            
        except ImportError as e:
            messagebox.showerror("Environment Check", 
                               f"Missing dependencies detected:\n{str(e)}\n\nPlease install requirements.txt")
    
    def show_about(self):
        """Show about dialog"""
        about_text = """AI Resume Screening Dashboard
Integrated Pipeline Execution & Results Visualization

Features:
• Interactive pipeline execution with real-time progress
• Comprehensive results visualization
• Fairness bias assessment and metrics
• Interactive charts and data exploration
• Run history tracking and comparison
• Export capabilities for results and charts

Built with:
• Python & Tkinter for desktop GUI
• sentence-transformers for AI embeddings  
• matplotlib for data visualization
• scikit-learn & fairlearn for metrics

For support or feedback, refer to project documentation.

Version 1.0 - Integrated Dashboard"""
        
        messagebox.showinfo("About", about_text)


def main():
    """Main function to run the integrated dashboard"""
    root = tk.Tk()
    
    # Set up styling
    style = ttk.Style()
    try:
        style.theme_use('vista')  # Use modern theme if available
    except:
        pass
    
    app = IntegratedDashboard(root)
    
    # Handle window closing
    def on_closing():
        if app.pipeline_runner.is_running:
            if messagebox.askyesno("Quit", "Pipeline is running. Force quit?"):
                app.pipeline_runner.stop_pipeline()
                root.destroy()
        else:
            root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()