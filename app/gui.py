import os
import tempfile

# Force Matplotlib to use a temporary directory for its config/cache
os.environ['MPLCONFIGDIR'] = tempfile.mkdtemp()


import sys
import os
import json
import subprocess
import pandas as pd
import re
import glob
import time
import threading

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QTabWidget, QSplitter, QPlainTextEdit, QLabel,
    QLineEdit, QFileDialog, QMessageBox, QScrollArea, QGridLayout,
    QRadioButton, QFrame, QFormLayout, QButtonGroup, QTableView,
    QProgressBar, QGroupBox, QSlider, QSpinBox, QDoubleSpinBox,
    QCheckBox, QLayout, QTextEdit,QListWidget,QComboBox
)
from PyQt6.QtGui import QFont, QPixmap, QStandardItemModel, QStandardItem, QSyntaxHighlighter, QTextCharFormat, QColor, QTextCursor
from PyQt6.QtCore import Qt, QProcess, QObject, pyqtSignal, QThread, pyqtSlot
from openai import OpenAI

import markdown



from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from natsort import natsorted

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


LLM_ANALYSIS_SCHEMA = None


































LLM_PROMPT_TEMPLATE = """You are an expert Machine Learning researcher analyzing hyperparameter optimization results.

#
- Raw Data Samples (before windowing): {DATA_SHAPE}
- Feature Names: {FEATURE_NAMES}
- Class Names: {CLASSES}
- Data Split and Class Distribution:
{CLASS_DISTRIBUTION_TABLE}

#
- Keras Model Summary:
{MODEL_SUMMARY}
- Decoded Hyperparameters:
{BEST_HYPERPARAMETERS}
- Performance Metrics:
{CLASSIFICATION_REPORT}

#
Analyze the rules below (discovered from hyperparameter optimization) and synthesize actionable design principles. Consider the dataset characteristics and best architecture when interpreting the rules. Identify key themes and recurring patterns. Based ONLY on the provided information, do not use external knowledge. For each principle, provide a brief rationale citing evidence from the rules and explain how it relates to the dataset characteristics (data shape, feature count, class imbalance, etc.).

#
Your entire response MUST be a single, valid JSON object. Do not include any text, explanations, or markdown ``` characters outside of the JSON structure.

The JSON object must have these exact three keys:
1. "high_performance_principles"
2. "low_performance_patterns"
3. "recommended_strategy"

Each key should contain a list of strings. Each string in the list should be a complete thought formatted with basic HTML tags (e.g., "<b>Principle:</b> Use larger convolutional kernels. <i>Rationale: This is supported by rules #1 and #5...</i>").

##
{{
  "high_performance_principles": [
    "<b>Larger Window Sizes:</b> Models using a 4.0-second window consistently outperformed others. <i>Rationale: The larger window likely captures a full cycle of the activity, which is crucial given the dataset's characteristics.</i>",
    "<b>Batch Normalization is Key:</b> The top 5 rules for high performance all included `use_bn` being active. <i>Rationale: This suggests that normalizing activations is critical for stable training with this specific sensor data.</i>"
  ],
  "low_performance_patterns": [
    "<b>Small Batch Sizes:</b> Using a batch size of 32 was a common factor in low-performing models. <i>Rationale: This may lead to unstable gradient updates, especially with the observed class imbalance.</i>"
  ],
  "recommended_strategy": [
    "Prioritize a search space for learning rates between 0.0001 and 0.001.",
    "Ensure that Batch Normalization is enabled by default in all convolutional and MLP blocks.",
    "Focus the search on window sizes greater than 3.0 seconds."
  ]
}}

--------------------------------------------------
RULES FOR HIGH-PERFORMANCE MODELS:
{HIGH_PERF_RULES}
--------------------------------------------------

RULES FOR LOW-PERFORMANCE MODELS:
{LOW_PERF_RULES}
--------------------------------------------------
"""


class ConfusionMatrixPlotter(QWidget):
    """
    A Widget that embeds a Matplotlib Figure and uses
    sklearn.metrics.ConfusionMatrixDisplay to render the matrix.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)


        self.figure = Figure(figsize=(6, 5), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas)
        self.ax = None

    def update_plot(self, cm_data, class_labels):
        """Redraws the heatmap using Scikit-Learn."""
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)

        cm = np.array(cm_data)


        if cm.size == 0:
            self.ax.text(0.5, 0.5, "No Data Available", ha='center', va='center')
            self.canvas.draw()
            return



        try:
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)



            disp.plot(ax=self.ax, cmap='Blues', colorbar=True, values_format='d', xticks_rotation='vertical')

            self.ax.set_title('Validation Confusion Matrix')
            self.figure.tight_layout()
            self.canvas.draw()

        except Exception as e:
            self.ax.text(0.5, 0.5, f"Error plotting matrix:\n{str(e)}", ha='center', va='center', color='red')
            self.canvas.draw()






class AnalysisContextHandler(FileSystemEventHandler):
    """A watchdog handler that emits a signal when the context file is modified or created."""
    def __init__(self, worker):
        super().__init__()
        self.worker = worker

    def on_any_event(self, event):
        if not event.is_directory and os.path.basename(event.src_path).lower() == "run_analysis_context.json":
            if event.event_type in ("modified", "created", "moved"):
                print(f"AnalysisContextHandler detected {event.event_type} in: {event.src_path}")
                self.worker.trigger_update()

class AnalysisContextWatcher(QObject):
    """
    A QObject worker that runs in a separate thread to monitor the
    run_analysis_context.json file for changes.
    """
    context_updated = pyqtSignal()

    def __init__(self, run_dir):
        super().__init__()
        self.run_dir = run_dir
        self._running = True
        self.last_triggered_time = 0
        self._pending_timer = None

    def run(self):
        context_file_path = os.path.join(self.run_dir, "run_analysis_context.json")
        watch_dir = os.path.abspath(os.path.dirname(context_file_path))

        if not os.path.exists(watch_dir):
            return

        event_handler = AnalysisContextHandler(self)
        observer = Observer()
        observer.schedule(event_handler, watch_dir, recursive=False)
        observer.start()

        try:
            while self._running:
                time.sleep(1)
        except Exception as e:
            print(f"AnalysisContextWatcher encountered an error: {e}")
        finally:
            if self._pending_timer:
                self._pending_timer.cancel()
            observer.stop()
            observer.join()
            print("AnalysisContextWatcher stopped.")

    def trigger_update(self):
        # Cancel any pending trailing timer
        if self._pending_timer:
            self._pending_timer.cancel()

        current_time = time.time()
        # Emit immediately if outside debounce window
        if current_time - self.last_triggered_time > 1:
            self.last_triggered_time = current_time
            self.context_updated.emit()

        # Always schedule a trailing update after 0.5s to ensure finished file writes are captured
        def trailing_emit():
            if self._running:
                self.last_triggered_time = time.time()
                self.context_updated.emit()

        self._pending_timer = threading.Timer(0.5, trailing_emit)
        self._pending_timer.daemon = True
        self._pending_timer.start()

    def stop(self):
        self._running = False
        if self._pending_timer:
            self._pending_timer.cancel()




class LLMClientWorker(QObject):
    """
    A worker that runs in a separate thread to communicate with a local LLM.
    It supports both normal streaming and non-streaming structured JSON output.
    """
    chunk_received = pyqtSignal(str)
    finished = pyqtSignal(str, str)

    def __init__(self, messages, base_url="http://localhost:1234/v1", json_schema=None):
        super().__init__()
        self.messages = messages
        self.base_url = base_url
        self.json_schema = json_schema

    def run(self):
        if OpenAI is None:
            self.finished.emit("", "OpenAI library is not installed.")
            return

        full_response_content = ""
        try:
            client = OpenAI(base_url=self.base_url, api_key="not-needed")
            model_name = "local-model"




            if self.json_schema:





                completion = client.chat.completions.create(
                    model=model_name,
                    messages=self.messages,
                    temperature=0.7,
                    stream=False,
                    extra_body={
                        "response_format": self.json_schema
                    }
                )


                full_response_content = completion.choices[0].message.content

                self.chunk_received.emit(full_response_content)

            else:

                stream = client.chat.completions.create(
                    model=model_name,
                    messages=self.messages,
                    temperature=0.7,
                    stream=True,
                )

                for chunk in stream:
                    content = chunk.choices[0].delta.content
                    if content:

                        self.chunk_received.emit(content)
                        full_response_content += content




            self.finished.emit(full_response_content, "")

        except Exception as e:
            error_msg = f"Failed to connect to LLM server at {self.base_url}.\n\n" \
                        f"Please ensure LM Studio or Ollama is running and the server is started.\...n\nError: {e}"
            self.finished.emit("", error_msg)



class LogHighlighter(QSyntaxHighlighter):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.highlighting_rules = []


        error_format = QTextCharFormat()
        error_format.setForeground(QColor("#d32f2f"))
        error_format.setFontWeight(QFont.Weight.Bold)
        pattern = r"^.*ERROR.*$"
        self.highlighting_rules.append((re.compile(pattern), error_format))


        warning_format = QTextCharFormat()
        warning_format.setForeground(QColor("#f57c00"))
        pattern = r"^.*WARNING.*$"
        self.highlighting_rules.append((re.compile(pattern), warning_format))


        info_format = QTextCharFormat()
        info_format.setForeground(QColor("#388e3c"))
        pattern = r"^.*INFO.*$"
        self.highlighting_rules.append((re.compile(pattern), info_format))


        debug_format = QTextCharFormat()
        debug_format.setForeground(QColor("#757575"))
        pattern = r"^.*DEBUG.*$"
        self.highlighting_rules.append((re.compile(pattern), debug_format))

        gen_format = QTextCharFormat()
        gen_format.setForeground(QColor("#3498db"))
        gen_format.setFontWeight(QFont.Weight.Bold)
        pattern = r"^--- Generation \d+/\d+ ---$"
        self.highlighting_rules.append((re.compile(pattern), gen_format))


        fitness_format = QTextCharFormat()
        fitness_format.setForeground(QColor("#2ecc71"))
        fitness_format.setFontWeight(QFont.Weight.Bold)
        pattern = r"best fitness: [\d.]+"
        self.highlighting_rules.append((re.compile(pattern), fitness_format))

    def highlightBlock(self, text):
        """This method is called for each line of text to apply formatting."""
        for pattern, format in self.highlighting_rules:

            for match in pattern.finditer(text):
                start, end = match.span()
                self.setFormat(start, end - start, format)




class ClassDistributionWidget(QFrame):
    """
    A widget to display the class distribution for Train, Valid, and Test splits
    using progress bars.
    """

    def __init__(self, class_names=None):
        super().__init__()
        self.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Sunken)
        self.main_layout = QVBoxLayout(self)




        self.setMaximumHeight(250)


        title_label = QLabel("<b>Live Class Distribution Preview</b>")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(title_label)



        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)


        scroll_content_widget = QWidget()


        self.grid_layout = QGridLayout(scroll_content_widget)
        self.grid_layout.setSpacing(5)


        scroll_area.setWidget(scroll_content_widget)


        self.main_layout.addWidget(scroll_area)


        self.class_widgets = {}

        if class_names:
            self.setup_ui(class_names)

    def setup_ui(self, class_names):
        """Builds the grid of labels and progress bars for the given class names."""

        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.class_widgets = {}


        headers = ["Class", "Train Split", "Validation Split", "Test Split"]
        for i, header in enumerate(headers):
            self.grid_layout.addWidget(QLabel(f"<i>{header}</i>"), 0, i, Qt.AlignmentFlag.AlignCenter)


        for i, class_name in enumerate(class_names):
            row = i + 1
            self.grid_layout.addWidget(QLabel(str(class_name)), row, 0)


            self.class_widgets[class_name] = {}
            for j, split in enumerate(["train", "valid", "test"]):
                col = j + 1
                progress_bar = QProgressBar()
                progress_bar.setRange(0, 100)
                progress_bar.setFormat("%v% ({p}%)")
                progress_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
                progress_bar.setStyleSheet("""
                    QProgressBar {
                        border: 1px solid #ccc;
                        border-radius: 4px;
                        text-align: center;
                        background-color: #f8f8f8;
                        height: 22px;
                        color: black;
                    }
                    QProgressBar::chunk {
                        background-color: #3498db;
                    }
                """)

                self.grid_layout.addWidget(progress_bar, row, col)
                self.class_widgets[class_name][split] = progress_bar

    def update_display(self, distribution_data):
        for class_name, widgets in self.class_widgets.items():
            for split, progress_bar in widgets.items():
                count, pct = distribution_data.get(split, {}).get(class_name, (0, 0.0))

                progress_bar.setValue(int(pct))
                progress_bar.setFormat(f"{count} windows ({pct:.1f}%)")


                chunk_color = "#3498db"
                if count == 0 and (split == 'train' or split == 'valid'):
                    chunk_color = "#d32f2f"
                elif count > 0 and pct < 5 and (split == 'train' or split == 'valid'):
                    chunk_color = "#f57c00"


                progress_bar.setStyleSheet(f"""
                    QProgressBar {{
                        border: 1px solid #ccc;
                        border-radius: 4px;
                        text-align: center;
                        background-color: #f8f8f8;
                        height: 22px;
                        color: black;
                        font-weight: bold;
                    }}
                    QProgressBar::chunk {{
                        background-color: {chunk_color};
                    }}
                """)

    def clear_display(self):
        """Resets the UI to an empty state."""
        self.setup_ui([])




class ScriptRunnerWorker(QObject):

    output_received = pyqtSignal(str)


    finished = pyqtSignal(int, str, str)

    def __init__(self, script_name, args):
        super().__init__()
        self.script_name = script_name
        self.args = args
        self.process = None

    def run(self):
        self.process = QProcess()
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)



        self.process.readyReadStandardOutput.connect(self.on_ready_read)



        self.process.finished.connect(self.on_finished)

        python_executable = sys.executable
        self.process.start(python_executable, [self.script_name] + self.args)


    @pyqtSlot()
    def on_ready_read(self):
        """Emits output as it is received from the subprocess."""
        data = self.process.readAllStandardOutput().data().decode('utf-8', errors='replace')
        self.output_received.emit(data.strip())


    def on_finished(self, exitCode):

        stdout = self.process.readAllStandardOutput().data().decode('utf-8', errors='replace').strip()
        stderr = self.process.readAllStandardError().data().decode('utf-8', errors='replace').strip()
        self.finished.emit(exitCode, stdout, stderr)



class SubprocessWorker(QObject):
    output = pyqtSignal(str)
    finished = pyqtSignal()
    process_started = pyqtSignal()

    generation_update = pyqtSignal(int, int)
    fitness_update = pyqtSignal(str, str)
    best_individual_update = pyqtSignal(str)

    def __init__(self, args=None):
        super().__init__()
        self.process = None
        self.args = args if args else []



    def run(self):
        self.process = QProcess()
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.on_ready_read)
        self.process.finished.connect(self.on_finished)

        environment = self.process.processEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        self.process.setProcessEnvironment(environment)
        
        python_executable = sys.executable
        self.process.start(python_executable, ['main_app.py'] + self.args)
        self.process_started.emit()
        
    @pyqtSlot()
    def stop(self):
        if self.process and self.process.state() == QProcess.ProcessState.Running:
            self.process.kill()
            self.process.waitForFinished()

    def on_ready_read(self):
        data = self.process.readAllStandardOutput().data().decode('utf-8', errors='replace').strip()
        self.output.emit(data)
        
    def on_finished(self):
        self.finished.emit()



class PlottingEventHandler(FileSystemEventHandler):
    def __init__(self, worker):
        super().__init__()
        self.worker = worker

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith('.pkl'):
            print(f"Plotter detected new file: {event.src_path}")
            self.worker.trigger_plot_generation()

class PlottingWorker(QObject):
    new_plots_available = pyqtSignal(str)

    def __init__(self, run_id, config):
        super().__init__()
        self.run_id = run_id
        self.config = config
        self._running = True
        self.last_triggered_time = 0

    def run(self):
        checkpoints_dir = os.path.join("results", self.run_id, "archive_checkpoints")
        if not os.path.exists(checkpoints_dir):
            print(f"Plotter: Checkpoints directory not found, creating it: {checkpoints_dir}")
            os.makedirs(checkpoints_dir)
            
        event_handler = PlottingEventHandler(self)
        observer = Observer()
        observer.schedule(event_handler, checkpoints_dir, recursive=False)
        observer.start()
        print(f"PlottingWorker started, watching '{checkpoints_dir}'")
        

        self.trigger_plot_generation() 

        try:
            while self._running:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            observer.stop()
            observer.join()
            print("PlottingWorker stopped.")

    def trigger_plot_generation(self):

        current_time = time.time()
        if current_time - self.last_triggered_time < 5:
            return
        self.last_triggered_time = current_time



        print(f"PlottingWorker detected change. Emitting signal for run_id: {self.run_id}")
        self.new_plots_available.emit(self.run_id)

    def stop(self):
        self._running = False


class SubjectSelectionFrame(QWidget):

    splits_changed = pyqtSignal()

    def __init__(self, config_data, parent_app):
        super().__init__()
        self.config_data = config_data
        self.parent_app = parent_app
        self.subject_vars = {}
        self.class_names = []
        self.subject_class_map = {}

        main_layout = QVBoxLayout(self)
        
        load_button = QPushButton("Load Subjects from CSV")
        load_button.clicked.connect(self.load_subjects)
        main_layout.addWidget(load_button)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        main_layout.addWidget(scroll_area)

        scroll_content_widget = QWidget()
        scroll_area.setWidget(scroll_content_widget)
        
        self.grid_layout = QGridLayout(scroll_content_widget)
        self.grid_layout.setContentsMargins(10, 10, 10, 10)
        self.grid_layout.setSpacing(5)
        
        self._create_headers()

    def _emit_splits_changed(self):

        self.splits_changed.emit()

    def _create_headers(self):
        headers = ["Subject ID", "Train", "Validation", "Test"]
        for i, header in enumerate(headers):
            label = QLabel(header)
            label.setStyleSheet("font-weight: bold;")
            self.grid_layout.addWidget(label, 0, i, alignment=Qt.AlignmentFlag.AlignCenter)



    def load_subjects(self):
        csv_path_tuple = self.parent_app.vars.get('BASE_CSV_PATH')
        if not csv_path_tuple:
            QMessageBox.critical(self, "Internal Error", "Could not find BASE_CSV_PATH widget binding.")
            return

        csv_path_widget = csv_path_tuple[0]
        csv_path = csv_path_widget.text().strip()


        while self.grid_layout.count() > 4:
            item = self.grid_layout.takeAt(4)
            if item.widget():
                item.widget().deleteLater()
        self.subject_vars = {}
        self.parent_app.data_preview_table.setModel(None)
        self.parent_app.dataset_info_text.clear()
        self.parent_app.class_distribution_widget.clear_display()
        self.class_names = []
        self.subject_class_map = {}


        if not csv_path or not os.path.exists(csv_path):
            if csv_path:
                QMessageBox.warning(self, "CSV File Not Found",
                                    f"The CSV file specified could not be found at the absolute path:\n\n"
                                    f"'{csv_path}'\n\n"
                                    f"This can happen if the file was moved or if you are on a different computer. "
                                    f"Please use the 'Browse' button to locate the file.")
            return


        try:
            df = pd.read_csv(csv_path)
            self.update_data_preview(df)
            self.update_dataset_info(df)
            if 'Class' not in df.columns:
                raise ValueError("'Class' column not found in CSV. This is required for distribution analysis.")



            self.class_names = sorted([str(x) for x in df['Class'].dropna().unique()])
            self.parent_app.update_optimization_target_combo(self.class_names)


            self.parent_app.class_distribution_widget.setup_ui(self.class_names)


            raw_map = df.groupby('Subject')['Class'].apply(list).to_dict()
            self.subject_class_map = {str(k): v for k, v in raw_map.items()}




            if 'Subject' not in df.columns:
                if 'Participant' in df.columns: df['Subject'] = df['Participant']
                elif 'ID' in df.columns: df['Subject'] = df['ID']
                else: raise ValueError("Subject, Participant, or ID column not found in CSV.")

            subjects = natsorted([str(x) for x in df['Subject'].dropna().unique()])

            for i, subject in enumerate(subjects):
                row = i + 1
                self.grid_layout.addWidget(QLabel(str(subject)), row, 0)
                button_group = QButtonGroup(self)
                subject_str = str(subject)
                self.subject_vars[subject_str] = {"Train": QRadioButton(), "Valid": QRadioButton(), "Test": QRadioButton()}

                button_group.addButton(self.subject_vars[subject]["Train"])
                button_group.addButton(self.subject_vars[subject]["Valid"])
                button_group.addButton(self.subject_vars[subject]["Test"])
                self.grid_layout.addWidget(self.subject_vars[subject]["Train"], row, 1, alignment=Qt.AlignmentFlag.AlignCenter)
                self.grid_layout.addWidget(self.subject_vars[subject]["Valid"], row, 2, alignment=Qt.AlignmentFlag.AlignCenter)
                self.grid_layout.addWidget(self.subject_vars[subject]["Test"], row, 3, alignment=Qt.AlignmentFlag.AlignCenter)

                general_cfg = self.parent_app.config_data.get('general', {})
                subject_str = str(subject)
                if subject_str in general_cfg.get('TRAIN_SUBJECTS', []): self.subject_vars[subject]["Train"].setChecked(True)
                elif subject_str in general_cfg.get('VALID_SUBJECTS', []): self.subject_vars[subject]["Valid"].setChecked(True)
                elif subject_str in general_cfg.get('TEST_SUBJECTS', []): self.subject_vars[subject]["Test"].setChecked(True)
                else:
                    self.subject_vars[subject]["Train"].setChecked(True)

                self.subject_vars[subject]["Train"].toggled.connect(self._emit_splits_changed)
                self.subject_vars[subject]["Valid"].toggled.connect(self._emit_splits_changed)
                self.subject_vars[subject]["Test"].toggled.connect(self._emit_splits_changed)
            self._emit_splits_changed()

        except Exception as e:
            QMessageBox.critical(self, "Error loading subjects", f"An error occurred while reading the CSV:\n{e}")


    def update_data_preview(self, df):
        """Displays the first 100 rows of the dataframe in the QTableView."""
        model = QStandardItemModel()
        model.setHorizontalHeaderLabels(df.columns)


        df_head = df.head(100)

        for i, row in df_head.iterrows():
            items = [QStandardItem(str(val)) for val in row]
            model.appendRow(items)

        self.parent_app.data_preview_table.setModel(model)
        self.parent_app.data_preview_table.resizeColumnsToContents()

    def update_dataset_info(self, df):
        """Displays summary statistics of the dataframe."""
        num_rows, num_cols = df.shape

        info_text = f"Total Rows: {num_rows}\n"
        info_text += f"Total Columns: {num_cols}\n\n"

        info_text += "Column Information:\n"
        for col in df.columns:
            dtype = str(df[col].dtype)
            unique_vals = df[col].nunique()
            info_text += f"- {col}: (type: {dtype}, unique values: {unique_vals})\n"

        self.parent_app.dataset_info_text.setPlainText(info_text)

    def get_subject_splits(self):
        train, valid, test = [], [], []
        for subject, buttons in self.subject_vars.items():

            subject_val = subject.item() if hasattr(subject, 'item') else subject
            if buttons["Train"].isChecked(): train.append(subject_val)
            elif buttons["Valid"].isChecked(): valid.append(subject_val)
            elif buttons["Test"].isChecked(): test.append(subject_val)
        return train, valid, test



class EditableListWidget(QWidget):
    """
    A custom widget for managing a list of items with Add and Remove buttons.
    """
    def __init__(self, initial_items=None, item_type=str):
        super().__init__()
        self.item_type = item_type

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(4)

        self.list_widget = QListWidget()
        self.list_widget.setAlternatingRowColors(True)

        controls_layout = QHBoxLayout()
        self.input_line = QLineEdit()
        self.add_button = QPushButton("Add")
        self.remove_button = QPushButton("Remove")

        controls_layout.addWidget(self.input_line)
        controls_layout.addWidget(self.add_button)
        controls_layout.addWidget(self.remove_button)

        main_layout.addWidget(self.list_widget)
        main_layout.addLayout(controls_layout)


        self.add_button.clicked.connect(self.add_item)
        self.remove_button.clicked.connect(self.remove_item)
        self.input_line.returnPressed.connect(self.add_item)

        if initial_items:
            self.set_items(initial_items)

    def add_item(self):
        text = self.input_line.text().strip()
        if not text:
            return


        try:
            _ = self.item_type(text)
        except ValueError:
            QMessageBox.warning(self, "Invalid Type", f"The value '{text}' could not be converted to the required type ({self.item_type.__name__}).")
            return

        self.list_widget.addItem(text)
        self.input_line.clear()

    def remove_item(self):
        selected_items = self.list_widget.selectedItems()
        if not selected_items:
            return
        for item in selected_items:
            self.list_widget.takeItem(self.list_widget.row(item))

    def get_items(self):
        """Returns a list of all items, converted to the correct type."""
        items = []
        for i in range(self.list_widget.count()):
            try:

                items.append(self.item_type(self.list_widget.item(i).text()))
            except ValueError:

                print(f"Warning: Could not convert '{self.list_widget.item(i).text()}' to {self.item_type}")
        return items

    def set_items(self, items):
        """Clears the list and populates it with new items."""
        self.list_widget.clear()
        if items:
            self.list_widget.addItems([str(item) for item in items])


class ConfiguratorApp(QMainWindow):
    stop_ga_process_signal = pyqtSignal()
    def __init__(self, config_path=''):
        super().__init__()
        self.setWindowTitle("xAutoGA Configurator & Runner")
        self.setGeometry(100, 100, 1400, 800)
        self.setStyleSheet("""
            QSpinBox, QDoubleSpinBox {
                min-width: 80px;
            }
        """)



        self.config_path = ""



        self.config_data = self._get_default_config_structure()

        self.vars = {}
        self.is_capturing_architecture = False
        self.plot_runner_thread = None
        self.plot_runner_worker = None
        self.assistant_response_start_cursor = None
        self.chat_log_path = None

        self.current_run_id = None
        self.ga_worker = None
        self.plotting_worker = None
        self.ga_thread = None
        self.plotting_thread = None
        self.chat_history = []
        self.current_llm_response = ""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        self.class_distribution_widget = ClassDistributionWidget()


        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        self.analysis_watcher_worker = None
        self.analysis_watcher_thread = None


        left_pane_widget = QWidget()
        left_pane_layout = QVBoxLayout(left_pane_widget)
        left_pane_layout.setContentsMargins(0, 0, 0, 0)
        self.left_notebook = QTabWidget()
        left_pane_layout.addWidget(self.left_notebook)



        right_notebook = QTabWidget()


        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        font = QFont(); font.setFamily("Consolas"); font.setPointSize(10)
        self.log_text.setFont(font)
        self.log_text.setStyleSheet("background-color: #f0f0f0; color: black; font-family: Monospace;")
        self.highlighter = LogHighlighter(self.log_text.document())
        log_layout.addWidget(self.log_text)
        right_notebook.addTab(log_tab, "Log Output")


        self.create_monitoring_tab(right_notebook)
        self.create_plots_tab(right_notebook)
        self.create_rules_tab(right_notebook)


        splitter.addWidget(left_pane_widget)
        splitter.addWidget(right_notebook)
        splitter.setSizes([500, 900])


        self.create_config_tab()
        self.create_input_data_tab()


        self.create_tabs()
        self.update_kernel_size_constraints()


    def update_optimization_target_combo(self, class_names):
        """Populates the optimization target dropdown with the active dataset classes."""
        combo_tuple = self.vars.get("ga_OPTIMIZATION_TARGET_CLASS") or self.vars.get("OPTIMIZATION_TARGET_CLASS")
        if not combo_tuple:
            return
        combo = combo_tuple[0]

        # Block signals to prevent triggering modified hooks during update
        combo.blockSignals(True)

        current_selection = combo.currentText()

        combo.clear()
        combo.addItem("Macro Average (All Classes)", None)
        for class_name in class_names:
            combo.addItem(str(class_name), str(class_name))

        # Restore selection if it still exists in the newly loaded dataset
        restore_idx = combo.findText(current_selection)
        if restore_idx != -1:
            combo.setCurrentIndex(restore_idx)
        else:
            combo.setCurrentIndex(0)

        combo.blockSignals(False)

    def start_analysis_context_watcher(self):
        """Starts the watchdog thread to monitor run_analysis_context.json."""
        if self.analysis_watcher_thread and self.analysis_watcher_thread.isRunning():
            return

        if not self.current_run_id:
            return

        results_dir = "results"
        if hasattr(self, 'vars') and 'RESULTS_DIR' in self.vars:
            results_dir = self.vars['RESULTS_DIR'][0].text() or "results"
        run_dir = os.path.join(results_dir, self.current_run_id)
        if not os.path.exists(run_dir):
            run_dir = os.path.join("results", self.current_run_id)

        self.analysis_watcher_thread = QThread()
        self.analysis_watcher_worker = AnalysisContextWatcher(run_dir)
        self.analysis_watcher_worker.moveToThread(self.analysis_watcher_thread)

        self.analysis_watcher_worker.context_updated.connect(self.on_analysis_context_updated)

        self.analysis_watcher_thread.started.connect(self.analysis_watcher_worker.run)
        self.analysis_watcher_thread.finished.connect(self.analysis_watcher_worker.deleteLater)

        self.analysis_watcher_thread.start()

        self.on_analysis_context_updated()

    @pyqtSlot()
    def on_analysis_context_updated(self):
        """
        Reads the context JSON file and updates all relevant monitoring widgets.
        This is the main reactive slot for the dashboard.
        """
        if not self.current_run_id:
            return

        results_dir = "results"
        if hasattr(self, 'vars') and 'RESULTS_DIR' in self.vars:
            results_dir = self.vars['RESULTS_DIR'][0].text() or "results"

        context_file_path = os.path.join(results_dir, self.current_run_id, "run_analysis_context.json")
        if not os.path.exists(context_file_path):
            context_file_path = os.path.join("results", self.current_run_id, "run_analysis_context.json")

        if not os.path.exists(context_file_path):
            return

        # Retry loop to handle Windows file write locks and 0-byte truncation
        data = None
        for _ in range(5):
            try:
                with open(context_file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:
                        data = json.loads(content)
                        break
            except (PermissionError, json.JSONDecodeError, OSError):
                time.sleep(0.15)

        if not data:
            return

        try:
            hyperparams = data.get("BEST_HYPERPARAMETERS", "No hyperparameters found.")
            if self.best_individual_text.toPlainText() != hyperparams:
                self.best_individual_text.setPlainText(hyperparams)

            summary = data.get("BEST_MODEL_SUMMARY", "No model summary found.")
            if self.model_summary_display.toPlainText() != summary:
                self.model_summary_display.setPlainText(summary)

            # Prefer test report; fall back to validation report if test report is empty
            report = data.get("BEST_MODEL_TEST_REPORT", {})
            if not report:
                report = data.get("BEST_MODEL_VALIDATION_REPORT", {})

            if report:
                report_str = ""
                headers = ["", "precision", "recall", "f1-score", "support"]
                report_str += f"{'':<12}{headers[1]:>12}{headers[2]:>12}{headers[3]:>12}{headers[4]:>12}\n\n"
                for key, metrics in report.items():
                    if isinstance(metrics, dict):
                        report_str += f"{key:<12}{metrics.get('precision', 0.0):>12.4f}{metrics.get('recall', 0.0):>12.4f}{metrics.get('f1-score', 0.0):>12.4f}{metrics.get('support', 0):>12.0f}\n"
                self.classification_report_display.setPlainText(report_str)

                current_best_f1 = report.get("macro avg", {}).get("f1-score", 0.0)
                self.best_fitness_label.setText(f"<b style='font-size: 22px; color: #2ecc71;'>{current_best_f1:.4f}</b>")

                try:
                    initial_f1 = float(self.initial_fitness_label.text())
                    if initial_f1 > 0:
                        improvement = ((current_best_f1 - initial_f1) / initial_f1) * 100
                        self.improvement_label.setText(f"<b style='color: #27ae60;'>+{improvement:.2f}%</b>")
                except (ValueError, TypeError):
                    pass

            # Prefer test confusion matrix; fall back to validation confusion matrix
            cm_data = data.get("BEST_MODEL_TEST_CONFUSION", [])
            if not cm_data:
                cm_data = data.get("BEST_MODEL_VALIDATION_CONFUSION", [])

            class_labels_str = data.get("CLASSES", "")
            class_labels = [label.strip() for label in class_labels_str.split(',')] if class_labels_str else []

            if cm_data and class_labels:
                self.cm_plotter.update_plot(cm_data, class_labels)

        except Exception as e:
            print(f"Error reading or updating context file in GUI: {e}")





    def _calculate_stft_shape(self):
        """
        Calculates the expected (frequency_bins, time_bins) shape of the STFT output
        based on the current GUI settings. Returns (height, width) or (None, None) on error.
        """
        try:

            fs = self.vars['FS'][0].value()
            window_options = self.vars['WINDOW_SIZE_SECONDS_OPTIONS'][0].get_items()
            nperseg_divisor = self.vars['INITIAL_NPERSEG_DIVISOR'][0].value()


            if not window_options:
                return None, None

            min_window_sec = min(window_options)
            window_samples = int(min_window_sec * fs)
            nperseg = window_samples // nperseg_divisor

            if nperseg <= 0:
                return None, None


            freq_bins = (nperseg // 2) + 1
            time_bins = (window_samples - nperseg) // (nperseg // 2) + 1

            return freq_bins, time_bins

        except (KeyError, ValueError, IndexError, ZeroDivisionError):

            return None, None



    def update_kernel_size_constraints(self):
        """
        Updates the maximum allowed value for the 2D Conv kernel size SpinBox
        based on the STFT shape derived from other GUI settings.
        """
        height, width = self._calculate_stft_shape()


        kernel_widget_key = 'conv_block_bounds_kernel_size'
        if kernel_widget_key not in self.vars:
            return

        min_box, max_box = self.vars[kernel_widget_key][0]

        if height is not None and width is not None:

            new_max = min(height, width)


            max_box.setMaximum(new_max * 3)
            self.log_text.appendPlainText(f"[Config] Updated 2D kernel size max to {3 * new_max} based on STFT shape ({height}x{width}).")



            min_box.setMaximum(new_max)


            if max_box.value() > new_max:
                max_box.setValue(new_max)
        else:

            max_box.setMaximum(100)
            min_box.setMaximum(100)

    def update_and_display_distributions(self):
        """
        Calculates and displays class distributions based on current GUI settings.
        This is the core logic function that gets triggered by user actions.
        """

        train_subjects, valid_subjects, test_subjects = self.subject_selection_frame.get_subject_splits()
        subject_map = self.subject_selection_frame.subject_class_map
        class_names = self.subject_selection_frame.class_names

        if not class_names or not subject_map:

            return


        try:

            window_options = self.vars['WINDOW_SIZE_SECONDS_OPTIONS'][0].get_items()
            max_window_sec = max(window_options) if window_options else 2.0
            fs = self.vars['FS'][0].value()
            window_len_samples = int(max_window_sec * fs)
        except (KeyError, ValueError, IndexError) as e:

            print(f"Warning: Could not get window size for distribution calculation: {e}. Using default.")
            max_window_sec = 2.0
            window_len_samples = 200


        split_counts = {'train': {}, 'valid': {}, 'test': {}}


        for split_dict in split_counts.values():
            for c in class_names:
                split_dict[c] = 0


        for subject in train_subjects:
            if subject in subject_map:
                for class_label in subject_map[subject]:
                    split_counts['train'][class_label] += 1


        for subject in valid_subjects:
            if subject in subject_map:
                for class_label in subject_map[subject]:
                    split_counts['valid'][class_label] += 1


        for subject in test_subjects:
            if subject in subject_map:
                for class_label in subject_map[subject]:
                    split_counts['test'][class_label] += 1


        final_distribution = {'train': {}, 'valid': {}, 'test': {}}
        for split_name, class_counts in split_counts.items():

            total_windows_in_split = sum(count // window_len_samples for count in class_counts.values())

            for class_name, raw_count in class_counts.items():
                window_count = raw_count // window_len_samples
                percentage = (window_count / total_windows_in_split * 100) if total_windows_in_split > 0 else 0.0
                final_distribution[split_name][class_name] = (window_count, percentage)


        self.class_distribution_widget.update_display(final_distribution)

    def _render_json_analysis_to_html(self, data: dict) -> str:
        """
        Takes a dictionary parsed from the LLM's JSON response and
        builds a well-formatted HTML string for display.
        """
        html = ""


        html += "<h2>Key Principles for High-Performance Models</h2>"
        principles = data.get("high_performance_principles", [])
        if principles:
            html += "<ul>"
            for item in principles:
                html += f"<li>{item}</li>"
            html += "</ul>"
        else:
            html += "<p><i>No high-performance principles were identified.</i></p>"


        html += "<h2>Common Patterns of Low-Performance Models</h2>"
        patterns = data.get("low_performance_patterns", [])
        if patterns:
            html += "<ul>"
            for item in patterns:
                html += f"<li>{item}</li>"
            html += "</ul>"
        else:
            html += "<p><i>No specific low-performance patterns were identified.</i></p>"


        html += "<h2>Recommended Hyperparameter Strategy</h2>"
        strategy = data.get("recommended_strategy", [])
        if strategy:
            html += "<ul>"
            for item in strategy:
                html += f"<li>{item}</li>"
            html += "</ul>"
        else:
            html += "<p><i>No specific strategy was recommended.</i></p>"

        return html

    def _render_full_chat_history(self):
        """Clears the display and renders the entire chat history, now assuming content is pre-formatted HTML."""
        self.rules_display.clear()

        for i, message in enumerate(self.chat_history):
            role = message.get('role')
            content = message.get('content', '')


            if role == 'user' and i == 1:
                continue

            from html import escape

            if role == 'user':

                safe_content = escape(content)
                self.rules_display.append(f"<br><br><b style='color:#3498db;'>You:</b><br>{safe_content}")
            elif role == 'assistant':


                html_content = content.replace('```json','').replace('```','')
                self.rules_display.append(f"<br><br><b style='color:#2ecc71;'>Assistant:</b><br>{html_content}")


        self.rules_display.verticalScrollBar().setValue(self.rules_display.verticalScrollBar().maximum())

    def _display_existing_plots(self):
        """Finds and displays all existing .png plots from the current run's figures directory."""
        if not self.current_run_id:
            return

        figures_dir = os.path.join("results", self.current_run_id, "figures")
        if not os.path.isdir(figures_dir):

            return


        while self.plots_grid_layout.count():
            item = self.plots_grid_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()


        image_files = natsorted(glob.glob(os.path.join(figures_dir, "*.png")))

        if not image_files:
            return

        num_cols = 3
        row, col = 0, 0

        for image_path in image_files:
            pixmap = QPixmap(image_path)
            plot_widget = QWidget()
            plot_layout = QVBoxLayout(plot_widget)
            plot_layout.setContentsMargins(0, 0, 0, 0)


            title_text = os.path.basename(image_path).replace('.png', '').replace('_', ' ').title()
            title_label = QLabel(title_text)
            title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            image_label = QLabel()

            image_label.setPixmap(pixmap.scaledToWidth(350, Qt.TransformationMode.SmoothTransformation))
            image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            plot_layout.addWidget(title_label)
            plot_layout.addWidget(image_label)

            self.plots_grid_layout.addWidget(plot_widget, row, col)

            col += 1
            if col >= num_cols:
                col = 0
                row += 1

        self.log_text.appendPlainText(f"Displayed {len(image_files)} existing plots for run '{self.current_run_id}'.")



    def _extract_json_from_llm_response(self, text: str) -> str:
        """
        Finds and extracts the main JSON object from a string that might
        be wrapped in markdown code fences or other text.
        """
        try:

            start_index = text.find('{')

            end_index = text.rfind('}')

            if start_index != -1 and end_index != -1 and end_index > start_index:

                return text[start_index : end_index + 1]
            else:


                return text
        except Exception:

            return text

    def _save_chat_history(self):
        """Saves the current self.chat_history to its designated file path."""
        if not self.chat_log_path or not self.chat_history:
            return

        try:
            with open(self.chat_log_path, 'w') as f:
                json.dump(self.chat_history, f, indent=2)
            self.log_text.appendPlainText(f"Chat history saved to {self.chat_log_path}")
        except Exception as e:
            self.log_text.appendPlainText(f"Error saving chat history: {e}")

    @pyqtSlot(str)
    def on_llm_chunk_received(self, chunk):
        """Appends a chunk of text from the LLM to the display."""
        chunk = chunk.replace('```json','').replace('```','')
        self.rules_display.insertPlainText(chunk)
        self.current_llm_response += chunk

    def _start_llm_worker(self, messages, json_schema=None):
        """Creates, configures, and starts the LLM worker in a background thread."""
        self.setCursor(Qt.CursorShape.WaitCursor)

        self.llm_thread = QThread()
        self.llm_worker = LLMClientWorker(messages=messages, base_url="http://localhost:1234/v1", json_schema=json_schema)
        self.llm_worker.moveToThread(self.llm_thread)


        self.llm_worker.chunk_received.connect(self.on_llm_chunk_received)
        self.llm_worker.finished.connect(self.on_llm_synthesis_finished)

        self.llm_thread.started.connect(self.llm_worker.run)
        self.llm_worker.finished.connect(self.llm_thread.quit)
        self.llm_worker.finished.connect(self.llm_worker.deleteLater)
        self.llm_thread.finished.connect(self.llm_thread.deleteLater)

        self.llm_thread.start()




    def load_run_for_analysis(self, analysis_dir=None):
        """
        Loads a completed run's configuration and chat history. Assumes the
        CSV path in the config is absolute and valid.
        """

        if self.ga_thread and self.ga_thread.isRunning():
            QMessageBox.warning(self, "Process Running", "Cannot load another run while a process is active.")
            return

        if not analysis_dir:
            analysis_dir = QFileDialog.getExistingDirectory(self, "Select Completed Run for Analysis", "results/")

        if not analysis_dir:
            return

        config_path = os.path.join(analysis_dir, "config.json")
        if not os.path.exists(config_path):
            QMessageBox.critical(self, "Error", f"Could not find 'config.json' in the selected directory:\n{analysis_dir}")
            return

        self.log_text.clear()
        self.log_text.appendPlainText(f"--- Loading run for analysis: {os.path.basename(analysis_dir)} ---")



        self.config_path = config_path
        self.config_data = self.load_config()
        self.refresh_all_gui_fields()
        self.current_run_id = os.path.basename(analysis_dir)


        self.chat_log_path = os.path.join(analysis_dir, "chat_log.json")
        self.chat_history = []
        self.rules_display.clear()


        if os.path.exists(self.chat_log_path):
            try:
                with open(self.chat_log_path, 'r') as f:
                    self.chat_history = json.load(f)
                self.log_text.appendPlainText("Successfully loaded saved chat history.")
            except Exception as e:
                self.log_text.appendPlainText(f"Could not load or parse chat history file: {e}")

        self._render_full_chat_history()
        if not self.chat_history:
            self.rules_display.setText("Click 'Extract Rules' to begin analysis.")

        self._display_existing_plots()
        self.on_analysis_context_updated()
        self.log_text.appendPlainText(f"Successfully loaded run '{self.current_run_id}'.")
        QMessageBox.information(self, "Run Loaded", f"Successfully loaded run '{self.current_run_id}'.")
        self.retrain_button.setEnabled(True)
        self.extract_rules_button.setEnabled(True)
        self.generate_rules_button.setEnabled(True)








    def on_extract_rules_clicked(self):
        """Triggers the background rule extraction process."""
        if not self.current_run_id:
            QMessageBox.warning(self, "No Run Selected", "Please run a GA process or resume one first.")
            return


        if hasattr(self, 'rule_worker_thread') and self.rule_worker_thread and self.rule_worker_thread.isRunning():
            self.log_text.appendPlainText("\n--- Rule extraction is already in progress. ---")
            return

        self.log_text.appendPlainText(f"\n--- Starting rule extraction for run: {self.current_run_id} ---")
        self.rules_display.setText("<i>Extracting robust design rules... This may take a few minutes.</i>")
        self.setCursor(Qt.CursorShape.WaitCursor)

        self.rule_extraction_output = ""

        self.rule_worker_thread = QThread()
        self.rule_worker = ScriptRunnerWorker('rule.py', [self.current_run_id])
        self.rule_worker.moveToThread(self.rule_worker_thread)

        self.rule_worker_thread.started.connect(self.rule_worker.run)
        self.rule_worker.output_received.connect(self.on_rule_output_received)
        self.rule_worker.finished.connect(self.on_rule_extraction_finished)


        self.rule_worker.finished.connect(self.rule_worker_thread.quit)
        self.rule_worker.finished.connect(self.rule_worker.deleteLater)
        self.rule_worker_thread.finished.connect(self.rule_worker_thread.deleteLater)
        self.rule_worker_thread.finished.connect(lambda: setattr(self, 'rule_worker_thread', None))


        self.rule_worker_thread.start()







    @pyqtSlot(str)
    def on_rule_output_received(self, text):
        """Accumulates the output from the rule.py script."""
        self.rule_extraction_output += text + "\n"

    def on_rule_extraction_finished(self, exitCode, stdout, stderr):
        stdout = self.rule_extraction_output

        self.unsetCursor()
        self.log_text.appendPlainText("--- Rule extraction finished. ---")
        if exitCode != 0:
            error_message = f"Failed to extract rules. Error:\n{stderr or stdout}"
            QMessageBox.critical(self, "Rule Extraction Error", error_message)
            self.rules_display.setText(f"<p style='color:red;'>{error_message}</p>")
            return




        def format_rules_to_html(raw_text_block):
            html_parts = []
            lines = raw_text_block.strip().split('\n')

            in_rule_block = False
            for line in lines:
                line = line.strip()


                if not line or "cross-validation" in line or "--- Top" in line or line.startswith("---"):
                    continue

                if line.startswith("Rule #"):
                    if in_rule_block:
                        html_parts.append("</ul></div>")

                    rule_match = re.search(r"Rule #(\d+)\s*\((.*)\)", line)
                    rule_num, metadata = rule_match.groups()

                    html_parts.append('<div class="rule-card">')
                    html_parts.append(f'<h3>Rule #{rule_num}</h3>')
                    html_parts.append(f'<p class="metadata">{metadata}</p>')
                    in_rule_block = True

                elif line.startswith("IF"):
                    html_parts.append('<ul class="conditions">')

                elif in_rule_block:
                    condition = line.replace("AND ", "").strip()
                    safe_condition = condition.replace('<', '&lt;').replace('>', '&gt;')

                    if safe_condition:
                        html_parts.append(f"<li>{safe_condition}</li>")


            if in_rule_block:
                html_parts.append("</ul></div>")

            return "".join(html_parts) if html_parts else "<p>No valid rules found.</p>"


        parts = stdout.split("--- Finding Rules for Low-Performance Models")
        high_perf_raw = parts[0]
        low_perf_raw = parts[1] if len(parts) > 1 else ""

        html_output = """
        <style>
            .rule-card { background-color: #f9f9f9; border: 1px solid #e1e1e1; border-radius: 8px; padding: 12px; margin-bottom: 15px; font-family: sans-serif; }
            h2 { color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 5px; margin-top: 10px; }
            h3 { color: #333; margin: 0 0 5px 0; font-size: 16px; }
            p.metadata { color: #7f8c8d; font-size: 12px; margin: 0 0 10px 0; }
            ul.conditions { margin: 0; padding-left: 20px; }
            li { margin-bottom: 5px; color: #34495e; font-family: Consolas, 'Courier New', monospace; }
        </style>
        """

        html_output += "<h2>✅ Key Patterns in High-Performance Models</h2>"
        html_output += format_rules_to_html(high_perf_raw)

        html_output += "<h2>❌ Key Patterns in Low-Performance Models</h2>"
        html_output += format_rules_to_html(low_perf_raw)

        self.rules_display.setHtml(html_output)
        self.log_text.appendPlainText("Successfully extracted and displayed formatted rules.")


    def on_ask_button_clicked(self):
        """Handles follow-up questions from the user."""
        question = self.ask_input.text().strip()
        if not question:
            return

        if not self.chat_history:
            QMessageBox.warning(self, "No Context", "Please run 'Synthesize Design Heuristics' first to start a conversation.")
            return


        self.rules_display.append(f"<br><br><b style='color:#3498db;'>You:</b><br>{question}")
        self.chat_history.append({"role": "user", "content": question})
        self._save_chat_history()

        self.ask_input.clear()
        self.current_llm_response = ""



        self.rules_display.append("<br><br><b style='color:#2ecc71;'>Assistant:</b><br>")
        self.assistant_response_start_cursor = self.rules_display.textCursor()


        self._start_llm_worker(initial_messages, json_schema=LLM_ANALYSIS_SCHEMA)

    def _get_placeholder_rules_html(self):
        """Returns the placeholder LLM-generated rules as an HTML string."""

        return ""






    def on_generate_rules_clicked(self):
        """
        Generates the initial LLM prompt and starts the streaming worker.
        This is the entry point for a new conversation.
        """

        if not self.current_run_id:
            QMessageBox.warning(self, "No Run Loaded", "Please run a GA or use 'Load Run for Analysis' first.")
            return
        run_dir = os.path.join("results", self.current_run_id)
        context_path = os.path.join(run_dir, "run_analysis_context.json")
        try:
            with open(context_path, 'r') as f:
                llm_context = json.load(f)
        except FileNotFoundError:
            QMessageBox.critical(self, "Context File Not Found", f"The analysis context file was not found at:\n{context_path}")
            return
        raw_rules_text = self.rules_display.toPlainText()
        if "Rule #" not in raw_rules_text:
            QMessageBox.warning(self, "No Rules Found", "Please run 'Extract Rules' first.")
            return

        self.log_text.appendPlainText("\n--- Assembling prompt and starting LLM synthesis... ---")

        self.rules_display.setHtml("")
        self.current_llm_response = ""
        self.chat_history = []



        self.rules_display.append("<b style='color:#2ecc71;'>Assistant:</b>")
        self.assistant_response_start_cursor = self.rules_display.textCursor()



        separator = "--- Finding Rules for Low-Performance Models"
        if separator in raw_rules_text:
            parts = raw_rules_text.split(separator); high_perf_rules = parts[0]; low_perf_rules = parts[1]
        else:
            high_perf_rules = raw_rules_text; low_perf_rules = "No low-performance rules were found."
        prompt_data = {
            "DATA_SHAPE": llm_context.get("DATA_SHAPE", "N/A"), "FEATURE_NAMES": llm_context.get("FEATURE_NAMES", "N/A"),
            "CLASSES": llm_context.get("CLASSES", "N/A"), "CLASS_DISTRIBUTION_TABLE": llm_context.get("CLASS_DISTRIBUTION_TABLE", "N/A"),
            "MODEL_SUMMARY": llm_context.get("BEST_MODEL_SUMMARY", "N/A"), "BEST_HYPERPARAMETERS": llm_context.get("BEST_HYPERPARAMETERS", "N/A"),
            "CLASSIFICATION_REPORT": json.dumps(llm_context.get("BEST_MODEL_VALIDATION_REPORT", {}), indent=4),
            "HIGH_PERF_RULES": high_perf_rules, "LOW_PERF_RULES": low_perf_rules
        }
        final_prompt = LLM_PROMPT_TEMPLATE.format(**prompt_data)
        initial_messages = [
            {"role": "system", "content": "You are a helpful expert ML research assistant."},
            {"role": "user", "content": final_prompt}
        ]
        self.chat_history.extend(initial_messages)
        self._start_llm_worker(self.chat_history)

    def on_dynamic_context_generated(self, exitCode, stdout, stderr):
        """
        STEP 2 of the LLM chain: Handles the result from the context generator
        and triggers the LLM worker.
        """
        print(stdout)
        if exitCode != 0:
            self.unsetCursor()
            QMessageBox.critical(self, "Context Generation Error", f"Failed to generate dynamic context:\n{stderr}")
            self.rules_display.setText(f"<p style='color:red;'>Error creating context from checkpoint.</p>")
            return


        dynamic_context = json.loads(stdout)
        self.pending_llm_context.update(dynamic_context)

        self.log_text.appendPlainText("--- Context generated. Synthesizing with local LLM... ---")
        self.rules_display.setText("<i>Context complete. Synthesizing with local LLM... (Step 2/2)</i>")


        prompt_data = {
            "DATA_SHAPE": self.pending_llm_context.get("DATA_SHAPE", "N/A"),
            "FEATURE_NAMES": self.pending_llm_context.get("FEATURE_NAMES", "N/A"),
            "CLASSES": self.pending_llm_context.get("CLASSES", "N/A"),
            "CLASS_DISTRIBUTION_TABLE": self.pending_llm_context.get("CLASS_DISTRIBUTION_TABLE", "N/A"),
            "MODEL_SUMMARY": self.pending_llm_context.get("BEST_MODEL_SUMMARY", "N/A"),
            "BEST_HYPERPARAMETERS": self.pending_llm_context.get("BEST_HYPERPARAMETERS", "N/A"),
            "CLASSIFICATION_REPORT": json.dumps(self.pending_llm_context.get("BEST_MODEL_VALIDATION_REPORT", {}), indent=4),
            "HIGH_PERF_RULES": self.pending_llm_context.get("HIGH_PERF_RULES", ""),
            "LOW_PERF_RULES": self.pending_llm_context.get("LOW_PERF_RULES", "")
        }
        final_prompt = LLM_PROMPT_TEMPLATE.format(**prompt_data)


        self.llm_thread = QThread()
        self.llm_worker = LLMClientWorker(prompt=final_prompt, base_url="http://localhost:1234/v1")
        self.llm_worker.moveToThread(self.llm_thread)

        self.llm_thread.started.connect(self.llm_worker.run)
        self.llm_worker.finished.connect(self.on_llm_synthesis_finished)
        self.llm_worker.finished.connect(self.llm_thread.quit)
        self.llm_worker.finished.connect(self.llm_worker.deleteLater)
        self.llm_thread.finished.connect(self.llm_thread.deleteLater)

        self.llm_thread.start()


    def on_llm_synthesis_finished(self, full_response, error):
        """
        Handles the completion of an LLM stream. It attempts to parse the
        response as JSON and renders it to structured HTML.
        """
        self.unsetCursor()
        final_html_content = ""

        if error:
            final_html_content = f"<p style='color:red;'><b>Error:</b> {error}</p>"
            self.log_text.appendPlainText(f"\n--- LLM Error: {error} ---")

        elif full_response:
            try:

                clean_json_str = self._extract_json_from_llm_response(full_response)


                parsed_json = json.loads(clean_json_str)

                final_html_content = self._render_json_analysis_to_html(parsed_json)
                self.log_text.appendPlainText("\n--- LLM stream finished. Successfully parsed JSON and rendered HTML. ---")

            except json.JSONDecodeError:

                self.log_text.appendPlainText("\n--- LLM stream finished. FAILED to parse JSON response. ---")
                error_msg = ("<b>LLM Response Error:</b> The model's output was not valid JSON. "
                           "Displaying raw output below.")
                final_html_content = f"<p style='color:orange;'>{error_msg}</p><pre>{full_response}</pre>"


        if final_html_content:

            self.chat_history.append({"role": "assistant", "content": final_html_content})
            self._save_chat_history()


        self._render_full_chat_history()


        self.current_llm_response = ""
        self.assistant_response_start_cursor = None

    def create_rules_tab(self, parent_notebook):
        """Creates the 'Design Rules' tab with its widgets."""
        rules_tab = QWidget()
        main_layout = QVBoxLayout(rules_tab)


        controls_group = QGroupBox("Actions")
        controls_layout = QHBoxLayout(controls_group)


        self.extract_rules_button = QPushButton("📊 Extract Rules")
        self.extract_rules_button.setToolTip(
            "Extracts the best and worst performing individuals from the GA run."
        )
        self.extract_rules_button.clicked.connect(self.on_extract_rules_clicked)


        self.generate_rules_button = QPushButton("🧬 Synthesize Design Heuristics (from LLM)")
        self.generate_rules_button.setToolTip(
            "Analyzes the best and worst rules found by the GA\n"
            "and uses an LLM to generate human-readable design advice."
        )
        self.generate_rules_button.clicked.connect(self.on_generate_rules_clicked)

        self.retrain_button = QPushButton("🚀 Retrain Best Model & Export")
        self.retrain_button.setToolTip(
            "Takes the best architecture found by the GA, retrains it on the full\n"
            "training set, and evaluates it on the hold-out test set."
        )
        self.retrain_button.setStyleSheet("background-color: #f7d794;")
        self.retrain_button.setEnabled(False)
        self.retrain_button.clicked.connect(self.on_retrain_clicked)

        controls_layout.addWidget(self.extract_rules_button)
        controls_layout.addWidget(self.generate_rules_button)
        controls_layout.addWidget(self.retrain_button)
        controls_layout.addStretch()

        main_layout.addWidget(controls_group)


        display_group = QGroupBox("")
        display_layout = QVBoxLayout(display_group)


        self.rules_display = QTextEdit()
        self.rules_display.setReadOnly(True)

        self.rules_display.setFontFamily("Times New Roman")
        self.rules_display.setFontPointSize(13)
        self.rules_display.setStyleSheet("""
            QTextEdit {
                background-color: #fafafa;
                border: 1px solid #cccccc;
                border-radius: 6px;
                padding: 8px;
                color: #222222;
                line-height: 1.5;
            }
        """)

        self.rules_display.setText("Click the 'Extract Rules' button above to generate design recommendations based on the GA results.")
        display_layout.addWidget(self.rules_display)


        ask_container_widget = QWidget()
        ask_layout = QHBoxLayout(ask_container_widget)
        ask_layout.setContentsMargins(0, 5, 0, 0)

        self.ask_input = QLineEdit()
        self.ask_input.setPlaceholderText("Ask a follow-up question about the design rules...")
        self.ask_button = QPushButton("Ask")
        self.ask_button.clicked.connect(self.on_ask_button_clicked)

        ask_layout.addWidget(self.ask_input)
        ask_layout.addWidget(self.ask_button)

        display_layout.addWidget(ask_container_widget)


        main_layout.addWidget(display_group)


        main_layout.setStretchFactor(display_group, 1)

        parent_notebook.addTab(rules_tab, "Design Rules")








    def on_retrain_clicked(self):
        """Triggers the background retraining process for the current run."""
        if not self.current_run_id:
            QMessageBox.warning(self, "No Run Loaded", "Please load a completed run before retraining.")
            return




        run_dir = os.path.join(self.vars['RESULTS_DIR'][0].text(), self.current_run_id)
        best_individual_path = os.path.join(run_dir, "best_individual.pkl")

        if not os.path.exists(best_individual_path):
            QMessageBox.critical(self, "File Not Found",
                                f"The required 'best_individual.pkl' file was not found in the run directory:\n\n"
                                f"{run_dir}\n\n"
                                "This can happen if the GA run was stopped before the first generation completed. "
                                "Please ensure the GA has run for at least one full generation.")
            return




        if (hasattr(self, 'retrain_thread') and self.retrain_thread and self.retrain_thread.isRunning()) or \
        (self.ga_thread and self.ga_thread.isRunning()):
            self.log_text.appendPlainText("\n--- A process is already running. Please wait. ---")
            return

        self.log_text.appendPlainText(f"\n--- Starting final retraining for run: {self.current_run_id} ---")
        self.setCursor(Qt.CursorShape.WaitCursor)
        self.retrain_button.setEnabled(False)

        self.retrain_thread = QThread()

        self.retrain_worker = ScriptRunnerWorker('retrain.py', [self.current_run_id])
        self.retrain_worker.moveToThread(self.retrain_thread)

        self.retrain_thread.started.connect(self.retrain_worker.run)
        self.retrain_worker.output_received.connect(self.update_log_text)
        self.retrain_worker.finished.connect(self.on_retrain_finished)


        self.retrain_worker.finished.connect(self.retrain_thread.quit)
        self.retrain_worker.finished.connect(self.retrain_worker.deleteLater)
        self.retrain_thread.finished.connect(self.retrain_thread.deleteLater)

        self.retrain_thread.start()

    def on_retrain_finished(self, exitCode, stdout, stderr):
        self.unsetCursor()

        if self.current_run_id:
            self.retrain_button.setEnabled(True)

        self.log_text.appendPlainText("--- Retraining process finished. ---")
        if stdout:
            self.log_text.appendPlainText(stdout)
        if stderr:
            self.log_text.appendPlainText(f"ERROR: {stderr}")

        if exitCode == 0:
            QMessageBox.information(self, "Retraining Complete", f"Successfully retrained the model for run '{self.current_run_id}'.\nCheck the run directory for the final model and test report.")
        else:
            QMessageBox.critical(self, "Retraining Error", f"The retraining process failed. Check the log for details.")


    def get_help_texts(self):
        """Central dictionary for all help tooltips, covering every parameter."""
        return {



            "BASE_CSV_PATH": "<b>Path to your dataset.</b><br>This must be a CSV file containing time-series sensor data. For classification, it requires a 'Class' column with labels (e.g., 'Walking', 'Fall') and a 'Subject' column with unique participant IDs. Using a leave-one-participant-out data division is crucial for validating a model's real-world applicability on unseen individuals.",
            "RESULTS_DIR": "<b>Output Directory.</b><br>The main folder where all experiment result folders, logs, and final models will be saved.",
            "DATANAME_PREFIX": "<b>Prefix for run folders and log files.</b><br>A descriptive name for your experiment (e.g., 'FallDetection_IMU') that will be used to create a unique, timestamped folder for each run.",
            "FS": "<b>Sampling Frequency (Hz).</b><br>The number of sensor readings recorded per second. A frequency of 100 Hz is common for human activity recognition as it effectively captures the dynamic nature of movements like falls without being excessively noisy or computationally expensive.",




            "OPTIMIZATION_METRIC": """<b>The metric used to judge a model's 'fitness'.</b><br>
            This determines what the GA tries to maximize. The choice is critical for imbalanced datasets.<br><br>
            <ul>
            <li><b>Accuracy:</b> Good for balanced datasets, but misleading for rare events (e.g., a model can be 99% accurate by always predicting 'not a fall').</li>
            <li><b>F1-Score (Macro):</b> The harmonic mean of Precision and Recall, treating all classes equally. <b>Excellent default for imbalanced problems.</b></li>
            <li><b>Precision (Macro):</b> Focuses on minimizing False Positives. Choose this if the cost of a false alarm is very high.</li>
            <li><b>Recall (Macro):</b> Focuses on minimizing False Negatives. Choose this if the cost of missing a true event is very high (e.g., failing to detect a fall).</li>
            </ul>""",
            "MAX_MODEL_SIZE_KB": "<b>Memory Limit (KB) for Edge Deployment.</b><br>Filters out candidate models during the search if their estimated memory footprint (parameters * 4 bytes) exceeds this threshold (e.g., 512 KB). Exceeded models are skipped and assigned 0 fitness.",
            "OPTIMIZATION_TARGET_CLASS": "<b>Target Class Index for Optimization.</b><br>Leave completely blank to optimize for average (macro) performance across all classes. Enter a valid class index integer (e.g., 0, 1, or 2) to optimize the model specifically for that single class.",
            "POPULATION_SIZE": "<b>Number of unique models (architectures) in each generation.</b><br>This is a key parameter for the Neural Architecture Search (NAS). A larger population (e.g., 100-200) allows the algorithm to explore a more diverse set of solutions but will significantly increase the time it takes to complete each generation. For initial exploration, a smaller size like 50 is a good starting point.",
            "GENERATIONS": "<b>Total number of generations to run the evolution.</b><br>This defines how long the search process will run to discover and refine high-performing models. A value between 50 and 100 is typical, but depends on available computational resources.",
            "N_TRIALS_PER_EVALUATION": "<b>Number of times to train and evaluate each model.</b><br>Neural network training involves some randomness. Averaging the score over multiple trials (e.g., 3) provides a more stable and reliable fitness score, but it makes the search process much slower. A value of 1 is recommended for faster exploration.",
            "EPOCHS_PER_TRIAL": "<b>Definition:</b> One epoch is when the model processes all the batches in the training phase.<br><b>Purpose:</b> Ensures that the neural network learns from the entire training dataset in an iterative manner. For this dataset, 100 is effectively no upper limit.<br><b>Value:</b> 100<br><b>References:</b> Kim et al. (2025)",
            "FITNESS_VERBOSE_LEVEL": "<b>Keras training verbosity during fitness evaluation.</b><br>Controls how much information is printed during training. 0 = silent (recommended for clean logs), 1 = progress bar, 2 = one line per epoch.",
            "MAX_CHILDREN_PER_GENERATION_FACTOR": "<b>Determines the pool of new models created each generation.</b><br>This value multiplied by the Population Size equals the number of new 'child' models created through crossover and mutation. A value of 1.0 or 1.5 ensures a healthy influx of new genetic material.",
            "CROSSOVER_PROBABILITY": "<b>Chance that two 'parent' models will combine to create new 'child' models.</b><br>Crossover is the primary way the algorithm combines good traits from different successful models. High values (e.g., 0.7-0.9) encourage the exploitation of successful traits.",
            "MUTATION_PROBABILITY": "<b>Chance for a random change in a new child model's architecture or hyperparameters.</b><br>Mutation is crucial for exploration and preventing the search from getting stuck on a suboptimal solution. A moderate value (e.g., 0.2-0.5) is often effective for introducing novelty.",
            "PATIENCE_EARLY_STOPPING": "<b>Definition:</b> If the Cross-Entry loss does not decrease between a set number of epochs, training was terminated. The models is saved at the point of the last Cross-Entropy loss decrease.<br><b>Purpose:</b> Prevents overfitting and improves generalization to unseen data.<br><b>Value:</b> 10<br><b>References:</b> Lu et al. (2020)",
            "BATCH_SIZES_OPTIONS": "<b>Definition:</b> Number of windows that are processed together<br><b>Purpose:</b> Improves computational efficiency in the training phase.<br><b>Value:</b> 916<br><b>References:</b> (Avilés-Cruz et al., 2019) (Lin et al., 2020b) (Mekruksavanich et al., 2023) (Géron, 2022)",
            "DEV_RATIO": "<b>Proportion of training data for rapid evaluation.</b><br>This is a crucial performance parameter for large datasets. It specifies the fraction of the total training data that will be used to train each candidate model during the architecture search. For example, a value of 0.1 means each model is trained on only a random 10% of the training data, and the other 90% is ignored for that evaluation.",




            "DATA_CACHE_DIR": "<b>Folder to store preprocessed data files (.npz).</b><br>This significantly speeds up subsequent runs by saving the windowed data, avoiding the need to re-process the raw CSV file every time.",
            "WINDOW_SIZE_SECONDS_OPTIONS": "<b>List of possible window sizes (in seconds).</b><br>This is a critical hyperparameter that defines the temporal resolution of the input. The window must be long enough to capture the full event of interest (e.g., a fall). Providing a range (e.g., 1.0, 1.2, 2.0) allows the GA to find the optimal size for your specific dataset.",
            "OVERLAP_RATIO_OPTIONS": "<b>List of possible window overlap ratios.</b><br>A high overlap (e.g., 0.9 for 90%) creates a much larger and smoother training dataset by capturing transitions between states. This helps the model identify subtle shifts between activities. Common values are 0.5 (50%) or 0.75 (75%).",
            "INITIAL_NPERSEG_DIVISOR": "<b>Divisor for STFT segment length in 2D CNNs.</b><br>This affects the frequency resolution of the spectrograms. nperseg = (window_size * FS) / divisor. A smaller divisor (e.g., 2, 4) results in higher frequency resolution, which can be useful for distinguishing fine-grained movements.",




            "N_CONV_BLOCKS_1D": "<b>Number of available 1D Convolutional blocks.</b><br>1D CNNs are excellent for automatically extracting hierarchical features from time-series sensor data. The GA will decide whether to use each of these blocks, effectively searching for the optimal network depth.",
            "N_CONV_BLOCKS_2D": "<b>Number of available 2D Convolutional blocks.</b><br>These are used for frequency-domain data (STFT spectrograms) and can capture patterns that are not obvious in the time domain, offering a complementary view of the data.",
            "N_MLP_BLOCKS": "<b>Number of available Dense (MLP) blocks in the network head.</b><br>These are the final classification layers of the network that make a prediction based on the features extracted by the earlier layers. The GA will determine the optimal number and size of these layers.",
            "N_LSTM_BLOCKS": "<b>Number of available LSTM blocks.</b><br>Recurrent Neural Networks like GRU and LSTM are specifically designed to capture temporal dependencies and retain memory of past information in sequential data, making them powerful for time-series analysis.",

            "conv_block_bounds_filters": "<b>Definition:</b> Number of filters in a convolutional layer<br><b>Purpose:</b> Controls model depth and complexity. More filters increase complexity and extract additional features. Related to width of the search space.<br><b>Value:</b> 1~500<br><b>References:</b> (Hellmers et al., 2023) (Mekruksavanich et al., 2023) (Napieralski et al., 2022) (Lu et al., 2020) (Liberis et al., 2021)",
            "conv_block_bounds_kernel_size": "<b>Definition:</b> Size of the filters in a convolutional layer<br><b>Purpose:</b> Determines feature extraction's receptive field. Related to temporal resolution of search space.<br><b>Value:</b> 1 ~ 8<br><b>References:</b> (Hellmers et al., 2023) (Mekruksavanich et al., 2023) (Napieralski et al., 2022) (Lu et al., 2020) (Liberis et al., 2021)",
            "conv_block_bounds_activation": "<b>Definition:</b> Applied to the output of a neuron. Rectified Linear Unit function, hyperbolic tangent, and sigmoid activation functions.<br><b>Purpose:</b> Enables non-linear learning<br><b>Value:</b> ReLU, Tanh, Sigmoid<br><b>References:</b> (Avilés-Cruz et al., 2019) (Lin et al., 2020b) (Bangaru et al., 2021)",
            "conv_block_bounds_padding": "<b>Definition:</b> Number of zero value time steps added to each side of the input data. Applied to input data before convolution.<br><b>Purpose:</b> Preserves spatial dimensions and prevents information loss at the edges of windows to increase performance.<br><b>Value:</b> Yes, no<br><b>References:</b> Li et al. (2022)",
            "conv_block_bounds_strides": "<b>Definition:</b> Number of samples the filter omits during input convolution<br><b>Purpose:</b> Reduced memory utilization and increased inference computation<br><b>Value:</b> 1,2<br><b>References:</b> (Mekruksavanich et al., 2023) (Liberis et al., 2021)",
            "conv_block_bounds_use_bn": "<b>Allow the GA to add Batch Normalization.</b><br>Batch Normalization is a powerful technique that stabilizes and accelerates the training process, often leading to better performance. It is highly recommended to allow the GA to use it.",
            "conv_block_bounds_use_pool": "<b>Definition:</b> Down sampling operation to reduce spatial dimensions of an input data by returning the maximum or average of the arrays of input data.<br><b>Purpose:</b> Reduces computation and extracts features at different scales. Improves memory efficiency.<br><b>Value:</b> Pool length: 2, 4,8,16<br>Max or Average<br><b>References:</b> (Mekruksavanich et al., 2023) (Avilés-Cruz et al., 2019) (Lu et al., 2020)",
            "conv_block_bounds_pool_type": "<b>Definition:</b> Down sampling operation to reduce spatial dimensions of an input data by returning the maximum or average of the arrays of input data.<br><b>Purpose:</b> Reduces computation and extracts features at different scales. Improves memory efficiency.<br><b>Value:</b> Pool length: 2, 4,8,16<br>Max or Average<br><b>References:</b> (Mekruksavanich et al., 2023) (Avilés-Cruz et al., 2019) (Lu et al., 2020)",

            "post_conv_bounds_global_pooling": "<b>Allow Global Pooling to flatten feature maps.</b><br>This is an alternative to a simple Flatten layer that significantly reduces the number of parameters in the model, which helps prevent overfitting and reduces memory size.",
            "post_conv_bounds_use_dropout": "<b>Definition:</b> Temporarily ignoring neurons (excluding output neurons) during training for distribution of weighting.<br><b>Purpose:</b> -<br><b>Value:</b> P = 0.2~0.3 (GRU)<br>P = 0.4~0.5 (CNN)<br><b>References:</b> (Mekruksavanich et al., 2023) (Napieralski et al., 2022) (Li et al., 2022) (Géron, 2022)",
            "post_conv_bounds_dropout_rate": "<b>Definition:</b> Temporarily ignoring neurons (excluding output neurons) during training for distribution of weighting.<br><b>Purpose:</b> -<br><b>Value:</b> P = 0.2~0.3 (GRU)<br>P = 0.4~0.5 (CNN)<br><b>References:</b> (Mekruksavanich et al., 2023) (Napieralski et al., 2022) (Li et al., 2022) (Géron, 2022)",

            "mlp_block_bounds_units": "<b>Definition:</b> Connects neurons from the previous layer to the current layer.<br><b>Purpose:</b> More neurons increase model complexity and memory requirement<br><b>Value:</b> 3~1024<br><b>References:</b> (Lin et al., 2020b) (Hellmers et al., 2023) (Mekruksavanich et al., 2023) (Napieralski et al., 2022) (Li et al., 2022)",
            "mlp_block_bounds_activation": "<b>Definition:</b> Applied to the output of a neuron. Rectified Linear Unit function, hyperbolic tangent, and sigmoid activation functions.<br><b>Purpose:</b> Enables non-linear learning<br><b>Value:</b> ReLU, Tanh, Sigmoid<br><b>References:</b> (Avilés-Cruz et al., 2019) (Lin et al., 2020b) (Bangaru et al., 2021)",
            "mlp_block_bounds_use_dropout": "<b>Definition:</b> Temporarily ignoring neurons (excluding output neurons) during training for distribution of weighting.<br><b>Purpose:</b> -<br><b>Value:</b> P = 0.2~0.3 (GRU)<br>P = 0.4~0.5 (CNN)<br><b>References:</b> (Mekruksavanich et al., 2023) (Napieralski et al., 2022) (Li et al., 2022) (Géron, 2022)",
            "mlp_block_bounds_dropout_rate": "<b>Definition:</b> Temporarily ignoring neurons (excluding output neurons) during training for distribution of weighting.<br><b>Purpose:</b> -<br><b>Value:</b> P = 0.2~0.3 (GRU)<br>P = 0.4~0.5 (CNN)<br><b>References:</b> (Mekruksavanich et al., 2023) (Napieralski et al., 2022) (Li et al., 2022) (Géron, 2022)",

            "network_params_bounds_l1_reg": "<b>Definition:</b> Adds a penalty term to the Cross-Entropy loss function. Encouraging sparsity in the weights of the dense layers.<br><b>Purpose:</b> -<br><b>Value:</b> 10-5 ~ 10-3<br><b>References:</b> Kim (2020)",
            "network_params_bounds_learning_rate": "<b>Definition:</b> Starting magnitude for the optimization step of the stochastic gradient descent algorithm which influences convergence speed.<br><b>Purpose:</b> -<br><b>Value:</b> 0.000001~0.01<br><b>References:</b> (Avilés-Cruz et al., 2019) (Hellmers et al., 2023) (Lin et al., 2020b) (Choi et al., 2022) (Passos et al., 2022)",

            "lstm_block_bounds_units": "<b>Definition:</b> Dimensionality of the learned representation influences the model's ability to capture and learn patterns in sequential data<br><b>Purpose:</b> Determines the dimensionality of the output space<br><b>Value:</b> 30~256<br><b>References:</b> (Hellmers et al., 2023) (Lu et al., 2020)",
            "lstm_block_bounds_activation": "<b>Definition:</b> Applied to the output of a neuron. Rectified Linear Unit function, hyperbolic tangent, and sigmoid activation functions.<br><b>Purpose:</b> Enables non-linear learning<br><b>Value:</b> ReLU, Tanh, Sigmoid<br><b>References:</b> (Avilés-Cruz et al., 2019) (Lin et al., 2020b) (Bangaru et al., 2021)",
            "lstm_block_bounds_recurrent_dropout": "<b>Definition:</b> Temporarily ignoring neurons (excluding output neurons) during training for distribution of weighting.<br><b>Purpose:</b> -<br><b>Value:</b> P = 0.2~0.3 (GRU)<br>P = 0.4~0.5 (CNN)<br><b>References:</b> (Mekruksavanich et al., 2023) (Napieralski et al., 2022) (Li et al., 2022) (Géron, 2022)",
            "lstm_block_bounds_use_dropout": "<b>Definition:</b> Temporarily ignoring neurons (excluding output neurons) during training for distribution of weighting.<br><b>Purpose:</b> -<br><b>Value:</b> P = 0.2~0.3 (GRU)<br>P = 0.4~0.5 (CNN)<br><b>References:</b> (Mekruksavanich et al., 2023) (Napieralski et al., 2022) (Li et al., 2022) (Géron, 2022)",
            "lstm_block_bounds_dropout_rate": "<b>Definition:</b> Temporarily ignoring neurons (excluding output neurons) during training for distribution of weighting.<br><b>Purpose:</b> -<br><b>Value:</b> P = 0.2~0.3 (GRU)<br>P = 0.4~0.5 (CNN)<br><b>References:</b> (Mekruksavanich et al., 2023) (Napieralski et al., 2022) (Li et al., 2022) (Géron, 2022)",

            "OPTIMIZER": "<b>Definition:</b> Adaptive Moment Estimation (Adam) is an extension of stochastic gradient descent. It is selected due to its good convergence and speed quality<br><b>Purpose:</b> Tunes the parameters (weights and biases) of the neural network<br><b>Value:</b> Adam<br><b>References:</b> (Géron, 2022) (Passos et al., 2022) (Mekruksavanich et al., 2023)",
            "optimizer": "<b>Definition:</b> Adaptive Moment Estimation (Adam) is an extension of stochastic gradient descent. It is selected due to its good convergence and speed quality<br><b>Purpose:</b> Tunes the parameters (weights and biases) of the neural network<br><b>Value:</b> Adam<br><b>References:</b> (Géron, 2022) (Passos et al., 2022) (Mekruksavanich et al., 2023)",




            "GAMMA_OPTIONS": "<b>List of possible gamma values for Focal Loss.</b><br>Focal Loss is an advanced technique for handling extreme class imbalance. It intelligently focuses training on hard-to-classify examples (like the rare 'Fall' class). A gamma value greater than 0 reduces the loss for well-classified examples, forcing the model to pay more attention to its mistakes.",
            "CLASS_WEIGHT_MULTIPLIER_OPTIONS": "<b>List of multipliers for class weights.</b><br>This is a direct and effective method to handle class imbalance. It assigns a higher weight to the minority class (e.g., 'Fall') in the loss function. This means that misclassifying a fall is penalized much more heavily than misclassifying a normal activity, forcing the model to learn the rare but critical events.",
            "TRAINING_TIMEOUT_SECONDS": "<b>Maximum time (in seconds) for a single fitness evaluation.</b><br>This acts as a safeguard, preventing a single, poorly designed or slow-to-train model from stalling the entire multi-hour genetic algorithm search process.",
        }
    def resume_main_app(self):
        """Allows the user to select a previous run directory and resume the GA."""
        if self.ga_thread and self.ga_thread.isRunning():
            QMessageBox.warning(self, "Process Running", "A process is already running.")
            return


        resume_dir = QFileDialog.getExistingDirectory(self, "Select Previous Run Directory", "results/")

        if not resume_dir:
            return


        checkpoint_path = os.path.join(resume_dir, "ga_checkpoint.pkl")
        config_path = os.path.join(resume_dir, "config.json")

        if not os.path.exists(checkpoint_path) or not os.path.exists(config_path):
            QMessageBox.critical(self, "Error", f"Could not find 'ga_checkpoint.pkl' and/or 'config.json' in the selected directory:\n{resume_dir}")
            return

        self.log_text.clear()
        self.log_text.appendPlainText(f"--- Resuming GA from: {resume_dir} ---\n")


        self.run_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.current_run_id = os.path.basename(resume_dir)

        self.ga_thread = QThread()

        run_args = ['--config', config_path, '--resume_dir', resume_dir]
        self.ga_worker = SubprocessWorker(args=run_args)
        self.ga_worker.moveToThread(self.ga_thread)


        self.ga_worker.generation_update.connect(self.on_generation_update)
        self.ga_worker.fitness_update.connect(self.on_fitness_update)
        self.ga_worker.best_individual_update.connect(self.on_best_individual_update)
        self.stop_ga_process_signal.connect(self.ga_worker.stop)
        self.ga_thread.started.connect(self.ga_worker.run)
        self.ga_worker.finished.connect(self.on_ga_finished)
        self.ga_worker.output.connect(self.update_log_text)

        self.ga_thread.start()
        self.start_plotting_worker()
        self.start_analysis_context_watcher()
        self.on_analysis_context_updated()


    def reset_monitoring_ui(self):
        """Resets all monitoring widgets to their initial state."""
        self.ga_progress_bar.setValue(0)
        self.ga_progress_bar.setMaximum(100)
        self.generation_label.setText("N/A")
        self.initial_fitness_label.setText("N/A")
        self.best_fitness_label.setText("<b style='font-size: 16px; color: #757575;'>N/A</b>")
        self.best_individual_text.clear()


    def on_generation_update(self, current, total):
        self.ga_progress_bar.setMaximum(total)
        self.ga_progress_bar.setValue(current)
        self.generation_label.setText(f"{current} / {total}")

    def on_fitness_update(self, type, value):
        if type == 'initial':
            self.initial_fitness_label.setText(value)
            self.best_fitness_label.setText(f"<b style='font-size: 16px; color: #388e3c;'>{value}</b>")
        elif type == 'current':
            self.best_fitness_label.setText(f"<b style='font-size: 16px; color: #388e3c;'>{value}</b>")

    def on_best_individual_update(self, text):
        self.best_individual_text.appendPlainText(text)







    def create_monitoring_tab(self, parent_notebook):
        """Creates the Live Monitoring dashboard with the new tab structure."""
        monitor_tab = QWidget()
        main_layout = QVBoxLayout(monitor_tab)


        progress_group = QGroupBox("Overall Progress")
        progress_layout = QFormLayout(progress_group)
        overall_progress_container = QHBoxLayout()
        self.generation_label = QLabel("N/A")
        self.ga_progress_bar = QProgressBar()
        self.ga_progress_bar.setFormat("%p%")
        overall_progress_container.addWidget(self.generation_label)
        overall_progress_container.addWidget(self.ga_progress_bar)
        self.individual_progress_bar = QProgressBar()
        self.individual_progress_bar.setFormat("Evaluating Individual %v / %m")
        progress_layout.addRow("Generation:", overall_progress_container)
        progress_layout.addRow("Current Generation Progress:", self.individual_progress_bar)
        main_layout.addWidget(progress_group)


        kpi_group = QGroupBox("Key Performance Indicators")
        kpi_layout = QGridLayout(kpi_group)
        self.best_fitness_label = QLabel("<b style='font-size: 22px; color: #2ecc71;'>N/A</b>")
        self.initial_fitness_label = QLabel("N/A")
        self.improvement_label = QLabel("N/A")
        kpi_layout.addWidget(QLabel("Initial Best Fitness:"), 0, 0)
        kpi_layout.addWidget(self.initial_fitness_label, 0, 1)
        kpi_layout.addWidget(QLabel("Improvement:"), 0, 2)
        kpi_layout.addWidget(self.improvement_label, 0, 3)
        kpi_layout.addWidget(QLabel("Current Best Fitness:"), 1, 0, 1, 4)
        kpi_layout.addWidget(self.best_fitness_label, 2, 0, 1, 4, Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(kpi_group)


        deep_dive_group = QGroupBox("Best Individual Deep Dive")
        deep_dive_layout = QVBoxLayout(deep_dive_group)
        self.best_model_tabs = QTabWidget()


        metrics_tab = QWidget()
        metrics_layout = QVBoxLayout(metrics_tab)
        metrics_layout.addWidget(QLabel("<b>Validation Classification Report</b>"))
        self.classification_report_display = QPlainTextEdit()
        self.classification_report_display.setReadOnly(True)
        self.classification_report_display.setFont(QFont("Consolas", 10))
        metrics_layout.addWidget(self.classification_report_display)
        self.best_model_tabs.addTab(metrics_tab, "Performance Metrics")


        cm_tab = QWidget()
        cm_layout = QVBoxLayout(cm_tab)
        self.cm_plotter = ConfusionMatrixPlotter()
        cm_layout.addWidget(self.cm_plotter)
        self.best_model_tabs.addTab(cm_tab, "Confusion Matrix")


        summary_tab = QWidget()
        summary_layout = QVBoxLayout(summary_tab)
        self.model_summary_display = QPlainTextEdit()
        self.model_summary_display.setReadOnly(True)
        self.model_summary_display.setFont(QFont("Consolas", 9))
        summary_layout.addWidget(self.model_summary_display)
        self.best_model_tabs.addTab(summary_tab, "Architecture Summary")


        params_tab = QWidget()
        params_layout = QVBoxLayout(params_tab)
        self.best_individual_text = QPlainTextEdit()
        self.best_individual_text.setReadOnly(True)
        params_layout.addWidget(self.best_individual_text)
        self.best_model_tabs.addTab(params_tab, "Decoded Hyperparameters")

        deep_dive_layout.addWidget(self.best_model_tabs)
        main_layout.addWidget(deep_dive_group)

        parent_notebook.addTab(monitor_tab, "Live Monitoring")

    def create_config_tab(self):
        """Creates the main configuration tab on the left pane."""
        config_tab_widget = QWidget()
        config_layout = QVBoxLayout(config_tab_widget)

        self.notebook = QTabWidget()
        config_layout.addWidget(self.notebook)


        button_layout = QHBoxLayout()
        self.run_button = QPushButton("🚀 Save Config and Run New")
        self.run_button.clicked.connect(self.save_config_and_run)

        self.resume_button = QPushButton("▶️ Resume Previous Run")
        self.resume_button.setStyleSheet("background-color: #a8d8f7;")
        self.resume_button.clicked.connect(self.resume_main_app)


        self.load_button = QPushButton("📂 Load Run for Analysis")
        self.load_button.setStyleSheet("background-color: #d8f7a8;")
        self.load_button.clicked.connect(self.load_run_for_analysis)


        self.stop_button = QPushButton("⏹️ Stop Process")
        self.stop_button.clicked.connect(self.stop_main_app)
        self.stop_button.setEnabled(False)
        self.stop_button.setStyleSheet("background-color: #f7a8a8;")

        button_layout.addWidget(self.run_button)
        button_layout.addWidget(self.resume_button)
        button_layout.addWidget(self.load_button)
        button_layout.addWidget(self.stop_button)
        config_layout.addLayout(button_layout)

        self.left_notebook.addTab(config_tab_widget, "Configuration")

    def create_input_data_tab(self):
        """Creates the tab for displaying CSV data and info."""
        data_tab_widget = QWidget()
        data_layout = QVBoxLayout(data_tab_widget)

        data_layout.addWidget(QLabel("Loaded CSV Data (First 100 Rows)"))


        self.data_preview_table = QTableView()
        data_layout.addWidget(self.data_preview_table)

        data_layout.addWidget(QLabel("Dataset Information"))


        self.dataset_info_text = QPlainTextEdit()
        self.dataset_info_text.setReadOnly(True)
        self.dataset_info_text.setFixedHeight(150)
        data_layout.addWidget(self.dataset_info_text)


        self.left_notebook.addTab(data_tab_widget, "Input Data")



    def _update_network_tab_visibility(self):
        """Shows/hides network groups and fields based on GA stream checkboxes."""

        show_1d_cnn = self.stream_1d_cnn_cb.isChecked()
        show_2d_cnn = self.stream_2d_cnn_cb.isChecked()
        show_lstm = self.stream_lstm_cb.isChecked()


        show_any_cnn = show_1d_cnn or show_2d_cnn



        if hasattr(self, 'basic_params_layout'):
            self.basic_params_layout.setRowVisible(0, show_1d_cnn)
            self.basic_params_layout.setRowVisible(1, show_2d_cnn)
            self.basic_params_layout.setRowVisible(2, show_lstm)


        if hasattr(self, 'conv_bounds_group'):
            self.conv_bounds_group.setVisible(show_any_cnn)


        if hasattr(self, 'lstm_bounds_group'):
            self.lstm_bounds_group.setVisible(show_lstm)
    def create_network_tab(self):
        """Creates the new, user-friendly Network Structure tab with rich widgets."""
        tab = QWidget()
        main_layout = QVBoxLayout(tab)
        self.notebook.addTab(tab, "Network Structure")

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        main_layout.addWidget(scroll_area)

        scroll_content = QWidget()
        scroll_area.setWidget(scroll_content)
        layout = QVBoxLayout(scroll_content)


        basic_params_group = QGroupBox("Block Counts")






        self.basic_params_layout = QFormLayout(basic_params_group)
        self._create_widget_for_key(self.basic_params_layout, "network_structure", "N_CONV_BLOCKS_1D")
        self._create_widget_for_key(self.basic_params_layout, "network_structure", "N_CONV_BLOCKS_2D")
        self._create_widget_for_key(self.basic_params_layout, "network_structure", "N_LSTM_BLOCKS")

        self._create_widget_for_key(self.basic_params_layout, "network_structure", "N_MLP_BLOCKS")
        layout.addWidget(basic_params_group)


        self._create_bounds_group(layout, "Convolutional Block Bounds", "network_structure", "conv_block_bounds")
        self._create_bounds_group(layout, "Pre-MLP Bounds", "network_structure", "post_conv_bounds")
        self._create_bounds_group(layout, "LSTM Block Bounds", "network_structure", "lstm_block_bounds")
        self._create_bounds_group(layout, "MLP Block Bounds", "network_structure", "mlp_block_bounds")
        self._create_bounds_group(layout, "Network-Wide Parameter Bounds", "network_structure", "network_params_bounds")

        layout.addStretch()





    #







    def _create_bounds_group(self, parent_layout, group_title, section_name, bounds_dict_name):
        """Helper to create a styled QGroupBox for a set of parameter bounds."""
        group = QGroupBox(group_title)

        if "Convolutional Block Bounds" in group_title:
            self.conv_bounds_group = group
        elif "LSTM Block Bounds" in group_title:
            self.lstm_bounds_group = group


        layout = QFormLayout(group)

        bounds_dict = self.config_data.get(section_name, {}).get(bounds_dict_name, {})

        for key in bounds_dict.keys():
            self._create_widget_for_key(layout, section_name, key, bounds_dict_name)

        parent_layout.addWidget(group)

    def _create_widget_for_key(self, parent_layout, section_name, key, bounds_dict_name=None):
        """
        Creates the most appropriate widget AND a beautiful help icon for a given config key.
        """
        if key == "is_active":
            return

        label_text = key.replace('_', ' ').title()
        unique_key = f"{bounds_dict_name}_{key}" if bounds_dict_name else key

        if bounds_dict_name:
            value = self.config_data.get(section_name, {}).get(bounds_dict_name, {}).get(key)
        else:
            value = self.config_data.get(section_name, {}).get(key)

        widget_container = None
        help_texts = self.get_help_texts()
        help_text = help_texts.get(unique_key, help_texts.get(key))

        # 1. OPTIMIZATION_METRIC: Radio Button Grid
        if key == "OPTIMIZATION_METRIC":
            container = QWidget()
            layout = QGridLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)

            rb_accuracy = QRadioButton("Accuracy")
            rb_f1 = QRadioButton("F1-Score (Macro)")
            rb_precision = QRadioButton("Precision (Macro)")
            rb_recall = QRadioButton("Recall (Macro)")

            # Per-class options
            rb_f1_pc = QRadioButton("F1-Score (Per-Class)")
            rb_precision_pc = QRadioButton("Precision (Per-Class)")
            rb_recall_pc = QRadioButton("Recall (Per-Class)")

            button_group = QButtonGroup(container)
            button_group.addButton(rb_accuracy)
            button_group.addButton(rb_f1)
            button_group.addButton(rb_precision)
            button_group.addButton(rb_recall)
            button_group.addButton(rb_f1_pc)
            button_group.addButton(rb_precision_pc)
            button_group.addButton(rb_recall_pc)

            layout.addWidget(rb_accuracy, 0, 0)
            layout.addWidget(rb_f1, 0, 1)
            layout.addWidget(rb_precision, 0, 2)
            layout.addWidget(rb_recall, 0, 3)
            layout.addWidget(rb_f1_pc, 1, 0)
            layout.addWidget(rb_precision_pc, 1, 1)
            layout.addWidget(rb_recall_pc, 1, 2)

            widget_container = container
            self.vars[unique_key] = ((rb_accuracy, rb_f1, rb_precision, rb_recall, rb_f1_pc, rb_precision_pc, rb_recall_pc), section_name)

        # 2. OPTIMIZATION_TARGET_CLASS: QComboBox dropdown
        elif key == "OPTIMIZATION_TARGET_CLASS":
            combo = QComboBox()
            combo.addItem("Macro Average (All Classes)", None)

            if value is not None:
                combo.addItem(str(value), str(value))
                combo.setCurrentIndex(1)
            else:
                combo.setCurrentIndex(0)

            widget_container = combo
            self.vars[unique_key] = (combo, section_name)

        # 3. OPTIONS: EditableListWidget (Must evaluate before generic list checks!)
        elif key.endswith("_OPTIONS"):
            item_type = str
            if value and isinstance(value[0], int):
                item_type = int
            elif value and isinstance(value[0], float):
                item_type = float

            list_widget = EditableListWidget(initial_items=value, item_type=item_type)
            widget_container = list_widget
            self.vars[unique_key] = (list_widget, section_name)

        # 4. Activation Map Checkboxes
        elif key == "activation":
            container = QWidget()
            layout = QHBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)
            all_activations = self.config_data.get("mappings", {}).get("ACTIVATION_MAP", [])
            checkboxes = []
            for act_name in all_activations:
                checkbox = QCheckBox(act_name)
                min_idx, max_idx = value
                current_idx = all_activations.index(act_name)
                if min_idx <= current_idx <= max_idx:
                    checkbox.setChecked(True)
                layout.addWidget(checkbox)
                checkboxes.append(checkbox)
            widget_container = container
            self.vars[unique_key] = (checkboxes, section_name)

        # 5. Padding Options
        elif key == "padding":
            container = QHBoxLayout()
            rb_valid = QRadioButton("Valid Only")
            rb_same = QRadioButton("Same Only")
            rb_both = QRadioButton("Both")

            button_group = QButtonGroup(container)
            button_group.addButton(rb_valid)
            button_group.addButton(rb_same)
            button_group.addButton(rb_both)

            if value == [0, 0]: rb_valid.setChecked(True)
            elif value == [1, 1]: rb_same.setChecked(True)
            else: rb_both.setChecked(True)

            container.addWidget(rb_valid)
            container.addWidget(rb_same)
            container.addWidget(rb_both)
            widget_container = container
            self.vars[unique_key] = ((rb_valid, rb_same, rb_both), section_name)

        # 6. Pooling Type Options
        elif key == "pool_type":
            container = QHBoxLayout()
            rb_max = QRadioButton("Max Only")
            rb_avg = QRadioButton("Average Only")
            rb_both = QRadioButton("Both")

            button_group = QButtonGroup(container)
            button_group.addButton(rb_max)
            button_group.addButton(rb_avg)
            button_group.addButton(rb_both)

            if value == [0, 0]: rb_max.setChecked(True)
            elif value == [1, 1]: rb_avg.setChecked(True)
            else: rb_both.setChecked(True)

            container.addWidget(rb_max)
            container.addWidget(rb_avg)
            container.addWidget(rb_both)
            widget_container = container
            self.vars[unique_key] = ((rb_max, rb_avg, rb_both), section_name)

        # 7. Boolean-like Lists [0, 1]
        elif key not in ['pool_type', 'padding'] and isinstance(value, list) and value == [0, 1]:
            container = QHBoxLayout()
            rb_yes = QRadioButton("Yes")
            rb_no = QRadioButton("No")

            if value == [0, 1]:
                rb_yes.setChecked(True)
            else:
                rb_no.setChecked(True)

            button_group = QButtonGroup(container)
            button_group.addButton(rb_yes)
            button_group.addButton(rb_no)

            container.addWidget(rb_yes)
            container.addWidget(rb_no)
            widget_container = container
            self.vars[unique_key] = ((rb_yes, rb_no), section_name)

        # 8. Integer Range lists (e.g. [16, 128])
        elif isinstance(value, list) and all(isinstance(i, int) for i in value):
            container = QHBoxLayout()
            min_box = QSpinBox()
            min_box.setRange(0, 2048)
            min_box.setValue(value[0])
            max_box = QSpinBox()
            max_box.setRange(0, 2048)
            max_box.setValue(value[1])
            container.addWidget(QLabel("Min:"))
            container.addWidget(min_box)
            container.addWidget(QLabel("Max:"))
            container.addWidget(max_box)
            widget_container = container
            self.vars[unique_key] = ((min_box, max_box), section_name)

        # 9. Float Range lists (e.g. [0.0001, 0.01])
        elif isinstance(value, list) and any(isinstance(i, float) for i in value):
            container = QHBoxLayout()
            min_box = QDoubleSpinBox()
            min_box.setRange(0.0, 1.0)
            min_box.setDecimals(5)
            min_box.setSingleStep(0.01)
            min_box.setValue(value[0])
            max_box = QDoubleSpinBox()
            max_box.setRange(0.0, 10.0)
            max_box.setDecimals(5)
            max_box.setSingleStep(0.01)
            max_box.setValue(value[1])
            container.addWidget(QLabel("Min:"))
            container.addWidget(min_box)
            container.addWidget(QLabel("Max:"))
            container.addWidget(max_box)
            widget_container = container
            self.vars[unique_key] = ((min_box, max_box), section_name)

        # 10. Standalone Integers
        elif isinstance(value, int):
            spin_box = QSpinBox()
            spin_box.setRange(0, 100000)
            spin_box.setValue(value)
            widget_container = spin_box
            self.vars[unique_key] = (widget_container, section_name)

        # 11. Standalone Strings or Fallbacks
        if widget_container is None:
            value_str = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
            widget_container = QLineEdit(value_str)
            self.vars[unique_key] = (widget_container, section_name)

        # Lay out container
        final_layout = QHBoxLayout()
        if isinstance(widget_container, QLayout):
            final_layout.addLayout(widget_container)
        else:
            final_layout.addWidget(widget_container)

        if not isinstance(widget_container, EditableListWidget):
            final_layout.addStretch()

        if help_text:
            help_label = QLabel("❓")
            help_label.setStyleSheet("background-color: #ddd; border-radius: 8px; padding: 2px; font-weight: bold;")
            help_label.setFixedSize(16, 16)
            help_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            help_label.setToolTip(help_text)
            final_layout.addWidget(help_label)

        parent_layout.addRow(label_text, final_layout)


    def stop_main_app(self):
        """Stops the currently running main_app.py process by emitting a signal."""
        if self.ga_worker:
            self.log_text.appendPlainText("\n--- Sending stop signal to GA process... ---")
            self.stop_ga_process_signal.emit()
        else:
            self.log_text.appendPlainText("\n--- No process is currently running. ---")



    def _get_default_config_structure(self):
        """
        Returns a hardcoded, complete, and valid default configuration structure.
        This is the "golden template" for the application.
        """
        return {
            "general": {
                "BASE_CSV_PATH": "",
                "RESULTS_DIR": "results",
                "DATANAME_PREFIX": "har_ga_run",
                "FS": 100,
                "TRAIN_SUBJECTS": [],
                "VALID_SUBJECTS": [],
                "TEST_SUBJECTS": []
            },
            "data_preprocessing": {
                "DATA_CACHE_DIR": "data_cache",
                "WINDOW_SIZE_SECONDS_OPTIONS": [1.0, 2.0, 3.0, 4.0, 5.0, 10.0],
                "OVERLAP_RATIO_OPTIONS": [0.25, 0.5, 0.75],
                "INITIAL_NPERSEG_DIVISOR": 10
            },

            "mappings": {
                "ACTIVATION_MAP": ["relu", "tanh", "sigmoid", "elu", "selu"],
                "PADDING_MAP": {"0": "valid", "1": "same"}
            },
            "network_structure": {
                "N_CONV_BLOCKS_1D": 3,
                "N_CONV_BLOCKS_2D": 3,
                "N_LSTM_BLOCKS": 3,
                "N_MLP_BLOCKS": 3,
                "conv_block_bounds": {
                    "is_active":   [0, 1],
                    "filters":     [16, 128],
                    "kernel_size": [3, 15],
                    "activation":  [0, 4],
                    "padding":     [0, 1],
                    "strides":     [1, 2],
                    "use_bn":      [0, 1],
                    "use_pool":    [0, 1],
                    "pool_type":   [0, 1]
                },
                "post_conv_bounds": {
                    "global_pooling": [0, 1],
                    "use_dropout":    [0, 1],
                    "dropout_rate":   [0.1, 0.5]
                },
                "lstm_block_bounds": {
                    "is_active":         [0, 1],
                    "units":             [32, 256],
                    "activation":        [0, 4],
                    "recurrent_dropout": [0.0, 0.5],
                    "use_bn":            [0, 1],
                    "use_dropout":       [0, 1],
                    "dropout_rate":      [0.1, 0.5]
                },
                "mlp_block_bounds": {
                    "is_active":    [0, 1],
                    "use_bn":       [0, 1],
                    "use_dense":    [0, 1],
                    "units":        [32, 512],
                    "activation":   [0, 4],
                    "use_dropout":  [0, 1],
                    "dropout_rate": [0.1, 0.5]
                },
                "network_params_bounds": {
                    "l1_reg":          [0.00001, 0.001],
                    "learning_rate":   [0.0001, 0.01]
                }
            },
            "ga": {
                "ACTIVE_STREAMS": {
                    "cnn_1d": True,
                    "cnn_2d": True,
                    "lstm": True
                },
                "OPTIMIZATION_METRIC": "f1_macro",
                "OPTIMIZATION_TARGET_CLASS": None,  # <--- ADD THIS
                "MAX_MODEL_SIZE_KB": 512,           # <--- ADD THIS
                "POPULATION_SIZE": 50,
                "GENERATIONS": 50,
                "N_TRIALS_PER_EVALUATION": 1,
                "EPOCHS_PER_TRIAL": 25,
                "FITNESS_VERBOSE_LEVEL": 0,
                "MAX_CHILDREN_PER_GENERATION_FACTOR": 1.0,
                "CROSSOVER_PROBABILITY": 0.8,
                "MUTATION_PROBABILITY": 0.2,
                "PATIENCE_EARLY_STOPPING": 5,
                "BATCH_SIZES_OPTIONS": [128, 256, 512, 1024, 2048, 4096],
                "DEV_RATIO": 0.1
            },
            "loss_function": {
                "GAMMA_OPTIONS": [0.0, 0.5, 1.0, 2.0, 5.0],
                "CLASS_WEIGHT_MULTIPLIER_OPTIONS": [0.5, 1.0, 1.5, 2.0, 5.0, 10.0]
            },

            "training": {
                "TRAINING_TIMEOUT_SECONDS": 600
            },
            "derived_ga_params": {}
        }

    def _merge_dicts(self, default, user):
        """Recursively merges user dict into default dict."""
        if not isinstance(default, dict) or not isinstance(user, dict):
            return user
        for k, v in user.items():
            if k in default and isinstance(default[k], dict) and isinstance(v, dict):
                default[k] = self._merge_dicts(default[k], v)
            else:
                default[k] = v
        return default

    def browse_config_file(self, entry_widget):
        """Allows user to select a JSON config file."""
        filename, _ = QFileDialog.getOpenFileName(self, "Select Configuration File", "", "JSON Files (*.json);;All Files (*)")
        if filename:
            entry_widget.setText(filename)


            self.config_path = filename
            self.config_data = self.load_config()
            self.refresh_all_gui_fields()
            self.subject_selection_frame.load_subjects()
            QMessageBox.information(self, "Config File Loaded", f"Loaded settings from: {filename}")


    def refresh_all_gui_fields(self):
        """
        Refreshes all GUI input fields based on the currently loaded config_data.
        This version is updated to handle all new rich widget types.
        """
        for key, (widget, section_name) in self.vars.items():
            original_key = key
            bounds_dict_name = None
            value = None
            for name in ["conv_block_bounds", "post_conv_bounds", "mlp_block_bounds", "network_params_bounds"]:
                if key.startswith(name + "_"):
                    bounds_dict_name = name
                    original_key = key.replace(name + "_", "", 1)
                    break

            if bounds_dict_name:
                value = self.config_data.get(section_name, {}).get(bounds_dict_name, {}).get(original_key)
            else:
                value = self.config_data.get(section_name, {}).get(original_key)

            # Modified check: Allow OPTIMIZATION_TARGET_CLASS to skip the None check safely
            if value is None and key != "OPTIMIZATION_TARGET_CLASS":
                print(f"Warning: Could not find config value for key '{key}'. Skipping refresh for this widget.")
                continue

            if isinstance(widget, list) and all(isinstance(w, QCheckBox) for w in widget):
                min_idx, max_idx = value
                for i, checkbox in enumerate(widget):
                    checkbox.setChecked(min_idx <= i <= max_idx)
            elif isinstance(widget, EditableListWidget):
                widget.set_items(value)

            elif isinstance(widget, tuple):
                if key == "OPTIMIZATION_METRIC":
                    # Unpack all 7 macro + per-class option buttons
                    rb_accuracy, rb_f1, rb_precision, rb_recall, rb_f1_pc, rb_precision_pc, rb_recall_pc = widget
                    if value == "accuracy": rb_accuracy.setChecked(True)
                    elif value == "f1_macro": rb_f1.setChecked(True)
                    elif value == "precision_macro": rb_precision.setChecked(True)
                    elif value == "recall_macro": rb_recall.setChecked(True)
                    elif value == "f1": rb_f1_pc.setChecked(True)
                    elif value == "precision": rb_precision_pc.setChecked(True)
                    elif value == "recall": rb_recall_pc.setChecked(True)
                    else: rb_f1.setChecked(True)

                elif all(isinstance(w, QSpinBox) for w in widget):
                    widget[0].setValue(value[0])
                    widget[1].setValue(value[1])

                elif all(isinstance(w, QDoubleSpinBox) for w in widget):
                    widget[0].setValue(value[0])
                    widget[1].setValue(value[1])

                elif len(widget) == 2 and all(isinstance(w, QRadioButton) for w in widget):
                    if value == [0, 1]:
                        widget[0].setChecked(True)
                    else:
                        widget[1].setChecked(True)

                elif len(widget) == 3 and all(isinstance(w, QRadioButton) for w in widget):
                    if value == [0, 0]:
                        widget[0].setChecked(True)
                    elif value == [1, 1]:
                        widget[1].setChecked(True)
                    else:
                        widget[2].setChecked(True)

            elif isinstance(widget, QSpinBox):
                widget.setValue(value)

            # --- ADDED: Load target class into dynamic dropdown ---
            elif isinstance(widget, QComboBox):
                if key == "OPTIMIZATION_TARGET_CLASS":
                    widget.blockSignals(True)
                    if value is not None:
                        idx = widget.findText(str(value))
                        if idx == -1:
                            widget.addItem(str(value), str(value))
                            idx = widget.findText(str(value))
                        widget.setCurrentIndex(idx)
                    else:
                        widget.setCurrentIndex(0)
                    widget.blockSignals(False)

            elif isinstance(widget, QLineEdit):
                value_str = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
                widget.setText(value_str)

        active_streams = self.config_data.get('ga', {}).get('ACTIVE_STREAMS', {})
        self.stream_1d_cnn_cb.setChecked(active_streams.get("cnn_1d", False))
        self.stream_2d_cnn_cb.setChecked(active_streams.get("cnn_2d", False))
        self.stream_lstm_cb.setChecked(active_streams.get("lstm", False))

        self.subject_selection_frame.load_subjects()
        self.config_file_path_entry.setText(self.config_path)
        self.update_kernel_size_constraints()

    def load_config(self):
        """
        Loads and parses the JSON file specified by self.config_path.
        This method assumes the file has already been checked for existence by the caller.
        """

        complete_config = self._get_default_config_structure()



        with open(self.config_path, 'r') as f:
            user_config = json.load(f)


        complete_config = self._merge_dicts(complete_config, user_config)

        return complete_config

    def create_tabs(self):
        self.create_run_history_tab()
        self.create_general_tab()
        self.create_ga_tab()
        self.create_preprocessing_tab()
        self.create_network_tab()
        self.create_loss_tab()




    def create_run_history_tab(self):
        history_tab = QWidget()
        layout = QVBoxLayout(history_tab)

        self.history_list = QListWidget()
        layout.addWidget(self.history_list)

        btn_layout = QHBoxLayout()
        refresh_btn = QPushButton("Refresh History")
        load_btn = QPushButton("Load Selected for Analysis")

        btn_layout.addWidget(refresh_btn)
        btn_layout.addWidget(load_btn)
        layout.addLayout(btn_layout)

        refresh_btn.clicked.connect(self.refresh_run_history)
        load_btn.clicked.connect(self.load_selected_run)

        self.left_notebook.addTab(history_tab, "Run History")

    def refresh_run_history(self):
        self.history_list.clear()
        results_dir = self.vars['RESULTS_DIR'][0].text()
        if not os.path.isdir(results_dir):
            return

        run_folders = [d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d))]
        self.history_list.addItems(sorted(run_folders, reverse=True))

    def load_selected_run(self):
        selected_items = self.history_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "No Selection", "Please select a run from the list.")
            return

        run_id = selected_items[0].text()
        results_dir = self.vars['RESULTS_DIR'][0].text()
        analysis_dir = os.path.join(results_dir, run_id)


        self.load_run_for_analysis(analysis_dir)

    def create_plots_tab(self, parent_notebook):
        self.plots_tab = QWidget()
        main_layout = QVBoxLayout(self.plots_tab)
        parent_notebook.addTab(self.plots_tab, "Live Plots")

        refresh_button = QPushButton("Refresh Plots")
        refresh_button.clicked.connect(self.update_plots_display)
        main_layout.addWidget(refresh_button)
        
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        main_layout.addWidget(scroll_area)
        
        scroll_content = QWidget()
        scroll_area.setWidget(scroll_content)
        
        self.plots_grid_layout = QGridLayout(scroll_content)
        self.plots_grid_layout.setSpacing(10)


        
    def update_plots_display(self, run_id_from_signal=None):
        """
        Triggers a non-blocking background task to regenerate plots using plot.py.
        Now asks for confirmation if plots already exist.
        """
        run_id = run_id_from_signal if run_id_from_signal else self.current_run_id
        if not run_id:
            if not run_id_from_signal:
                 QMessageBox.information(self, "Info", "Run a process first to generate plots.")
            return













        if self.plot_runner_thread and self.plot_runner_thread.isRunning():
            self.log_text.appendPlainText("\n--- Plot refresh already in progress. Skipping. ---")
            return

        self.log_text.appendPlainText("\n--- Refreshing plots in background... ---")
        self.setCursor(Qt.CursorShape.WaitCursor)

        self.plot_runner_thread = QThread()
        self.plot_runner_worker = ScriptRunnerWorker('plot.py', [run_id])
        self.plot_runner_worker.moveToThread(self.plot_runner_thread)

        self.plot_runner_thread.started.connect(self.plot_runner_worker.run)
        self.plot_runner_worker.finished.connect(self.on_plot_generation_finished)

        self.plot_runner_worker.finished.connect(self.plot_runner_thread.quit)
        self.plot_runner_worker.finished.connect(self.plot_runner_worker.deleteLater)
        self.plot_runner_thread.finished.connect(self.plot_runner_thread.deleteLater)

        self.plot_runner_thread.start()

    def on_plot_generation_finished(self, exitCode, stdout, stderr):
        self.unsetCursor()
        self.log_text.appendPlainText("--- Plot refresh finished. ---")
        if stdout:
            self.log_text.appendPlainText(stdout)

        if exitCode != 0:
            error_message = f"Failed to regenerate plots. Error:\n{stderr or stdout}"
            QMessageBox.critical(self, "Plotting Error", error_message)
            self.log_text.appendPlainText(error_message)
        else:

            figures_dir = os.path.join("results", self.current_run_id, "figures")
            if not os.path.exists(figures_dir):
                return

            while self.plots_grid_layout.count():
                item = self.plots_grid_layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()

            image_files = sorted(glob.glob(os.path.join(figures_dir, "*.png")))
            num_cols = 3
            row, col = 0, 0

            for i, image_path in enumerate(image_files):
                pixmap = QPixmap(image_path)
                plot_widget = QWidget()
                plot_layout = QVBoxLayout(plot_widget)
                plot_layout.setContentsMargins(0, 0, 0, 0)
                title_label = QLabel(os.path.basename(image_path).replace('.png', '').replace('_', ' '))
                title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                image_label = QLabel()
                image_label.setPixmap(pixmap.scaledToWidth(350, Qt.TransformationMode.SmoothTransformation))
                image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                plot_layout.addWidget(title_label)
                plot_layout.addWidget(image_label)
                self.plots_grid_layout.addWidget(plot_widget, row, col)
                col += 1
                if col >= num_cols:
                    col = 0
                    row += 1
            print(f"Refreshed plots display with {len(image_files)} images.")


        if self.plot_runner_thread:
            self.plot_runner_thread.quit()
            self.plot_runner_thread.wait()
        self.plot_runner_thread = None
        self.plot_runner_worker = None

    def create_general_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.notebook.addTab(tab, "General")

        top_frame = QWidget()
        form_layout = QFormLayout(top_frame)


        config_path_container = QHBoxLayout()
        self.config_file_path_entry = QLineEdit(self.config_path)
        self.config_file_path_entry.setToolTip("Path to the configuration file. Use 'Browse' to load an existing one.")
        config_browse_button = QPushButton("Browse")
        config_browse_button.clicked.connect(lambda: self.browse_config_file(self.config_file_path_entry))
        save_as_button = QPushButton("Save Config As...")
        save_as_button.clicked.connect(self.save_config_as)
        config_path_container.addWidget(self.config_file_path_entry)
        config_path_container.addWidget(config_browse_button)
        config_path_container.addWidget(save_as_button)
        form_layout.addRow("Configuration File:", config_path_container)


        csv_path_container = QHBoxLayout()
        csv_entry = QLineEdit(self.config_data.get("general", {}).get("BASE_CSV_PATH", ""))
        csv_entry.setToolTip("Path to the input CSV dataset.")
        csv_browse_button = QPushButton("Browse")
        csv_browse_button.clicked.connect(lambda: self.browse_for_csv_file(csv_entry))
        csv_path_container.addWidget(csv_entry)
        csv_path_container.addWidget(csv_browse_button)
        form_layout.addRow("Data (CSV) File:", csv_path_container)
        self.vars["BASE_CSV_PATH"] = (csv_entry, "general")


        results_dir_container = QHBoxLayout()
        results_dir_entry = QLineEdit(self.config_data.get("general", {}).get("RESULTS_DIR", "results"))
        results_dir_entry.setToolTip("The main folder where all experiment result folders will be saved.")
        results_dir_browse_button = QPushButton("Browse")


        def browse_results_directory():
            directory = QFileDialog.getExistingDirectory(self, "Select Results Directory", results_dir_entry.text())
            if directory:
                results_dir_entry.setText(directory)

        results_dir_browse_button.clicked.connect(browse_results_directory)
        results_dir_container.addWidget(results_dir_entry)
        results_dir_container.addWidget(results_dir_browse_button)
        form_layout.addRow("Results Directory:", results_dir_container)


        self.vars["RESULTS_DIR"] = (results_dir_entry, "general")



        self._create_widget_for_key(form_layout, "general", "DATANAME_PREFIX")
        self._create_widget_for_key(form_layout, "general", "FS")
        fs_spinbox = self.vars['FS'][0]
        fs_spinbox.valueChanged.connect(self.update_kernel_size_constraints)
        fs_spinbox.valueChanged.connect(self.update_and_display_distributions)

        layout.addWidget(top_frame)

        self.subject_selection_frame = SubjectSelectionFrame(self.config_data, self)
        layout.addWidget(self.subject_selection_frame)
        layout.addWidget(self.class_distribution_widget)





        self.subject_selection_frame.splits_changed.connect(self.update_and_display_distributions)




    def browse_for_csv_file(self, entry_widget):
        """
        Opens a file dialog to select a CSV file and ensures the path is stored
        in its absolute form. Also triggers a reload of the subjects.
        """
        filename, _ = QFileDialog.getOpenFileName(self, "Open CSV File", "", "CSV Files (*.csv)")
        if filename:

            absolute_path = os.path.abspath(filename)
            entry_widget.setText(absolute_path)


            self.subject_selection_frame.load_subjects()

    def save_current_config_to_path(self, path_to_save):
        """
        Gathers all settings from the GUI and saves them to the specified file path.
        This version is updated to handle all new rich widget types.
        Returns True on success, False on failure.
        """
        if not path_to_save:
            QMessageBox.critical(self, "Error", "Cannot save, file path is empty.")
            return False

        import copy
        temp_config = copy.deepcopy(self.config_data)

        for key, (widget, section_name) in self.vars.items():
            try:
                original_key = key
                bounds_dict_name = None
                for name in ["conv_block_bounds", "post_conv_bounds", "mlp_block_bounds", "network_params_bounds"]:
                    if key.startswith(name + "_"):
                        bounds_dict_name = name
                        original_key = key.replace(name + "_", "", 1)
                        break

                if isinstance(widget, list) and all(isinstance(w, QCheckBox) for w in widget):
                    checked_indices = [i for i, checkbox in enumerate(widget) if checkbox.isChecked()]
                    if not checked_indices:
                        QMessageBox.warning(self, "Invalid Input", f"Please select at least one activation function for '{key}'. Defaulting to 'relu'.")
                        value = [0, 0]
                    else:
                        value = [min(checked_indices), max(checked_indices)]
                elif isinstance(widget, EditableListWidget):
                    value = widget.get_items()

                elif isinstance(widget, tuple):
                    if key == "OPTIMIZATION_METRIC":
                        # Unpack 7 radio buttons for macro and per-class metrics
                        rb_accuracy, rb_f1, rb_precision, rb_recall, rb_f1_pc, rb_precision_pc, rb_recall_pc = widget
                        if rb_accuracy.isChecked(): value = "accuracy"
                        elif rb_f1.isChecked(): value = "f1_macro"
                        elif rb_precision.isChecked(): value = "precision_macro"
                        elif rb_recall.isChecked(): value = "recall_macro"
                        elif rb_f1_pc.isChecked(): value = "f1"
                        elif rb_precision_pc.isChecked(): value = "precision"
                        elif rb_recall_pc.isChecked(): value = "recall"
                        else: value = "f1_macro"

                    elif all(isinstance(w, QSpinBox) for w in widget):
                        min_val, max_val = widget[0].value(), widget[1].value()
                        if min_val > max_val:
                            QMessageBox.critical(self, "Invalid Input", f"Error in '{key}': Minimum value ({min_val}) cannot be greater than the maximum value ({max_val}).")
                            return False
                        value = [min_val, max_val]

                    elif all(isinstance(w, QDoubleSpinBox) for w in widget):
                        min_val, max_val = widget[0].value(), widget[1].value()
                        if min_val > max_val:
                            QMessageBox.critical(self, "Invalid Input", f"Error in '{key}': Minimum value ({min_val}) cannot be greater than the maximum value ({max_val}).")
                            return False
                        value = [min_val, max_val]

                    elif len(widget) == 2 and all(isinstance(w, QRadioButton) for w in widget):
                        value = [0, 1] if widget[0].isChecked() else [0, 0]

                    elif len(widget) == 3 and all(isinstance(w, QRadioButton) for w in widget):
                        if widget[0].isChecked():
                            value = [0, 0]
                        elif widget[1].isChecked():
                            value = [1, 1]
                        else:
                            value = [0, 1]
                    else:
                         raise TypeError(f"Unhandled tuple widget type for key '{key}'")

                elif isinstance(widget, QSpinBox):
                    value = widget.value()

                # --- ADDED: Handle dropdown target class ---
                elif isinstance(widget, QComboBox):
                    if key == "OPTIMIZATION_TARGET_CLASS":
                        value = widget.currentData()  # Retrieves string label or None

                elif isinstance(widget, QLineEdit):
                    value_str = widget.text().strip()
                    original_value = self.config_data.get(section_name, {}).get(key)
                    if isinstance(original_value, float):
                        value = float(value_str)
                    elif isinstance(original_value, list):
                        if not value_str: value = []
                        elif original_value and isinstance(original_value[0], int):
                            value = [int(x.strip()) for x in value_str.split(',') if x.strip()]
                        elif original_value and isinstance(original_value[0], float):
                            value = [float(x.strip()) for x in value_str.split(',') if x.strip()]
                        else:
                            value = [x.strip() for x in value_str.split(',') if x.strip()]
                    else:
                        value = value_str
                else:
                    raise TypeError(f"Unhandled widget type: {type(widget).__name__} for key '{key}'")

                if bounds_dict_name:
                    temp_config[section_name][bounds_dict_name][original_key] = value
                else:
                    temp_config[section_name][original_key] = value

            except (ValueError, IndexError, TypeError) as e:
                QMessageBox.critical(self, "Invalid Input", f"Could not process value for '{key}'. Please check the input.\n\nError: {e}")
                return False

        train_s, valid_s, test_s = self.subject_selection_frame.get_subject_splits()
        temp_config['general']['TRAIN_SUBJECTS'] = [str(s) for s in train_s]
        temp_config['general']['VALID_SUBJECTS'] = [str(s) for s in valid_s]
        temp_config['general']['TEST_SUBJECTS'] = [str(s) for s in test_s]

        temp_config['ga']['ACTIVE_STREAMS'] = {
            "cnn_1d": self.stream_1d_cnn_cb.isChecked(),
            "cnn_2d": self.stream_2d_cnn_cb.isChecked(),
            "lstm": self.stream_lstm_cb.isChecked()
        }

        try:
            directory = os.path.dirname(path_to_save)
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(path_to_save, 'w') as f:
                json.dump(temp_config, f, indent=4)

            self.config_data = temp_config
            self.config_path = path_to_save
            self.config_file_path_entry.setText(self.config_path)
            QMessageBox.information(self, "Success", f"Configuration saved to:\n{path_to_save}")
            return True
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save config to '{path_to_save}':\n{e}")
            return False

    def save_config_as(self):
        """Saves the current GUI settings to a JSON file chosen by the user."""

        proposed_path = self.config_file_path_entry.text() or 'config.json'


        filename, _ = QFileDialog.getSaveFileName(self, "Save Configuration As", proposed_path, "JSON Files (*.json);;All Files (*)")

        if filename:

            self.config_file_path_entry.setText(filename)

            self.save_current_config_to_path(filename)

    def create_ga_tab(self):
        tab = QWidget()
        layout = QFormLayout(tab)
        self.notebook.addTab(tab, "Genetic Algorithm")



        self._create_widget_for_key(layout, "ga", "OPTIMIZATION_METRIC")
        self._create_widget_for_key(layout, "ga", "OPTIMIZATION_TARGET_CLASS") # <--- ADD THIS
        self._create_widget_for_key(layout, "ga", "MAX_MODEL_SIZE_KB")          # <--- ADD THIS
        self._create_widget_for_key(layout, "ga", "POPULATION_SIZE")
        self.vars['POPULATION_SIZE'][0].setMinimum(10)
        self._create_widget_for_key(layout, "ga", "GENERATIONS")
        self._create_widget_for_key(layout, "ga", "N_TRIALS_PER_EVALUATION")
        self._create_widget_for_key(layout, "ga", "EPOCHS_PER_TRIAL")
        self.vars['EPOCHS_PER_TRIAL'][0].setMinimum(1)
        self._create_widget_for_key(layout, "ga", "FITNESS_VERBOSE_LEVEL")
        self._create_widget_for_key(layout, "ga", "MAX_CHILDREN_PER_GENERATION_FACTOR")
        self._create_widget_for_key(layout, "ga", "CROSSOVER_PROBABILITY")
        self._create_widget_for_key(layout, "ga", "MUTATION_PROBABILITY")
        self._create_widget_for_key(layout, "ga", "PATIENCE_EARLY_STOPPING")
        self._create_widget_for_key(layout, "ga", "BATCH_SIZES_OPTIONS")
        self._create_widget_for_key(layout, "ga", "DEV_RATIO")


        network_stream_container = QHBoxLayout()
        self.stream_1d_cnn_cb = QCheckBox("1D CNN (Time)")
        self.stream_2d_cnn_cb = QCheckBox("2D CNN (Freq)")
        self.stream_lstm_cb = QCheckBox("LSTM (Time)")


        self.stream_1d_cnn_cb.stateChanged.connect(self._update_network_tab_visibility)
        self.stream_2d_cnn_cb.stateChanged.connect(self._update_network_tab_visibility)
        self.stream_lstm_cb.stateChanged.connect(self._update_network_tab_visibility)

        network_stream_container.addWidget(self.stream_1d_cnn_cb)
        network_stream_container.addWidget(self.stream_2d_cnn_cb)
        network_stream_container.addWidget(self.stream_lstm_cb)


        self.stream_1d_cnn_cb.setChecked(True)
        self.stream_2d_cnn_cb.setChecked(True)
        self.stream_lstm_cb.setChecked(True)

        layout.addRow("Active Model Streams:", network_stream_container)

    def create_preprocessing_tab(self):
        tab = QWidget()
        layout = QFormLayout(tab)
        self.notebook.addTab(tab, "Preprocessing")


        self._create_widget_for_key(layout, "data_preprocessing", "DATA_CACHE_DIR")
        self._create_widget_for_key(layout, "data_preprocessing", "WINDOW_SIZE_SECONDS_OPTIONS")
        self._create_widget_for_key(layout, "data_preprocessing", "OVERLAP_RATIO_OPTIONS")
        self._create_widget_for_key(layout, "data_preprocessing", "INITIAL_NPERSEG_DIVISOR")

        window_widget = self.vars['WINDOW_SIZE_SECONDS_OPTIONS'][0]
        window_widget.add_button.clicked.connect(self.update_and_display_distributions)
        window_widget.remove_button.clicked.connect(self.update_and_display_distributions)
        window_widget.add_button.clicked.connect(self.update_kernel_size_constraints)
        window_widget.remove_button.clicked.connect(self.update_kernel_size_constraints)


        nperseg_spinbox = self.vars['INITIAL_NPERSEG_DIVISOR'][0]
        nperseg_spinbox.valueChanged.connect(self.update_kernel_size_constraints)


    def create_loss_tab(self):
        tab = QWidget()
        layout = QFormLayout(tab)
        self.notebook.addTab(tab, "Loss Function")


        self._create_widget_for_key(layout, "loss_function", "GAMMA_OPTIONS")
        self._create_widget_for_key(layout, "loss_function", "CLASS_WEIGHT_MULTIPLIER_OPTIONS")

        self._create_widget_for_key(layout, "training", "TRAINING_TIMEOUT_SECONDS")


    def browse_file(self, entry_widget):
        filename, _ = QFileDialog.getOpenFileName(self, "Open File")
        if filename: entry_widget.setText(filename)
            
    def save_config_and_run(self):
        """Saves the current GUI settings to the path in the entry box, then runs the main app."""
        current_path = self.config_file_path_entry.text().strip()



        if self.save_current_config_to_path(current_path):


            self.validate_splits_and_run()

    def validate_splits_and_run(self):
        """
        Performs a final check on class distributions before starting the GA process.
        Prevents runs where a class is missing from the train or validation set.
        """

        self.update_and_display_distributions()



        train_subjects, valid_subjects, _ = self.subject_selection_frame.get_subject_splits()
        subject_map = self.subject_selection_frame.subject_class_map
        class_names = self.subject_selection_frame.class_names


        if not class_names or not subject_map or (not train_subjects and not valid_subjects):
            QMessageBox.critical(self, "Validation Error", "No subjects selected for training or validation, or no data loaded.")
            return

        window_options = self.vars['WINDOW_SIZE_SECONDS_OPTIONS'][0].get_items()
        max_window_sec = max(window_options) if window_options else 2.0
        fs = self.vars['FS'][0].value()
        window_len_samples = int(max_window_sec * fs)


        error_messages = []


        train_counts = {c: 0 for c in class_names}
        for subject in train_subjects:
            if subject in subject_map:
                for label in subject_map[subject]:
                    train_counts[label] += 1
        for class_name, raw_count in train_counts.items():
            if raw_count // window_len_samples == 0:
                error_messages.append(f"- Class '{class_name}' has 0 windows in the **Training Set**.")


        valid_counts = {c: 0 for c in class_names}
        for subject in valid_subjects:
            if subject in subject_map:
                for label in subject_map[subject]:
                    valid_counts[label] += 1
        for class_name, raw_count in valid_counts.items():
            if raw_count // window_len_samples == 0:
                error_messages.append(f"- Class '{class_name}' has 0 windows in the **Validation Set**.")


        if error_messages:
            full_error = "The current subject splits are invalid and will cause a crash.\n\n"
            full_error += "\n".join(error_messages)
            full_error += "\n\nPlease adjust the subject assignments in the 'General' tab or reduce the maximum window size in the 'Preprocessing' tab."
            QMessageBox.critical(self, "Invalid Data Split", full_error)
            return


        self.run_main_app()
    def run_main_app(self):
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        if self.analysis_watcher_thread and self.analysis_watcher_thread.isRunning():
            self.analysis_watcher_worker.stop()
            self.analysis_watcher_thread.quit()
            self.analysis_watcher_thread.wait()
            self.analysis_watcher_thread = None
            self.analysis_watcher_worker = None

        if self.ga_thread and self.ga_thread.isRunning():
            QMessageBox.warning(self, "Process Running", "A process is already running.")
            return

        self.log_text.clear()
        self.log_text.appendPlainText("Starting main_app.py...\n")
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.current_run_id = None
        self.retrain_button.setEnabled(False)
        self.extract_rules_button.setEnabled(False)
        self.generate_rules_button.setEnabled(False)

        self.ga_thread = QThread()
        run_args = ['--config', self.config_path]
        self.ga_worker = SubprocessWorker(args=run_args)
        self.ga_worker.moveToThread(self.ga_thread)

        self.ga_worker.generation_update.connect(self.on_generation_update)
        self.ga_worker.fitness_update.connect(self.on_fitness_update)
        self.ga_worker.best_individual_update.connect(self.on_best_individual_update)

        self.stop_ga_process_signal.connect(self.ga_worker.stop)

        self.ga_thread.started.connect(self.ga_worker.run)
        self.ga_worker.finished.connect(self.on_ga_finished)
        self.ga_worker.output.connect(self.update_log_text)
        self.ga_thread.start()




    def on_ga_finished(self):
        self.log_text.appendPlainText("\n--- GA Process Finished ---")
        if self.ga_thread: self.ga_thread.quit(); self.ga_thread.wait()
        if self.ga_worker: self.ga_worker.deleteLater(); self.ga_worker = None
        self.ga_thread = None
        self.run_button.setEnabled(True)
        self.resume_button.setEnabled(True)
        self.stop_button.setEnabled(False)





        if self.current_run_id:
            self.retrain_button.setEnabled(True)
            self.extract_rules_button.setEnabled(True)
            self.generate_rules_button.setEnabled(True)
            self.on_analysis_context_updated()

        if self.plotting_thread and self.plotting_thread.isRunning():
            self.plotting_worker.stop()
            self.plotting_thread.quit()
            self.plotting_thread.wait()
        self.plotting_thread, self.plotting_worker = None, None


        



    def update_log_text(self, text):
        self.log_text.appendPlainText(text)
        self.log_text.verticalScrollBar().setValue(self.log_text.verticalScrollBar().maximum())

        lines = text.strip().split('\n')
        for line in lines:






            gen_match = re.search(r"--- Generation (\d+)/(\d+) ---", line)
            if gen_match:
                current_gen, total_gen = int(gen_match.group(1)), int(gen_match.group(2))
                self.ga_progress_bar.setMaximum(total_gen)
                self.ga_progress_bar.setValue(current_gen)
                self.generation_label.setText(f"Generation {current_gen} / {total_gen}")
                self.individual_progress_bar.setValue(0)
                continue

            ind_match = re.search(r"Initialized individual (\d+)/(\d+)", line)
            if ind_match:
                current_ind, total_ind = int(ind_match.group(1)), int(ind_match.group(2))
                self.individual_progress_bar.setMaximum(total_ind)
                self.individual_progress_bar.setValue(current_ind)
                continue

            initial_fit_match = re.search(r"Initial best fitness: ([\d.]+)", line)
            if initial_fit_match:
                fitness_val = float(initial_fit_match.group(1))
                self.initial_fitness_label.setText(f"{fitness_val:.4f}")
                self.best_fitness_label.setText(f"<b style='font-size: 22px; color: #2ecc71;'>{fitness_val:.4f}</b>")
                continue

            current_fit_match = re.search(r"Generation \d+ best fitness: ([\d.]+)", line)
            if current_fit_match:
                fitness_val = float(current_fit_match.group(1))
                self.best_fitness_label.setText(f"<b style='font-size: 22px; color: #2ecc71;'>{fitness_val:.4f}</b>")
                try:
                    initial_f1 = float(self.initial_fitness_label.text())
                    if initial_f1 > 0:
                        improvement = ((fitness_val - initial_f1) / initial_f1) * 100
                        self.improvement_label.setText(f"<b style='color: #27ae60;'>+{improvement:.2f}%</b>")
                except (ValueError, TypeError):
                    pass
                continue


        if not self.current_run_id:
            match = re.search(r"Run directory:.*?results[/\\](.+)", text)
            if match:
                self.current_run_id = match.group(1).strip()
                self.log_text.appendPlainText(f"\n--- Detected Run ID: {self.current_run_id}. Starting Monitors. ---\n")
                self.retrain_button.setEnabled(True)
                self.extract_rules_button.setEnabled(True)
                self.generate_rules_button.setEnabled(True)
                self.start_plotting_worker()
                self.start_analysis_context_watcher()
    
    def start_plotting_worker(self):
        if self.plotting_thread and self.plotting_thread.isRunning(): return
        
        self.plotting_thread = QThread()
        self.plotting_worker = PlottingWorker(self.current_run_id, self.config_data)
        self.plotting_worker.moveToThread(self.plotting_thread)
        
        self.plotting_thread.started.connect(self.plotting_worker.run)
        self.plotting_worker.new_plots_available.connect(self.update_plots_display)
        self.plotting_thread.finished.connect(self.plotting_worker.deleteLater)
        self.plotting_thread.start()

    def closeEvent(self, event):
        if self.ga_worker: self.ga_worker.stop()
        if self.plotting_worker: self.plotting_worker.stop()
        if self.ga_thread: self.ga_thread.quit(); self.ga_thread.wait()
        if self.plotting_thread: self.plotting_thread.quit(); self.plotting_thread.wait()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet("""
        QRadioButton::indicator:checked {
            background-color: #3498db;  /* A nice blue color */
            border: 1px solid #2980b9;
            border-radius: 6px;
        }
        QRadioButton::indicator {
            width: 12px;
            height: 12px;
            border-radius: 6px;
            border: 1px solid #999;
        }
    """)
    window = ConfiguratorApp()
    window.show()
    sys.exit(app.exec())
