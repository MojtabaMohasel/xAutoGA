# xAutoGA: Automated Multi-Stream Neural Architecture Search and Explainable AI for Sensor Time-Series Analysis

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![PyQt6](https://img.shields.io/badge/GUI-PyQt6-green.svg)](https://riverbankcomputing.com/software/pyqt/)
[![LM Studio](https://img.shields.io/badge/LLM-LM_Studio_Integrated-blueviolet.svg)](https://lmstudio.ai/)
[![License](https://img.shields.io/badge/License-Academic_Research-lightgrey.svg)]()

---

## 1. Scientific Overview & System Architecture

**xAutoGA** is a specialized framework for **Automated Deep Learning (AutoDL)** and **Explainable Neural Architecture Search (XAI-NAS)** engineered specifically for multi-channel, multi-subject time-series sensor data (e.g., Inertial Measurement Units [IMU], wearable accelerometers, gyroscopes, and physiological telemetry).

Designing deep neural architectures for continuous sensor streams typically demands laborious empirical tuning across temporal window lengths, spectral transformations, convolutional kernel geometries, recurrent dynamics, and regularization schemes. **xAutoGA** automates this end-to-end design process using an evolutionary **Genetic Algorithm (GA)** operating over a multi-stream hypothesis space:

```
                          Raw Sensor Stream (CSV)
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
        Subject-Independent Split                Sliding Window Slicing
   (Train / Validation / Test by Subject)      (Tunable Duration & Overlap)
                 │                                       │
                 └───────────────────┬───────────────────┘
                                     │
         ┌───────────────────────────┼───────────────────────────┐
         ▼                           ▼                           ▼
  [1D-CNN Stream]             [2D-CNN Stream]              [LSTM Stream]
 Raw Temporal Patterns     STFT Spectrogram Maps       Sequential Recurrence
         │                           │                           │
         └───────────────────────────┼───────────────────────────┘
                                     ▼
                        Concatenation & Fusion Layer
                                     │
                                     ▼
                            [Shared MLP Head]
                                     │
                                     ▼
                          Softmax Classification
                   (Cross-Entropy or Tunable Focal Loss)
```

### Key Research Capabilities
1. **Multi-Stream Search Space:** Jointly discovers optimal topologies across 1D Convolutional (raw temporal waveforms), 2D Convolutional (Short-Time Fourier Transform [STFT] time-frequency representations), and LSTM (long-range sequential recurrence) streams.
2. **Subject-Independent Validation:** Prevents data leakage by strictly partitioning continuous recordings by subject identifier (`Subject`), ensuring discovered models generalize reliably to unseen individuals.
3. **Automated Hyperparameter & Signal Preprocessing Search:** Jointly optimizes window lengths, overlap ratios, convolutional filter depths, kernel spans, activation functions, pooling mechanisms, batch normalization, dropout, L1 regularization, learning rates, and focal loss focusing parameters ($\gamma$).
4. **Explainable AI (XAI) Rule Extraction:** Employs `RuleOpt` with mixed-integer linear programming solvers (`HiGHSSolver`) to extract interpretable, symbolic IF-THEN rules that isolate architectural decisions separating top-tier (Q3) and underperforming (Q1) candidates.
5. **LLM-Driven Heuristic Synthesis:** Couples symbolic decision boundaries with local Large Language Models (via LM Studio) to synthesize natural-language architectural design guidelines and enable interactive post-hoc conversational exploration.
6. **Automated End-to-End Retraining:** Takes the grand champion architecture discovered during search, aggregates train and validation cohorts, retrains the model across full epochs, and executes unbiased generalization tests against held-out subjects.

---

## 2. Search Space Specification

The genetic chromosome consists of an indexed vector partitioned across six functional sub-segments:

| Sub-Segment | Parameter / Gene | Type | Search Bounds / Options | Description |
| :--- | :--- | :---: | :---: | :--- |
| **Data & Preprocessing** | Window Size ($W$) | Categorical | Configurable (e.g., 0.5s – 3.5s) | Time-series sliding window length |
| | Overlap Ratio ($R$) | Categorical | Configurable (e.g., 25%, 50%, 75%) | Fractional overlap between successive windows |
| | Loss Function Type | Categorical | `{0: Cross-Entropy, 1: Focal Loss}` | Objective loss formulation |
| | Focal Loss $\gamma$ | Categorical | `[0.0, 0.5, 1.0, 2.0, 5.0]` | Focusing parameter for hard negative samples |
| | Class Weight Multiplier | Categorical | `[0.5, 1.0, 1.5, 2.0, 5.0, 10.0]` | Cost-sensitive class balancing factors |
| **1D-CNN Branch** | Active Blocks | Integer | $0 \le N_{\text{blocks}} \le 3$ | Number of active 1D convolutional layers |
| | Filters ($C_{\text{out}}$) | Integer | `[16, 128]` | Number of temporal feature filters |
| | Kernel Size ($K$) | Integer | `[3, 6]` | Receptive field length in samples |
| | Activation Function | Categorical | `[ReLU, Tanh, Sigmoid, ELU, SELU]` | Non-linear activation |
| | Padding | Categorical | `{0: valid, 1: same}` | Boundary padding policy |
| | Strides | Integer | `[1, 2]` | Convolutional stride |
| | Batch Normalization | Binary | `{0: disabled, 1: enabled}` | Batch normalization after convolution |
| | Pooling Layer | Binary / Type | Max / Average (`pool_size=2`) | Dimension-guarded temporal pooling |
| **2D-CNN Branch** | Active Blocks & Filters | Integer | `[16, 128]` filters, `[3, 6]` kernel | 2D convolutions over STFT spectrograms |
| | Global Pooling / Dropout | Binary / Real | Dropout rate $\in [0.1, 0.5]$ | Spatial pooling and regularization |
| **LSTM Branch** | Active Blocks | Integer | $0 \le N_{\text{blocks}} \le 3$ | Recurrent depth |
| | Hidden Units ($H$) | Integer | `[32, 256]` | Hidden state dimensional capacity |
| | Recurrent Dropout | Real | `[0.0, 0.5]` | Regularization between time steps |
| **MLP Head** | Dense Units | Integer | `[32, 512]` | Number of hidden units per dense layer |
| | L1 Regularization ($\lambda_1$)| Real | `[1e-5, 1e-3]` | Weight sparsity regularization penalty |
| | Learning Rate ($\eta$) | Real | `[1e-4, 1e-2]` | Adam optimizer base learning rate |
| **Training** | Batch Size | Categorical | `[128, 256, 512, 1024, 2048, 4096]` | Mini-batch sample size |

---

## 3. Installation & Environment Setup

### System Prerequisites
* **Conda / Miniconda:** Python 3.10 environment manager.
* **NVIDIA GPU (Recommended):** CUDA-compatible GPU for neural network evaluations. *(Note: TensorFlow $\ge 2.11$ executes on CPU under native Windows; for GPU acceleration, WSL2 or Linux is required).*
* **Operating System:** Windows 10/11, Ubuntu 20.04+, or WSL2.

### Step-by-Step Installation
1. **Clone the Repository:**
   ```bash
   git clone https://github.com/MojtabaMohasel/xAutoGA.git
   cd xAutoGA
   ```

2. **Create the Environment:**
   Set up the unified Conda environment containing all required deep learning, optimization, and GUI dependencies:
   ```bash
   conda env create -f app/environment.yml
   conda activate xAutoGA
   ```

3. **Verify Installation (Smoke Test):**
   Run the automated, non-destructive test suite to verify the integrity of the environment, sliding-window calculations, STFT feature shapes, and dynamic model assembly:
   ```bash
   python tests/test_baseline.py
   ```
   *(Expected runtime: $<2$ seconds, 0 disk writes).*

---

## 4. Local LLM Integration via LM Studio (Explainable AI Engine)

xAutoGA features a built-in Explainable AI (XAI) synthesis engine that translates complex mathematical design rules generated during evolutionary search into structured, plain-English architectural design guidelines. This system uses an **OpenAI-compatible local LLM endpoint**, ensuring that all experimental data remains fully private, offline, and local to your machine.

### 4.1 Installing LM Studio
1. Navigate to [https://lmstudio.ai/](https://lmstudio.ai/) and download the installer for your operating system (Windows or Linux).
2. Run the installer and launch the application.

### 4.2 Downloading an Instruction-Tuned Model
1. In LM Studio, click the **Search (Magnifying Glass)** icon in the left-hand navigation bar.
2. Search for a capable, instruction-tuned model. Recommended options include:
   * `Meta-Llama-3.1-8B-Instruct-GGUF`
   * `Mistral-7B-Instruct-v0.3-GGUF`
   * `Qwen2.5-7B-Instruct-GGUF`
3. Select an optimized quantization tier based on your system VRAM:
   * **8 GB VRAM:** Choose `Q4_K_M` (approx. 4.5–5.0 GB memory footprint).
   * **12 GB+ VRAM:** Choose `Q8_0` or `fp16` for maximum reasoning fidelity.
4. Click **Download** on your selected model file.

### 4.3 Starting the Local Server
1. Click the **Developer / Local Server (`<->`)** tab on the left-hand menu.
2. In the top dropdown (**Select a model to load**), choose the model you just downloaded.
3. Under **GPU Settings**, adjust **GPU Offload**:
   * Set the slider to **Max** (e.g., 33/33 layers) to ensure the model runs entirely on your GPU.
4. Under the Server Configuration panel on the right:
   * **Port:** Confirm the port is set to `1234` (resulting in `http://localhost:1234`).
   * **Cross-Origin Resource Sharing (CORS):** Ensure this is toggled **ON**.
5. Click **Start Server**.
6. The server will output: `Server listening at http://127.0.0.1:1234`.

```
LM Studio Local Server (Port 1234)
            ▲
            │ HTTP POST /v1/chat/completions
            ▼
xAutoGA Design Rules Engine (app/gui.py / app/rule.py)
```

xAutoGA connects to this endpoint automatically via `http://localhost:1234/v1` to synthesize extracted decision rules and power the interactive architectural research assistant.

---

## 5. Input Dataset Format

Input datasets must be structured as standard comma-separated value (CSV) files with continuous time-series rows. Columns must adhere to the following ordering:

| Column Name | Data Type | Requirement | Description |
| :--- | :---: | :---: | :--- |
| `Subject` (or `Participant`, `ID`) | String / Int | **Column 1** | Unique subject or trial identifier. Prevents temporal leakage across data folds. |
| `Sensor_1`, `Sensor_2`, ... | Float | **Columns $2 \dots N-1$** | Continuous physical signal channels (e.g., $X, Y, Z$ accelerations, angular velocities). |
| `Class` (or `LABEL`) | String / Int | **Final Column** | Target physical activity or diagnostic event (e.g., `Walking`, `Fall`, `Rest`). |

**Example Dataset Structure:**
```csv
Subject,Acc_X,Acc_Y,Acc_Z,Gyro_X,Gyro_Y,Gyro_Z,Class
Sub01,0.024,0.981,-0.120,0.012,-0.005,0.001,Walking
Sub01,0.031,0.994,-0.115,0.010,-0.003,0.002,Walking
Sub02,1.502,0.201,0.050,0.450,-0.890,1.200,Fall
Sub02,1.485,0.189,0.048,0.420,-0.850,1.180,Fall
```

---

## 6. Graphical User Interface (GUI) Deep Dive

The xAutoGA GUI (`app/gui.py`) is organized into two primary regions: the **Configuration Panel (Left Side)** for search space parameterization and data management, and the **Live Dashboard (Right Side)** for real-time monitoring, diagnostic evaluation, and explainable rule synthesis.

```
┌──────────────────────────────────────┬──────────────────────────────────────┐
│       CONFIGURATION PANEL            │            LIVE DASHBOARD            │
│  [General] [GA] [Preproc] [Network]  │  [Logs] [Live Monitor] [Plots] [XAI] │
│                                      │                                      │
│ • Dataset Inspector & Previews       │ • Real-time Champion KPI Cards       │
│ • Subject-Independent Splitter       │ • Dynamic Heatmap Confusion Matrix   │
│ • Chromosome Search Space Bounds     │ • Generational Fitness Trajectory    │
│ • Multi-Stream Activation Toggles    │ • RuleOpt Mining & LLM Synthesis     │
├──────────────────────────────────────┴──────────────────────────────────────┤
│ BOTTOM CONTROLS: [Save & Run] [Resume] [Load Run] [Stop] [Retrain Champion] │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### 6.1 The Configuration Panel (Left Side)

This panel establishes the search boundaries and preprocessing pipeline for the evolutionary algorithm.

#### A. The General Tab
* **Configuration File Line:** Displays the filepath of the active configuration profile. Use **Browse** to import existing JSON configurations or **Save Config As** to export a verified configuration before running on remote computing nodes.
* **Data (CSV) File & Deep Scan:** Selecting a CSV triggers an automated background structural inspection:
  * **Data Preview Table:** Renders the first 100 rows of the selected dataset for rapid visual verification of column alignments, values, and noise.
  * **Dataset Information:** Automatically computes and displays the total sample count, channel dimensions, and unique class cardinality.
* **Results Directory:** Sets the target destination directory where logs, checkpoints, serialized models, and diagnostic plots are saved. Each session automatically generates an isolated, timestamped run directory.
* **Dataname Prefix:** A user-specified tracking identifier used to prefix artifacts and session folders (e.g., `HAR_IMU_Experiment_A`).
* **Sampling Frequency ($F_s$):** Defines the sensor hardware acquisition frequency in Hertz (Hz). This parameter calibrates all downstream window duration conversions and Short-Time Fourier Transform (STFT) spectral bin dimensions.
* **Subject Selection Frame:** Automatically parses all unique subject identifiers from Column 1 and provides a manual tripartite allocation interface:
  * **Train:** Cohorts used exclusively for gradient-based weight updates during generational fitness evaluations.
  * **Validation:** Held-out subjects used to compute architectural fitness scores ($\text{Macro-F1}$), driving the evolutionary selection pressure.
  * **Test:** The final verification cohort. This partition remains completely isolated throughout the entire evolutionary lifecycle and is evaluated only during final post-hoc retraining.
* **Live Class Distribution Preview:** A dynamic categorical diagnostic bar rendering the label distribution across the selected Train, Validation, and Test cohorts:
  * <span style="color:#2196F3; font-weight:bold;">Blue Bars:</span> Indicates nominal class support across partitions.
  * <span style="color:#FF9800; font-weight:bold;">Orange Bars:</span> Imbalance warning—identifies severely underrepresented classes that may require focal loss or class weighting.
  * <span style="color:#F44336; font-weight:bold;">Red Bars:</span> Critical error—indicates that a target class is completely missing from a partition. **The execution engine blocks initialization** until subject assignments ensure every partition contains all target classes.

#### B. The Genetic Algorithm (GA) Tab
* **Optimization Metric:** 
  * *Macro-F1 Score:* Unweighted mean of class F1-scores. Strongly recommended for sensor benchmarks, as it penalizes models that fail on rare events (e.g., falling vs. walking).
  * *Accuracy:* Standard overall accuracy. Recommended only for balanced datasets.
* **Population Size:** The number of unique neural network architectures evaluated in each generation (typically $30 \le N \le 100$).
* **Generations:** The evolutionary search horizon (typically $30 \le G \le 100$).
* **Trials per Evaluation:** Number of repeated training evaluations per candidate architecture using different random initializations. Averaging trial scores prevents stochastic weight initializations from biasing architectural fitness.
* **Epochs per Trial:** The training duration during proxy fitness evaluations. Proxy evaluations use shorter training horizons ($15 \dots 30$ epochs) to identify high-performing architectures quickly while minimizing compute overhead.
* **Mutation & Crossover Rates:** 
  * *Crossover Probability ($p_c$):* The likelihood that two tournament-selected parent architectures exchange structural sub-segments to produce an offspring.
  * *Mutation Probability ($p_m$):* The probability that structural hyperparameters (e.g., filter sizes, activations) undergo stochastic perturbation, promoting population diversity and preventing premature convergence.
* **Dev Ratio:** A downsampling ratio applied to the training set during evolutionary evaluations (e.g., $0.2 = 20\%$ of data). Accelerates proxy evaluations by orders of magnitude while preserving relative rank performance.
* **Active Model Streams:** Toggles candidate neural network branches within the multi-stream hypothesis space:
  * *1D-CNN Stream:* Extracts temporal representations directly from continuous multi-channel sensor signals.
  * *2D-CNN Stream:* Converts signals to time-frequency spectrogram maps via STFT to detect spectral dynamics.
  * *LSTM Stream:* Models long-range sequential and temporal dependencies.

#### C. The Preprocessing Tab
* **Window Size Options ($W$):** A configurable list of temporal durations in seconds (e.g., `[1.0, 2.0, 3.5]`). The evolutionary algorithm optimizes window length as a discrete gene.
* **Overlap Ratio ($R$):** The fractional stride between adjacent sliding windows (e.g., $0.5 = 50\%$ overlap). Higher overlap increases dataset volume and temporal continuity at the expense of memory consumption.
* **Initial Nperseg Divisor:** Defines the segment length divisor used for STFT windowing, directly controlling the time vs. frequency resolution trade-off in the 2D-CNN spectrograms.

#### D. The Network Structure Tab
Establishes the parameter search space for the candidate neural network architectures:
* **$N_{\text{blocks}}$ Bounds:** Minimum and maximum bounds on layer depth across the 1D-CNN, 2D-CNN, and LSTM streams.
* **Convolutional Bounds:** Permissible search ranges for filter depths (e.g., $16 \dots 128$), receptive field kernel spans (e.g., $3 \dots 7$), and non-linear activation functions (ReLU, ELU, SELU, Tanh).
* **Batch Normalization (Use BN):** Gene toggle allowing the evolutionary algorithm to evaluate the performance impact of batch normalization layers.
* **Pooling Layers:** Toggles max-pooling and average-pooling layers, which are guarded by dimensional checks to prevent downsampling valid temporal sequences to zero length.
* **Learning Rate Bounds ($\eta$):** The continuous search interval (e.g., $[10^{-4}, 10^{-2}]$) from which Adam learning rates are sampled and mutated.

---

### 6.2 The Live Dashboard (Right Side)

The dashboard provides real-time tracking of evolutionary progress, diagnostic charts, and Explainable AI analysis tools.

#### A. Log Output Tab
* Real-time scrolling system log capturing standard execution outputs, internal callbacks, and GPU memory warnings.
* **Visual Syntax Highlighting:**
  * <span style="color:#2196F3; font-weight:bold;">Blue Headers:</span> Demarcate generation boundaries, showing active evaluation IDs.
  * <span style="color:#4CAF50; font-weight:bold;">Green Highlighting:</span> Flags breakthroughs where a candidate achieves a new all-time best validation fitness score.
  * <span style="color:#F44336; font-weight:bold;">Red Text:</span> Highlights exceptions, out-of-memory (OOM) alerts, or architectural dimension mismatches.

#### B. Live Monitoring Tab
* **KPI Header Cards:**
  * *Initial Best Fitness:* The highest fitness achieved in Generation 0.
  * *Current Champion Fitness:* The highest validation score achieved to date.
  * *Relative Improvement:* The cumulative percentage gain achieved through evolutionary search.
* **Dynamic Performance Metrics:** Displays a per-class evaluation breakdown (Precision, Recall, F1-Score) for the current leading model.
* **Confusion Matrix Heatmap:** A real-time seaborn-style confusion matrix heatmap. Allows researchers to identify systematic classification errors (e.g., high confusion between dynamic activities like "Jogging" and "Walking") during search.
* **Architecture Summary Card:** Displays the chromosome parameters, layer configurations, and parameter count of the current leading model.

#### C. Live Plots Tab
* **Generational Fitness Trajectory:** Real-time dual-line plot tracing the population mean fitness and the global champion fitness across generations.
* **Archive Checkpoint Previews:** Visual indicators of serialized Pareto snapshots and population diversity checkpoints saved to disk.

#### D. Design Rules & LLM Tab
Provides an Explainable AI interface that makes the architectural search process interpretable:
* **Extract Rules Button:** Executes the `RuleOpt` optimization routine using the `HiGHSSolver` backend. It separates the population into high-performing (Q3) and low-performing (Q1) cohorts and extracts symbolic IF-THEN rules (e.g., $\text{IF } W \ge 2.5\text{s} \land \text{Filter}_{1\text{D}} \ge 64 \implies \text{Macro-F1} \ge 0.91$).
* **Synthesize Design Heuristics Button:** Sends extracted symbolic rule sets to the local LM Studio instance (`http://localhost:1234/v1`). The LLM synthesizes these into structured, natural-language design guidelines describing which architectural choices drive model performance.
* **Interactive Architecture Assistant (Chat):** A built-in chat interface that allows users to ask questions about the current run (e.g., *"How sensitive is model performance to the overlap ratio?"* or *"Did the 2D-CNN branch contribute to separating class A from class B?"*).

---

### 6.3 Execution & Session Control Panel

Located along the bottom of the interface, these buttons control session execution:

* **🚀 Save Config and Run New:** Validates configuration integrity, checks subject split distributions, initializes the output directories, saves `config.json`, and launches the evolutionary search pipeline.
* **▶️ Resume Previous Run:** Prompts the user to select an existing run directory, reads `ga_checkpoint.pkl`, and resumes the evolutionary search from the exact generation and chromosome where execution was interrupted.
* **📂 Load Run for Analysis:** Imports a completed run directory, repopulating all GUI tabs, performance metrics, confusion matrices, and the rule extraction engine for post-hoc analysis.
* **⏹️ Stop Process:** Sends a safe termination signal to the running process. The engine finishes evaluating the active candidate before safely saving state to `ga_checkpoint.pkl`, preventing file corruption.
* **🏆 Retrain Best Model:** Loads the champion architecture, pools the training and validation cohorts, trains the model across full epochs, and evaluates final performance against the held-out test subjects.

---

## 7. Execution Workflows

### Workflow 1: Desktop GUI
Recommended for local workstations and interactive experimental configuration.

* **On Windows:**
  ```cmd
  cd app
  launch_windows.bat
  ```
* **On Linux:**
  ```bash
  cd app
  bash launch_linux.sh
  ```

---

### Workflow 2: Headless Command Line (Server / Workstation)
Recommended for remote compute servers, background execution (via `tmux`/`screen`), and automated workflows.

1. **Configure Parameters:** Generate and export a `config.json` using the local GUI, or edit an existing configuration file.
2. **Launch the Optimization Engine:**
   ```bash
   conda activate xAutoGA
   cd app
   python main_app.py --config config.json --log_level INFO
   ```

3. **Resume an Interrupted Run:**
   ```bash
   python main_app.py --config config.json --resume_dir results/<RUN_ID>
   ```

4. **Extend Search Generations:**
   Extend a completed run by an additional $N$ generations:
   ```bash
   python main_app.py --config config.json --resume_dir results/<RUN_ID> --add_generations 20
   ```

**CLI Argument Reference:**
* `--config` *(str)*: Path to the target JSON configuration file (default: `config.json`).
* `--resume_dir` *(str)*: Path to an existing run directory containing a valid `ga_checkpoint.pkl`.
* `--add_generations` *(int)*: Number of additional generations to run (used with `--resume_dir`).
* `--log_level` *(str)*: Logging threshold: `DEBUG`, `INFO`, `WARNING`, or `ERROR` (default: `INFO`).

---

### Workflow 3: HPC Cluster Batch Execution (SLURM)
To submit long-running architecture searches to an enterprise cluster or multi-GPU node (e.g., NVIDIA A100/H100), configure and submit the batch script:
```bash
cd app
sbatch run.sh
```

---

### Workflow 4: Standalone Post-Hoc Analysis

* **Retrain Champion Architecture ([`app/retrain.py`]):**
  Retrains the champion model from `best_individual.pkl` on the combined Train+Val cohorts and evaluates it on the held-out test set:
  ```bash
  cd app
  python retrain.py <RUN_ID>
  ```

* **Generate Parameter Evolution Charts ([`app/plot.py`]):**
  Generates generational distribution charts for every gene in the chromosome, saving them to `results/<RUN_ID>/figures/`:
  ```bash
  cd app
  python plot.py <RUN_ID>
  ```

* **Extract Decision Rules via CLI ([`app/rule.py`]):**
  Extracts symbolic IF-THEN rules from a completed run directory without opening the GUI:
  ```bash
  cd app
  python rule.py <RUN_ID>
  ```

---

## 8. Project Structure

```
xAutoGA/
├── README.md                  # Comprehensive academic research documentation
├── tests/
│   └── test_baseline.py       # In-memory baseline regression test suite
├── configs/
│   └── config.json            # Reference configuration profile
└── app/
    ├── main_app.py            # Headless CLI entrypoint and pipeline manager
    ├── gui.py                 # PyQt6 graphical user interface application
    ├── genetic_optimizer.py   # Genetic algorithm engine & chromosome representations
    ├── model_architectures.py # Keras multi-stream network builder & custom layers
    ├── data_handler.py        # Sliding-window slicing, caching, and validation
    ├── feature_extractor.py   # STFT spectral feature processing module
    ├── trainer.py             # Proxy model training, evaluation, and focal loss
    ├── retrain.py             # Standalone full-cohort retraining module
    ├── plot.py                # Standalone parameter distribution plotting module
    ├── rule.py                # Standalone RuleOpt explainable rule extraction module
    ├── data_loader.py         # Checkpoint deserializer and post-hoc history loader
    ├── utils.py               # Shared utility routines, callbacks, and serializers
    ├── environment.yml        # Conda environment dependency specification
    ├── launch_windows.bat     # Automated Windows launcher script
    ├── launch_linux.sh        # Automated Linux launcher script
    └── run.sh                 # SLURM batch execution script for HPC clusters
```

---

## 9. Citation & Academic Attribution

If you utilize xAutoGA in your research, please cite the framework as follows:

```bibtex
@article{mohasel2026xautoga,
  title={xAutoGA: an automated deep learning software to educate users},
  author={Mohasel, Seyed Mojtaba and Aghaei, Alireza Afzal},
  journal={Multimedia Tools and Applications},
  volume={85},
  number={10},
  pages={791},
  year={2026},
  publisher={Springer}
}
```
