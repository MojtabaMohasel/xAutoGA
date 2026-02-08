# xAutoGA: Automated Deep Learning for Time-Series Analysis
**User Manual & Installation Guide**

## 1. What is xAutoGA?

**xAutoGA** is an advanced, automated tool designed to build Artificial Intelligence (AI) models for time-series sensor data (such as data from accelerometers, gyroscopes, or medical sensors).

Usually, creating an AI model requires deep expertise to decide: *How many layers? How big should the filters be? What is the learning rate?* xAutoGA removes this complexity by using a **Genetic Algorithm (GA)**. It mimics the process of natural evolution to "evolve" the best possible AI brain for your specific data.

### Key Capabilities:
*   **Automatic Architecture Search:** It tests thousands of combinations of Neural Networks (1D-CNNs, 2D-CNNs, LSTMs) to find the best fit.
*   **Intelligent Preprocessing:** Automatically cuts your continuous sensor data into "windows" for analysis.
*   **Hyperparameter Tuning:** Optimizes complex settings (learning rates, batch sizes) automatically.
*   **Explainable AI:** Uses a built-in Large Language Model (LLM) to analyze the results and tell you *why* certain models worked better than others (generating "Design Rules").
*   **Retraining:** Automatically trains the best model found on your full dataset for final use.

---

## 2. System Requirements

To run this application efficiently, your system requires:

1.  **Anaconda (or Miniconda):** This manages the Python environment.
2.  **NVIDIA GPU (Strongly Recommended):** The computations are heavy. Running on a CPU is possible but will be significantly slower.
3.  **OS:** Windows 10/11 or Linux (Ubuntu recommended).

---

## 3. Installation & Setup

You do not need to install Python manually. We will use **Anaconda** to create a self-contained environment.

### Step 1: Prepare the Folder
Place all the application source files (`gui.py`, `main_app.py`, `environment.yml`, etc.) into a single folder on your system.

### Step 2: Running the Application
To start the app, locate the launch script for your operating system in the folder:

*   **On Windows:** Double-click the `launch_windows.bat` file. 
*   **On Linux:** First, ensure the file has permission to run by right-clicking it and selecting "Allow executing file as program" (or use `chmod +x launch_linux.sh` in the terminal), then double-click `launch_linux.sh`.

The first time you run these files, the script will automatically detect your Anaconda installation, create a new environment named `xAutoGA`, and download all necessary libraries (TensorFlow, PyQt6, etc.). This may take several minutes depending on your internet speed. Once finished, the Graphical User Interface (GUI) will open automatically.

## 4. Input Data Format

Before using the app, your data must be in a specific format (CSV file).

The CSV file **MUST** contain these columns (in order):
1.  **Subject**: A unique ID for the person or object being recorded (e.g., "Subject1", "Subject2"). This is crucial because the app splits data so that the AI is tested on new subjects it hasn't seen before.
2.  **Sensor Data Columns**: All input features (e.g., `Acc_X`, `Acc_Y`, `Gyro_Z`).
3.  **Class**: The target you want to predict (e.g., "Walking", "Falling", "Sitting").

**Example CSV:**

| Subject | Acc_X | Acc_Y | Acc_Z | Class |
| :--- | :--- | :--- | :--- | :--- |
| Sub01 | 0.02 | 0.98 | -0.12 | Walking |
| Sub01 | 0.03 | 0.99 | -0.11 | Walking |
| Sub02 | 1.50 | 0.20 | 0.05 | Fall |

---

## 5. How to Use: Workflows

You can use xAutoGA in two ways depending on your hardware.

### Workflow A: Local PC (All-in-One)
*Best if you have a powerful laptop or desktop with a GPU.*

1.  **Launch:** Double-click `launch_windows.bat` (Windows) or `./launch_linux.sh` (Linux).
2.  **Load Data:** Go to the "General" tab and browse for your CSV file.
3.  **Configure:**
    *   **Data Split:** In the Subject Selection area, assign specific subjects to Train, Valid, and Test sets.
    *   **Genetic Algorithm:** Go to the "Genetic Algorithm" tab to set how long you want to search (Generations) and how large the population should be.
4.  **Run:** Click **"Save Config and Run New"**.
5.  **Monitor:** The "Live Monitoring" and "Live Plots" tabs will update automatically as the AI evolves.

### Workflow B: Local Config -> Remote Server
*Best if you have a regular laptop (for setup) and a powerful headless server (for calculation).*

**Important:** The calculation logic relies on complex mathematical relationships between the window size, sampling frequency, and neural network shapes. **Do not manually edit the config file.**

1.  **On your Laptop:**
    *   Open the GUI.
    *   Load your Data CSV.
    *   Set up all parameters (Window sizes, Network bounds, Subject splits) in the GUI.
    *   Click **"Save Config As..."** and save it as `config.json`.
2.  **Transfer:**
    *   Move the `config.json` file and your **Data CSV** to your server.
    *   *Note:* Ensure the file path to the CSV inside `config.json` matches the location on the server. You might need to edit the `"BASE_CSV_PATH"` line in the JSON file *only* to update the file path.
3.  **On the Server:**
    *   Ensure the environment is installed.
    *   Run the application without the GUI using the command line:
        ```bash
        conda env create -f environment.yml
        conda activate xAutoGA
        pip install "numpy==2.2.6" "ruleopt==1.1.4" "ortools==9.11.4210" "rulekit==2.1.24.2" "openai==2.6.1"
        
        python main_app.py --config config.json
        ```
    *   This will run the optimization process in the background and save results to the `results/` folder.

    
    
    
    
The next part provides an element-by-element guide to the **xAutoGA** interface. Because this application automates complex data science tasks, understanding these settings will help you achieve much higher accuracy in your sensor-based AI models.


# 1. The Configuration Panel (Left Side)

This panel is where you define the "Search Space." You are telling the AI: *"Search for the best model, but stay within these boundaries."*

## 1.1 The General Tab

This is the "Mission Control" for your data.

*   **Configuration File Line:** Shows the path to your current settings. Use **Browse** to load an existing `.json` file. Use **Save Config As** to export your setup before moving it to a server.

*   **Data (CSV) File:** This is the most important input. When you select a file, the app performs a **Deep Scan**.

    *   **Data Preview Table:** Immediately shows you the first 100 rows of your data so you can verify the columns are correct.
    
    *   **Dataset Information:** Summarizes how many rows, columns, and unique classes the app found.
*   **Results Directory:** The root folder where all your experiments are saved. Each run gets its own sub-folder to prevent overwriting.
*   **Dataname Prefix:** A name to identify the run (e.g., `Patient_Monitoring_Alpha`).
*   **Sampling Frequency (FS):** Crucial for windowing. If your sensor records 100 times a second, set this to 100. If this is wrong, the "Window Size in Seconds" calculation will be completely incorrect.
*   **Subject Selection Frame:** 
    *   The app lists every unique person (Subject) found in your data. 
    *   **Train:** Data used to teach the AI.
    *   **Validation:** Data used to "check the AI's homework" during evolution to see which architecture is winning.
    *   **Test:** The "Final Exam." This data is hidden from the AI until the very end to prove it actually works on new people.
*   **Live Class Distribution Preview:** A color-coded dashboard at the bottom.
    *   **Blue Bars:** Sufficient data for this class.
    *   **Orange Bars:** Warning—this class is rare (imbalanced). The AI might struggle to learn it.
    *   **Red Bars:** Error—this class is missing from that split. **The app will block you from running** because a model cannot be trained or tested if a class is missing.

## 1.2 The Genetic Algorithm (GA) Tab
This controls the "Evolutionary Engine."

*   **Optimization Metric:** 
    *   *F1-Score (Macro):* Recommended. It values the "Fall" class as much as the "Walking" class, even if one is rarer.
    *   *Accuracy:* Only use if you have the exact same amount of data for every class.
*   **Population Size:** How many different AI models exist in each generation. A size of 50 means 50 different "brains" are competing.
*   **Generations:** How many "years" of evolution. 50–100 generations usually allow the AI to find a very strong architecture.
*   **Trials per Evaluation:** Because training a neural network involves some randomness, setting this to 2 or 3 trains the same model multiple times and averages the score for higher reliability.
*   **Epochs per Trial:** How many times a model sees the data during its "fitness test." 25–50 is usually enough to see if a model is "smart" or "dumb."
*   **Mutation & Crossover:** 
    *   *Crossover:* The probability that two "parent" models swap layers to create a "child."
    *   *Mutation:* The probability that a layer randomly changes (e.g., a filter size changes from 32 to 64). This prevents the AI from getting stuck in a "creative rut."
*   **Dev Ratio:** To speed up evolution, setting this to 0.1 tells the app to only use 10% of the training data for the "fitness tests." This makes the evolution 10x faster.
*   **Active Model Streams:** 
    *   *1D CNN:* For raw time-series patterns.
    *   *2D CNN:* Converts data to images (spectrograms) to look for frequency patterns.
    *   *LSTM:* Uses "memory" to track long-term trends in the data.

## 1.3 The Preprocessing Tab
*   **Window Size Options:** You can add multiple sizes (e.g., 1.0s, 2.5s, 5.0s). The GA will evolve to find which "look-back" window is best for your specific movement.
*   **Overlap Ratio:** 0.5 means windows overlap by 50%. Higher overlap = more training data, but slower processing.
*   **Initial Nperseg Divisor:** Controls the resolution of the 2D-CNN spectrograms. A higher number creates "sharper" images for the AI to look at.

## 1.4 The Network Structure Tab

This defines the **Search Space**. For every parameter, you set a **Min** and **Max**.

*   **N_Blocks:** The maximum number of layers the AI can stack.
*   **Convolutional Bounds:** Ranges for Filters (how many features to find), Kernel Size (how wide the "eyes" of the AI are), and Activation functions (the "logic" of the neuron).
*   **Batch Normalization (Use BN):** A toggle. If allowed, the GA will decide if adding BN helps stabilize the training.
*   **Pooling Layers:** Helps the AI "summarize" data. You can allow the AI to choose between Max Pooling and Average Pooling.
*   **Learning Rate Bounds:** The most sensitive setting in AI. The GA will hunt for the perfect speed (e.g., between 0.0001 and 0.01) to update the model weights.

---

# 2. The Dashboard (Right Side)

## 2.1 Log Output Tab
*   A scrolling terminal that uses **Syntax Highlighting**.
*   **Blue Headers:** Mark the start of a new generation.
*   **Green Text:** Highlights when a new "All-Time Best" model is found.
*   **Red Text:** Highlights errors (e.g., GPU memory full or CSV file corrupted).

## 2.2 Live Monitoring Tab
This is your real-time performance cockpit.

*   **KPI Section:** 
    *   *Initial Best:* The score of the best model in Generation 1.
    *   *Current Best:* The score of the champion model right now.
    *   *Improvement:* The percentage gain achieved through evolution.
*   **Performance Metrics:** Shows a "Classification Report" (Precision, Recall, F1) for the current champion.
*   **Confusion Matrix:** A live heatmap. If the "Fall" class is often being predicted as "Walking," you will see it here immediately.
*   **Architecture Summary:** Shows the raw code-structure of the current leading model.

## 2.3 Live Plots Tab
*   **Fitness Progress:** A graph showing the F1-score over generations. You want to see this line climbing steadily.
*   **Archive Checkpoints:** The app saves a "photo" of the best model every few minutes. These are displayed here visually.

## 2.4 Design Rules Tab
This is the "Brain" of the explainability system.

*   **Extract Rules Button:** Runs a logic engine (RuleKit) to find IF-THEN patterns. Example: *IF (Window > 3s) AND (Filters > 64) THEN Performance is HIGH.*
*   **Synthesize Design Heuristics:** Connects to a local LLM (like LM Studio). It takes the raw math rules and writes a plain-English report for a human researcher.
*   **Chat Interface:** A built-in chat box where you can ask the AI questions about your experiment results.

---

# 3. Bottom Action Buttons

*   **🚀 Save Config and Run New:**
    1. Validates your subject splits.
    2. Checks if your GPU is ready.
    3. Saves the `.json` config.
    4. Launches the `main_app.py` process.
*   **▶️ Resume Previous Run:** If your power went out or you paused the work, select the folder. The app loads the `ga_checkpoint.pkl` and starts exactly where it left off.
*   **📂 Load Run for Analysis:** Use this to open an old project. It populates the entire GUI with that project's settings and results so you can study them.
*   **⏹️ Stop Process:** Sends a "Soft Kill" signal. It allows the current individual to finish training before saving and closing, ensuring your data isn't corrupted.
*   **🚀 Retrain Best Model:** The GA finds the architecture using only a portion of data to save time. **Always click this after the GA finishes.** It takes the "Grand Champion" architecture and trains it on 100% of the training data for the best possible final result.
