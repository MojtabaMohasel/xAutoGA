import os
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from feature_extractor import FeatureExtractor
from utils import calculate_mode


class DataHandler:
    """
    Data management and preprocessing engine for multi-subject time-series sensor data.

    Handles CSV dataset ingestion, label factorizing, subject-independent data
    partitioning (Train/Validation/Test), sliding window segmentation with overlap,
    and pre-computation/caching of multi-stream datasets (temporal and STFT spectrograms).

    Attributes:
        csv_filepath (str): Path to the source raw CSV dataset.
        config: Configuration namespace containing preprocessing settings.
        logger: Logger instance for progress and diagnostic reporting.
        raw_df (Optional[pd.DataFrame]): Raw tabular dataset loaded from CSV.
        processed_df (Optional[pd.DataFrame]): Dataset with factorized integer class labels.
        num_classes (int): Total number of unique target classes discovered.
        class_labels (Optional[np.ndarray]): Original string labels indexed by encoded class ID.
    """

    def __init__(self, csv_filepath: str, config: Any, logger: Any):
        """
        Initializes the DataHandler instance.

        Input:
            csv_filepath (str): Path to raw CSV time-series sensor file.
            config (types.SimpleNamespace): Global run configuration.
            logger (logging.Logger): Logger instance for tracking progress.

        Processing:
            - Stores dataset path, configuration, and logger references.
            - Initializes raw_df, processed_df, num_classes, and class_labels to empty placeholders.

        Output:
            None: Instantiates DataHandler object.

        Subsequent Stage:
            - Used in main_app.py to execute load_data() and generate_and_cache_datasets().
        """
        self.csv_filepath = csv_filepath
        self.config = config
        self.logger = logger
        self.raw_df = None
        self.processed_df = None
        self.num_classes = 0
        self.class_labels = None

    def load_data(self) -> None:
        """
        Loads tabular sensor recordings from CSV and harmonizes column schema.

        Input:
            None (reads self.csv_filepath).

        Processing:
            1. Reads CSV into pandas DataFrame via pd.read_csv().
            2. Replaces missing values (NaN) with 0.0.
            3. Standardizes activity target column name to 'Class' (renaming 'LABEL' if present).
            4. Discovers Subject column ('Subject', 'Participant', or 'ID') and casts to string.
            5. Logs loaded data dimensions and validates presence of essential fields.

        Output:
            None: Stores loaded tabular data in self.raw_df.

        Subsequent Stage:
            - In DataHandler: Preceded by preprocess_labels() to factorize class names into integer IDs.
        """
        self.logger.info(f"Loading data from {self.csv_filepath}")
        try:
            self.raw_df = pd.read_csv(self.csv_filepath)
            self.raw_df = self.raw_df.fillna(0)

            if "LABEL" in self.raw_df.columns and "Class" not in self.raw_df.columns:
                self.raw_df["Class"] = self.raw_df["LABEL"]
                self.raw_df = self.raw_df.drop("LABEL", axis=1)
            if "Subject" not in self.raw_df.columns:
                if 'Participant' in self.raw_df.columns:
                    self.raw_df['Subject'] = self.raw_df['Participant']
                elif 'ID' in self.raw_df.columns:
                    self.raw_df['Subject'] = self.raw_df['ID']
                else:
                    self.logger.error("Subject column not found and cannot be inferred.")
                    raise ValueError("Subject column ('Subject', 'Participant', 'ID') not found in CSV.")
            self.raw_df['Subject'] = self.raw_df['Subject'].astype(str)
            self.logger.info(f"Data loaded successfully. Shape: {self.raw_df.shape}")
        except FileNotFoundError:
            self.logger.error(f"CSV file not found at {self.csv_filepath}")
            raise
        except Exception as e:
            self.logger.error(f"Error loading CSV: {e}")
            raise

    def preprocess_labels(self) -> None:
        """
        Encodes target activity class strings into zero-indexed contiguous integer identifiers.

        Input:
            None (reads self.raw_df).

        Processing:
            1. Verifies self.raw_df is loaded.
            2. Preserves original label strings in 'Class_original'.
            3. Fits sklearn.preprocessing.LabelEncoder to map unique classes to integers 0 .. (C - 1).
            4. Stores ordered string labels in self.class_labels and class count in self.num_classes.

        Output:
            None: Populates self.processed_df, self.class_labels, and self.num_classes.

        Subsequent Stage:
            - Used in apply_windowing_to_subjects() and passed to ChromosomeHelper to size class weight genes.
        """
        if self.raw_df is None:
            self.logger.error("Data not loaded. Call load_data() first.")
            raise ValueError("Data not loaded.")

        self.logger.info("Preprocessing labels (factorizing 'Class' column)")
        self.processed_df = self.raw_df.copy()
        self.processed_df['Class'] = self.processed_df['Class'].astype(str)

        self.processed_df["Class_original"] = self.processed_df["Class"]

        label_encoder = LabelEncoder()
        self.processed_df["Class"] = label_encoder.fit_transform(self.processed_df["Class"])
        self.class_labels = label_encoder.classes_
        self.num_classes = len(self.class_labels)
        self.logger.info(f"Factorized 'Class' into {self.num_classes} classes.")
        self.logger.info(f"Class mapping: {list(enumerate(self.class_labels))}")

    def _generate_windows_for_subject(
        self, subject_df: pd.DataFrame, window_samples: int, overlap_samples: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segments a single subject's continuous sensor recordings into sliding temporal windows.

        Input:
            subject_df (pd.DataFrame): Dataframe containing sensor signals for a single subject.
            window_samples (int): Length of each window in discrete sample counts (win_size_s * fs).
            overlap_samples (int): Number of overlapping sample points between consecutive windows.

        Processing:
            1. Isolates numerical sensor feature columns by dropping 'Subject' and 'Class' columns.
            2. Calculates stride = window_samples - overlap_samples.
            3. Slices temporal sensor array with step size equal to stride.
            4. Assigns discrete window class label by computing the statistical mode (calculate_mode)
               over all sample points inside the window.

        Output:
            Tuple[np.ndarray, np.ndarray]:
                - X_windowed (np.ndarray): 3D temporal tensor of shape (num_windows, window_samples, num_features).
                - y_windowed (np.ndarray): 1D array of modal activity class labels of shape (num_windows,).

        Subsequent Stage:
            - In apply_windowing_to_subjects(): Window arrays from multiple subjects are vertically stacked.
        """
        feature_columns = [col for col in subject_df.columns if col not in ['Subject', 'Class', 'Class_original']]
        X_data = subject_df[feature_columns].values
        Y_data = subject_df["Class"].values

        X_windowed, y_windowed = [], []

        stride = window_samples - overlap_samples
        if stride <= 0:
            self.logger.warning(f"Stride ({stride}) is not positive. Windowing may produce unexpected results or errors.")
            stride = 1

        for i in range(0, len(X_data) - window_samples + 1, stride):
            window_x = X_data[i : i + window_samples]
            window_y_segment = Y_data[i : i + window_samples]

            X_windowed.append(window_x)
            y_windowed.append(calculate_mode(window_y_segment))

        if not X_windowed:
            return np.array([]).reshape(0, window_samples, X_data.shape[1] if X_data.ndim > 1 else 0), np.array([])

        return np.array(X_windowed), np.array(y_windowed)

    def apply_windowing_to_subjects(
        self, subjects_list: List[str], window_samples: int, overlap_samples: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segments and stacks temporal sliding windows across a designated list of subjects with random shuffling.

        Input:
            subjects_list (List[str]): List of subject identifiers belonging to a specific split.
            window_samples (int): Window duration in discrete samples.
            overlap_samples (int): Inter-window sample overlap count.

        Processing:
            1. Verifies that processed_df is loaded and factorized.
            2. Iterates over unique subject IDs, filtering rows where Subject == subject_id.
            3. Calls _generate_windows_for_subject() for each subject to obtain windows and modal labels.
            4. Vertically stacks windows across all subjects into final_X and final_y.
            5. Applies in-place shuffling using np.random.shuffle(indices) to break temporal subject sequence order.

        Output:
            Tuple[np.ndarray, np.ndarray]:
                - final_X (np.ndarray): 3D temporal sensor tensor of shape (total_windows, window_samples, num_features).
                - final_y (np.ndarray): 2D column vector of ground-truth integer labels of shape (total_windows, 1).

        Subsequent Stage:
            - In get_data_splits() and generate_and_cache_datasets(): Segments Train, Validation, and Test cohorts.
        """
        if self.processed_df is None:
            self.logger.error("Data not preprocessed. Call preprocess_labels() first.")
            raise ValueError("Data not preprocessed.")

        all_X_windowed, all_y_windowed = [], []
        self.logger.info(f"Applying windowing: {window_samples} samples, {overlap_samples} overlap ({((overlap_samples/window_samples)*100):.1f}%).")

        for subject_id in np.unique(subjects_list):
            subject_df = self.processed_df[self.processed_df["Subject"] == subject_id]
            if subject_df.empty:
                self.logger.warning(f"No data found for subject {subject_id}. Skipping.")
                continue

            X_subj, y_subj = self._generate_windows_for_subject(subject_df, window_samples, overlap_samples)
            
            if X_subj.size > 0:
                all_X_windowed.append(X_subj)
                all_y_windowed.append(y_subj)
                self.logger.info(f"Subject {subject_id}: Generated {X_subj.shape[0]} windows of shape {X_subj.shape[1:]}")
            else:
                self.logger.warning(f"Subject {subject_id}: No windows generated.")
        
        if not all_X_windowed:
            self.logger.warning("No windows generated for any specified subjects.")

            feature_cols = [col for col in self.processed_df.columns if col not in ['Subject', 'Class', 'Class_original']]
            num_features = len(feature_cols)
            return np.array([]).reshape(0, window_samples, num_features), np.array([])


        final_X = np.vstack(all_X_windowed)
        final_y = np.hstack(all_y_windowed).reshape(-1, 1)
        



        indices = np.arange(final_X.shape[0])
        np.random.shuffle(indices)
        final_X = final_X[indices]
        final_y = final_y[indices]

        self.logger.info(f"Total windows generated for {len(subjects_list)} subjects: {final_X.shape[0]}")
        return final_X, final_y

    def get_data_splits(
        self, train_subjects: List[str], valid_subjects: List[str], test_subjects: List[str],
        window_duration_seconds: float, overlap_ratio: float, fs: float
    ) -> Dict[str, Any]:
        """
        Generates in-memory partitioned dataset dictionaries across Train, Validation, and Test splits.

        Input:
            train_subjects (List[str]): Subject IDs designated for model training.
            valid_subjects (List[str]): Subject IDs designated for hyperparameter validation.
            test_subjects (List[str]): Subject IDs held out for unseen testing.
            window_duration_seconds (float): Window duration in seconds.
            overlap_ratio (float): Inter-window overlap fraction (e.g. 0.5 for 50%).
            fs (float): Sensor sampling frequency in Hz.

        Processing:
            1. Computes window_samples = int(window_duration_seconds * fs) and overlap_samples.
            2. Applies apply_windowing_to_subjects() independently to train, validation, and test cohorts.
            3. Sanitizes numerical float features via np.nan_to_num(..., nan=0.0).
            4. Casts labels to integer arrays.

        Output:
            Dict[str, Any]: Partitioned dictionary containing:
                - "X_time_train", "y_train"
                - "X_time_valid", "y_valid"
                - "X_time_test", "y_test"
                - "num_classes", "class_labels", "window_samples"

        Subsequent Stage:
            - Consumed by ModelTrainer for direct in-memory evaluation.
        """
        window_samples = int(window_duration_seconds * fs)
        overlap_samples = int(window_samples * overlap_ratio)

        self.logger.info(f"Preparing data splits using window_samples={window_samples}, overlap_samples={overlap_samples}")

        X_train, y_train = self.apply_windowing_to_subjects(train_subjects, window_samples, overlap_samples)
        X_valid, y_valid = self.apply_windowing_to_subjects(valid_subjects, window_samples, overlap_samples)
        X_test, y_test = self.apply_windowing_to_subjects(test_subjects, window_samples, overlap_samples)
        

        X_train = np.nan_to_num(X_train.astype(float), nan=0.0)
        X_valid = np.nan_to_num(X_valid.astype(float), nan=0.0)
        X_test = np.nan_to_num(X_test.astype(float), nan=0.0)

        y_train = y_train.astype(int)
        y_valid = y_valid.astype(int)
        y_test = y_test.astype(int)
        
        return {
            "X_time_train": X_train, "y_train": y_train,
            "X_time_valid": X_valid, "y_valid": y_valid,
            "X_time_test": X_test, "y_test": y_test,
            "num_classes": self.num_classes,
            "class_labels": self.class_labels,
            "window_samples": window_samples
        }

    def generate_and_cache_datasets(
        self, window_size_options: List[float], overlap_ratio_options: List[float],
        fs: float, cache_dir: str, train_subjects: List[str], valid_subjects: List[str],
        test_subjects: List[str]
    ) -> None:
        """
        Pre-computes and caches multi-stream datasets (.npz) for all window size and overlap permutations.

        Input:
            window_size_options (List[float]): Search space options for window duration in seconds.
            overlap_ratio_options (List[float]): Search space options for overlap ratios (e.g. [0.25, 0.5, 0.75]).
            fs (float): Sensor sampling frequency in Hz.
            cache_dir (str): Disk folder where compressed .npz archives are saved.
            train_subjects (List[str]): Subject IDs for training partition.
            valid_subjects (List[str]): Subject IDs for validation partition.
            test_subjects (List[str]): Subject IDs for test partition.

        Processing:
            1. Creates cache_dir directory if it does not exist.
            2. Iterates over all Cartesian pairs of (window_size, overlap_ratio).
            3. Checks if pre-computed file <prefix>_ws_<size>s_ol_<overlap>.npz already exists; skips if present.
            4. Segments Train, Validation, and Test cohorts using apply_windowing_to_subjects().
            5. Samples a deterministic development partition (X_time_dev, y_dev) using fixed random seed (42) and DEV_RATIO.
            6. Computes 2D STFT spectrogram features across all splits via FeatureExtractor.compute_stft_features().
            7. Packages all 1D time and 2D frequency tensors into a compressed NumPy archive via np.savez_compressed().

        Output:
            None: Writes compressed dataset archives (<prefix>_ws_*s_ol_*.npz) into cache_dir.

        Subsequent Stage:
            - Deserialized rapidly on demand during GA fitness evaluation and final retraining,
              completely eliminating redundant windowing and STFT computations during search.
        """
        self.logger.info(f"--- Starting Pre-generation and Caching of Datasets into '{cache_dir}'  ---")
        os.makedirs(cache_dir, exist_ok=True)
        if self.processed_df is None:
            self.logger.error("Data not preprocessed. Call preprocess_labels() first.")
            raise ValueError("Data not preprocessed.")

        for win_size_s in window_size_options:
            for overlap_r in overlap_ratio_options:
                window_samples = int(win_size_s * fs)
                overlap_samples = int(window_samples * overlap_r)

                filename = f"{self.config.general.DATANAME_PREFIX}_ws_{win_size_s}s_ol_{overlap_r}.npz"
                filepath = os.path.join(cache_dir, filename)

                if os.path.exists(filepath):
                    self.logger.info(f"Dataset already exists, skipping: {filename}")
                    continue

                self.logger.info(f"Generating dataset for ws={win_size_s}s, ol={overlap_r}...")


                X_train, y_train = self.apply_windowing_to_subjects(train_subjects, window_samples, overlap_samples)
                X_valid, y_valid = self.apply_windowing_to_subjects(valid_subjects, window_samples, overlap_samples)
                X_test, y_test = self.apply_windowing_to_subjects(test_subjects, window_samples, overlap_samples)


                n_train = X_train.shape[0]
                dev_ratio = self.config.ga.DEV_RATIO
                n_dev = int(n_train * dev_ratio)

                if n_dev == 0 and n_train > 0:
                    n_dev = 1


                np.random.seed(42)
                dev_indices = np.random.choice(n_train, size=n_dev, replace=False) if n_train > 0 else []

                X_time_dev = X_train[dev_indices]
                y_dev = y_train[dev_indices]
                self.logger.info(f"Created a fixed dev set with {X_time_dev.shape[0]} samples.")



                feature_extractor = FeatureExtractor(self.config, self.logger)
                nperseg = window_samples // self.config.data_preprocessing.INITIAL_NPERSEG_DIVISOR

                X_freq_train = feature_extractor.compute_stft_features(X_train, fs, nperseg)
                X_freq_valid = feature_extractor.compute_stft_features(X_valid, fs, nperseg)
                X_freq_test = feature_extractor.compute_stft_features(X_test, fs, nperseg)
                X_freq_dev = feature_extractor.compute_stft_features(X_time_dev, fs, nperseg)


                np.savez_compressed(
                    filepath,
                    X_time_train=np.nan_to_num(X_train.astype(float), nan=0.0), y_train=y_train.astype(int),
                    X_time_valid=np.nan_to_num(X_valid.astype(float), nan=0.0), y_valid=y_valid.astype(int),
                    X_time_test=np.nan_to_num(X_test.astype(float), nan=0.0), y_test=y_test.astype(int),
                    X_time_dev=np.nan_to_num(X_time_dev.astype(float), nan=0.0), y_dev=y_dev.astype(int),
                    X_freq_train=X_freq_train, X_freq_valid=X_freq_valid, X_freq_test=X_freq_test,
                    X_freq_dev=X_freq_dev,
                    num_classes=self.num_classes,
                    class_labels=self.class_labels,
                    window_samples=window_samples
                )
                self.logger.info(f"Saved dataset to {filepath}")

        self.logger.info("--- Finished Caching All Datasets ---")
