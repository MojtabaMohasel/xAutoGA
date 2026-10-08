import datetime
import json
import logging
import os
import time
from typing import Any, Dict, List, Union
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import Callback
from typeguard import typechecked


@tf.keras.utils.register_keras_serializable(package="xAutoGA")
class TimeStopping(Callback):
    """
    Keras training callback that terminates training after a fixed elapsed duration.

    Prevents individual trial evaluations from hanging or exceeding execution limits
    during automated neural architecture search.

    Attributes:
        seconds (int): Maximum allowable training duration in seconds.
        verbose (int): Verbosity mode (0 = silent, 1 = log message on timeout).
        stopping_time (float): Monotonic epoch timestamp marking termination cutoff.
        stopped_epoch (int): Index of the epoch during which timeout was triggered.
    """

    @typechecked
    def __init__(self, seconds: int = 86400, verbose: int = 0):
        """
        Initializes the TimeStopping callback.

        Input:
            seconds (int): Maximum training duration in seconds allowed before cutoff (default: 86400).
            verbose (int): Verbosity level (0 = silent, 1 = log message on timeout).

        Processing:
            - Stores timeout limit and initializes stopped_epoch indicator to None.

        Output:
            None: Instantiates callback.

        Subsequent Stage:
            - Passed into model.fit(callbacks=[...]) in ModelTrainer.train_and_evaluate().
        """
        super().__init__()
        self.seconds = seconds
        self.verbose = verbose
        self.stopped_epoch = None

    def on_train_begin(self, logs: Dict[str, Any] = None):
        """
        Initializes timeout deadline timestamp at the commencement of model training.

        Input:
            logs (Dict[str, Any], optional): Dictionary of training logs from Keras backend.

        Processing:
            - Calculates stopping_time = current_unix_timestamp + self.seconds.

        Output:
            None.

        Subsequent Stage:
            - Queried at the end of each training epoch to test elapsed duration.
        """
        self.stopping_time = time.time() + self.seconds

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any] = None):
        """
        Evaluates elapsed training wall-clock time at the conclusion of each epoch.

        Input:
            epoch (int): 0-indexed current epoch number.
            logs (Dict[str, Any], optional): Metrics dictionary for the current epoch.

        Processing:
            - Compares current time with target stopping_time deadline.
            - If timeout exceeded, sets self.model.stop_training = True and records stopped_epoch.

        Output:
            None.

        Subsequent Stage:
            - Prompts Keras training loop to immediately break and restore best model weights.
        """
        if time.time() >= self.stopping_time:
            self.model.stop_training = True
            self.stopped_epoch = epoch

    def on_train_end(self, logs: Dict[str, Any] = None):
        """
        Outputs diagnostic notification if training was halted due to timeout expiration.

        Input:
            logs (Dict[str, Any], optional): Metrics dictionary at the end of training.

        Processing:
            - If stopped_epoch was set and verbose > 0, formats and prints timeout event notice.

        Output:
            None.

        Subsequent Stage:
            - Informs user/logger why training stopped before reaching max epochs.
        """
        if self.stopped_epoch is not None and self.verbose > 0:
            formatted_time = datetime.timedelta(seconds=self.seconds)
            msg = "Timed stopping at epoch {} after training for {}".format(
                self.stopped_epoch + 1, formatted_time
            )
            print(msg)

    def get_config(self) -> Dict[str, Any]:
        """
        Returns serializable configuration dictionary for Keras callback persistence.

        Input:
            None.

        Processing:
            - Merges base Keras callback config with 'seconds' and 'verbose' attributes.

        Output:
            Dict[str, Any]: Dictionary containing callback configuration.

        Subsequent Stage:
            - Enables native Keras model serialization and reconstruction from saved artifacts.
        """
        config = {
            "seconds": self.seconds,
            "verbose": self.verbose,
        }
        base_config = super().get_config()
        return {**base_config, **config}


def get_timestamp() -> str:
    """
    Generates a standardized date-time timestamp string.

    Input:
        None.

    Processing:
        - Formats current system datetime as 'YYYYMMDD-HHMMSS'.

    Output:
        str: Standardized timestamp string.

    Subsequent Stage:
        - Used to construct unique run directory names and timestamped result files.
    """
    return datetime.datetime.now().strftime('%Y%m%d-%H%M%S')


def setup_logger(run_dir: str, prefix: str, level: int = logging.INFO) -> logging.Logger:
    """
    Configures a dual-stream logger writing synchronously to a persistent disk file and standard output.

    Input:
        run_dir (str): Run directory path where the log file is written.
        prefix (str): Identifying filename prefix and logger handle name.
        level (int, optional): Minimum logging threshold (default: logging.INFO).

    Processing:
        1. Ensures the target run_dir exists on disk.
        2. Configures a FileHandler directing logs to <run_dir>/<prefix>.log.
        3. Configures a StreamHandler directing logs to the standard output console.
        4. Applies a standard timestamped logging formatter.
        5. Queries TensorFlow for GPU accelerators (tf.config.list_physical_devices('GPU'))
           and logs TensorFlow version and hardware availability diagnostics.

    Output:
        logging.Logger: Fully configured logger instance.

    Subsequent Stage:
        - Used across all modules for console and file logging throughout the pipeline.
    """
    os.makedirs(run_dir, exist_ok=True)

    log_filename = f"{prefix}.log"
    log_filepath = os.path.join(run_dir, log_filename)

    logger = logging.getLogger(prefix)
    logger.setLevel(level)

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(filename)s - %(levelname)s - %(message)s'
    )

    # File handler: captures all logs to persistent run directory
    fh = logging.FileHandler(log_filepath)
    fh.setLevel(level)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Console stream handler: displays real-time messages to standard output
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # Hardware accelerator diagnostics
    gpu_devices = tf.config.list_physical_devices('GPU')
    logger.info(f"TensorFlow version: {tf.__version__}")
    logger.info(f"Available GPUs: {gpu_devices}")
    if not gpu_devices:
        logger.warning("No GPU detected by TensorFlow. Running on CPU will be slow.")

    return logger


def calculate_mode(y_values: Union[List, np.ndarray]) -> Any:
    """
    Calculates the statistical mode (most frequent value) of a sequence of target labels.

    Input:
        y_values (Union[List, np.ndarray]): Sequence of class labels across consecutive timestamps.

    Processing:
        1. Casts input sequence to a 1D NumPy array if not already one.
        2. Raises ValueError if array is empty.
        3. Computes unique values and their occurrence counts via np.unique(..., return_counts=True).
        4. Selects the element with the maximum frequency using argmax().

    Output:
        Any: Modal class label representing the dominant activity during the window.

    Subsequent Stage:
        - In DataHandler._generate_windows_for_subject(): Used to assign a single discrete ground-truth
          activity label to a multi-sample time-series window segment.
    """
    if not isinstance(y_values, np.ndarray):
        y_values = np.array(y_values)
    if y_values.size == 0:
        raise ValueError('y_values should at least has one value but its size is zero.')

    values, counts = np.unique(y_values, return_counts=True)
    return values[np.argmax(counts)]


def save_model_and_params(
    model: tf.keras.Model,
    model_name: str,
    params_dict: Dict[str, Any],
    base_dir: str = "best_models"
) -> None:
    """
    Persists a trained Keras model and its associated hyperparameters to disk.

    Input:
        model (tf.keras.Model): Trained Keras model instance.
        model_name (str): Identifying filename prefix.
        params_dict (Dict[str, Any]): Dictionary of hyperparameter and evaluation settings.
        base_dir (str, optional): Target output directory (default: 'best_models').

    Processing:
        1. Ensures base_dir directory exists on disk.
        2. Generates execution timestamp.
        3. Serializes Keras model weights and architecture in standard Keras v3 .keras format.
        4. Recursively converts NumPy scalar types and arrays to native Python primitives via convert_numpy_to_list().
        5. Serializes sanitized hyperparameter dictionary to an indented JSON file.

    Output:
        None: Creates <model_name>_<timestamp>.keras and <model_name>_params_<timestamp>.json files.

    Subsequent Stage:
        - Enables reproducibility, offline inference, and model deployment from saved checkpoints.
    """
    os.makedirs(base_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    # Serialize Keras model weights and topology
    model_filename = f"{model_name}_{timestamp}.keras"
    model_filepath = os.path.join(base_dir, model_filename)
    model.save(model_filepath)
    print(f"Saved Keras model to {model_filepath}")

    # Recursive converter for JSON-incompatible NumPy types
    params_filename = f"{model_name}_params_{timestamp}.json"
    params_filepath = os.path.join(base_dir, params_filename)

    def convert_numpy_to_list(item: Any) -> Any:
        """
        Recursively sanitizes NumPy arrays and scalars into JSON-serializable Python data structures.

        Input:
            item (Any): Item or data container to sanitize.

        Processing:
            - Converts NumPy ndarray to list.
            - Converts NumPy scalar types (int32, int64, float32, float64) to native Python int/float.
            - Recursively processes nested dictionaries and lists.

        Output:
            Any: JSON-safe equivalent data structure.

        Subsequent Stage:
            - Serialized directly via json.dump().
        """
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, (np.int32, np.int64, np.float32, np.float64)):
            return item.item()
        if isinstance(item, dict):
            return {k: convert_numpy_to_list(v) for k, v in item.items()}
        if isinstance(item, list):
            return [convert_numpy_to_list(i) for i in item]
        return item

    json_safe_params = convert_numpy_to_list(params_dict)
    with open(params_filepath, 'w') as f:
        json.dump(json_safe_params, f, indent=4)
    print(f"Saved model parameters to {params_filepath}")
