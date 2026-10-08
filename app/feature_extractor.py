import numpy as np
from scipy.signal import stft


class FeatureExtractor:
    """
    Signal processing module for computing time-frequency feature representations.

    Transforms raw multi-channel time-series window slices into 2D magnitude
    spectrograms using the Short-Time Fourier Transform (STFT). The generated
    representations are utilized as input tensors for the 2D-CNN model stream.
    """

    def __init__(self, config, logger):
        """
        Initializes the FeatureExtractor module.

        Input:
            config (types.SimpleNamespace): Global configuration namespace containing preprocessing parameters.
            logger (logging.Logger): Logger instance for tracking signal transformation status and warnings.

        Processing:
            - Attaches config and logger instances to self attributes.

        Output:
            None: Instantiates FeatureExtractor object.

        Subsequent Stage:
            - Used in DataHandler.generate_and_cache_datasets() to compute spectral feature matrices.
        """
        self.config = config
        self.logger = logger

    def compute_stft_features(self, X_time_data: np.ndarray, fs: float, nperseg: int) -> np.ndarray:
        """
        Computes Short-Time Fourier Transform (STFT) magnitude spectrograms for multi-channel temporal windows.

        Input:
            X_time_data (np.ndarray): 3D temporal sensor tensor of shape (num_windows, window_samples, num_features).
            fs (float): Sensor sampling frequency in Hertz (Hz).
            nperseg (int): Segment window length in samples for FFT calculation.

        Processing:
            1. Validates input tensor dimensionality and non-emptiness; sets nperseg to 1 if <= 0.
            2. Iterates over all segmented temporal windows and independent sensor channels.
            3. Zero-pads temporal signals if their length is shorter than the requested nperseg FFT segment.
            4. Computes complex Short-Time Fourier Transform Zxx via scipy.signal.stft:
               X(m, omega) = sum_{n} x[n] w[n - m] e^{-j omega n}.
            5. Extracts magnitude spectrogram |Zxx| = sqrt(Re^2 + Im^2).
            6. Stacks channel spectrograms into tensor of shape (num_windows, num_features, freq_bins, time_steps).
            7. Transposes axes to TensorFlow standard 2D image format (num_windows, freq_bins, time_steps, num_features).
            8. Replaces any unexpected NaN/Inf values with 0.0 using np.nan_to_num().

        Output:
            np.ndarray: 4D magnitude spectrogram tensor of shape (num_windows, freq_bins, time_steps, num_features).
            Returns an empty array of shape (0, 1, 1, num_features) if input is empty.

        Subsequent Stage:
            - Cached into .npz archives as X_freq_train, X_freq_valid, X_freq_test, X_freq_dev.
            - Fed directly into the 2D-CNN stream branch (Input shape: (freq_bins, time_steps, num_features)).
        """
        if X_time_data.ndim != 3 or X_time_data.shape[0] == 0:
            self.logger.warning(
                f"STFT input X_time_data is empty or has incorrect dimensions: {X_time_data.shape}. Returning empty array."
            )
            channels = X_time_data.shape[2] if X_time_data.ndim == 3 and X_time_data.shape[2] > 0 else 1
            return np.array([]).reshape(0, 1, 1, channels)

        if nperseg <= 0:
            self.logger.warning(
                f"Received nperseg ({nperseg}) for STFT is not positive. Setting to 1. This may affect STFT quality."
            )
            nperseg = 1

        self.logger.info(f"Computing STFT with fs={fs}, nperseg={nperseg} (received directly)")

        num_total_windows, _, num_features = X_time_data.shape
        all_stft_results = []

        for i in range(num_total_windows):
            window_spectrograms = []
            for feature_idx in range(num_features):
                signal_slice = X_time_data[i, :, feature_idx]

                # Zero-pad signal slice if shorter than the requested STFT segment length
                if len(signal_slice) < nperseg:
                    self.logger.warning(
                        f"Signal slice length {len(signal_slice)} < nperseg {nperseg} for window {i}, feature {feature_idx}. Padding with zeros."
                    )
                    padding_length = nperseg - len(signal_slice)
                    signal_slice = np.pad(signal_slice, (0, padding_length), 'constant')

                # Compute discrete Short-Time Fourier Transform
                _, _, Zxx = stft(signal_slice, fs=fs, nperseg=nperseg)
                window_spectrograms.append(np.abs(Zxx))

            # Stack along channels: shape (num_features, freq_bins, time_steps)
            stacked_spectrograms = np.stack(window_spectrograms, axis=0)
            all_stft_results.append(stacked_spectrograms)

        if not all_stft_results:
            self.logger.warning("STFT computation resulted in no data.")
            num_features = X_time_data.shape[2] if X_time_data.ndim == 3 else 1
            return np.array([]).reshape(0, 1, 1, num_features)

        # Transpose from (N, channels, freq, time) to standard Conv2D format: (N, freq, time, channels)
        final_stft_array = np.array(all_stft_results)
        final_stft_array = final_stft_array.transpose(0, 2, 3, 1)

        # Sanitize any unexpected non-finite values
        final_stft_array = np.nan_to_num(final_stft_array.astype(float), nan=0.0)

        self.logger.info(f"STFT computation complete. Output shape: {final_stft_array.shape}")
        return final_stft_array
