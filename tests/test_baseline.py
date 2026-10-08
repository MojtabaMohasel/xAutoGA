"""
Lightweight in-memory baseline verification test suite for xAutoGA.
This suite verifies that data windowing math, STFT feature extraction,
chromosome encoding/decoding, and dynamic neural network compilation
function identically to the baseline without writing files or running heavy compute.
"""

import sys
import os
import unittest
import numpy as np
import pandas as pd
from types import SimpleNamespace

# Ensure app directory is in sys.path
APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import utils
from data_handler import DataHandler
from feature_extractor import FeatureExtractor
from model_architectures import ModelBuilder, ConditionalPoolingLayer1D, ConditionalPoolingLayer2D
from genetic_optimizer import ChromosomeHelper
import tensorflow as tf


def create_dummy_config():
    """Constructs a minimal dummy config namespace matching xAutoGA schema."""
    config = SimpleNamespace(
        general=SimpleNamespace(
            BASE_CSV_PATH="",
            RESULTS_DIR="results",
            DATANAME_PREFIX="test_run",
            FS=100,
            TRAIN_SUBJECTS=["S1", "S2"],
            VALID_SUBJECTS=["S3"],
            TEST_SUBJECTS=["S4"]
        ),
        data_preprocessing=SimpleNamespace(
            DATA_CACHE_DIR="data_cache",
            WINDOW_SIZE_SECONDS_OPTIONS=[1.0],
            OVERLAP_RATIO_OPTIONS=[0.5],
            INITIAL_NPERSEG_DIVISOR=10
        ),
        mappings=SimpleNamespace(
            ACTIVATION_MAP=["relu", "tanh", "sigmoid", "elu", "selu"],
            PADDING_MAP={0: "valid", 1: "same"}
        ),
        network_structure=SimpleNamespace(
            N_CONV_BLOCKS_1D=2,
            N_CONV_BLOCKS_2D=2,
            N_LSTM_BLOCKS=1,
            N_MLP_BLOCKS=1,
            conv_block_bounds=SimpleNamespace(
                is_active=[0, 1],
                filters=[16, 64],
                kernel_size=[3, 5],
                activation=[0, 4],
                padding=[0, 1],
                strides=[1, 2],
                use_bn=[0, 1],
                use_pool=[0, 1],
                pool_type=[0, 1]
            ),
            post_conv_bounds=SimpleNamespace(
                global_pooling=[0, 1],
                use_dropout=[0, 1],
                dropout_rate=[0.1, 0.5]
            ),
            lstm_block_bounds=SimpleNamespace(
                is_active=[0, 1],
                units=[32, 128],
                activation=[0, 4],
                recurrent_dropout=[0.0, 0.5],
                use_bn=[0, 1],
                use_dropout=[0, 1],
                dropout_rate=[0.1, 0.5]
            ),
            mlp_block_bounds=SimpleNamespace(
                is_active=[0, 1],
                use_bn=[0, 1],
                use_dense=[0, 1],
                units=[32, 256],
                activation=[0, 4],
                use_dropout=[0, 1],
                dropout_rate=[0.1, 0.5]
            ),
            network_params_bounds=SimpleNamespace(
                l1_reg=[1e-5, 1e-3],
                learning_rate=[1e-4, 1e-2]
            )
        ),
        ga=SimpleNamespace(
            ACTIVE_STREAMS=SimpleNamespace(cnn_1d=True, cnn_2d=True, lstm=True),
            OPTIMIZATION_METRIC="f1_macro",
            OPTIMIZATION_TARGET_CLASS=None,
            MAX_MODEL_SIZE_KB=512,
            POPULATION_SIZE=4,
            GENERATIONS=2,
            N_TRIALS_PER_EVALUATION=1,
            EPOCHS_PER_TRIAL=1,
            FITNESS_VERBOSE_LEVEL=0,
            MAX_CHILDREN_PER_GENERATION_FACTOR=1.0,
            CROSSOVER_PROBABILITY=0.8,
            MUTATION_PROBABILITY=0.2,
            PATIENCE_EARLY_STOPPING=5,
            BATCH_SIZES_OPTIONS=[32, 64],
            DEV_RATIO=0.5
        ),
        loss_function=SimpleNamespace(
            GAMMA_OPTIONS=[0.0, 2.0],
            CLASS_WEIGHT_MULTIPLIER_OPTIONS=[1.0, 2.0]
        ),
        training=SimpleNamespace(
            TRAINING_TIMEOUT_SECONDS=60
        ),
        derived_ga_params=SimpleNamespace()
    )

    # Derive unified chromosome bounds
    ns = config.network_structure
    CONV_GENE_ORDER = ['is_active', 'filters', 'kernel_size', 'activation', 'padding', 'strides', 'use_bn', 'use_pool', 'pool_type']
    POST_CONV_GENE_ORDER = ['global_pooling', 'use_dropout', 'dropout_rate']
    LSTM_GENE_ORDER = ['is_active', 'units', 'activation', 'recurrent_dropout', 'use_bn', 'use_dropout', 'dropout_rate']
    MLP_GENE_ORDER = ['is_active', 'use_bn', 'use_dense', 'units', 'activation', 'use_dropout', 'dropout_rate']
    NETWORK_PARAMS_GENE_ORDER = ['l1_reg', 'learning_rate']
    VARTYPE_MAP = {'dropout_rate': 'real', 'recurrent_dropout': 'real', 'l1_reg': 'real', 'learning_rate': 'real'}

    varbound_conv = [getattr(ns.conv_block_bounds, k) for k in CONV_GENE_ORDER]
    vartype_conv = [VARTYPE_MAP.get(k, 'int') for k in CONV_GENE_ORDER]
    varbound_post = [getattr(ns.post_conv_bounds, k) for k in POST_CONV_GENE_ORDER]
    vartype_post = [VARTYPE_MAP.get(k, 'int') for k in POST_CONV_GENE_ORDER]
    varbound_lstm = [getattr(ns.lstm_block_bounds, k) for k in LSTM_GENE_ORDER]
    vartype_lstm = [VARTYPE_MAP.get(k, 'int') for k in LSTM_GENE_ORDER]
    varbound_mlp = [getattr(ns.mlp_block_bounds, k) for k in MLP_GENE_ORDER]
    vartype_mlp = [VARTYPE_MAP.get(k, 'int') for k in MLP_GENE_ORDER]
    varbound_net = [getattr(ns.network_params_bounds, k) for k in NETWORK_PARAMS_GENE_ORDER]
    vartype_net = [VARTYPE_MAP.get(k, 'int') for k in NETWORK_PARAMS_GENE_ORDER]

    config.derived_ga_params.VARBOUND_CONV1D = varbound_conv * ns.N_CONV_BLOCKS_1D + varbound_post
    config.derived_ga_params.VARTYPE_CONV1D = vartype_conv * ns.N_CONV_BLOCKS_1D + vartype_post
    config.derived_ga_params.VARBOUND_CONV2D = varbound_conv * ns.N_CONV_BLOCKS_2D + varbound_post
    config.derived_ga_params.VARTYPE_CONV2D = vartype_conv * ns.N_CONV_BLOCKS_2D + vartype_post
    config.derived_ga_params.VARBOUND_HP_LSTM = varbound_lstm * ns.N_LSTM_BLOCKS
    config.derived_ga_params.VARTYPE_HP_LSTM = vartype_lstm * ns.N_LSTM_BLOCKS
    config.derived_ga_params.VARBOUND_MLP_SHARED = varbound_mlp * ns.N_MLP_BLOCKS + varbound_net
    config.derived_ga_params.VARTYPE_MLP_SHARED = vartype_mlp * ns.N_MLP_BLOCKS + vartype_net

    return config


class TestBaselineSuite(unittest.TestCase):
    """Test suite covering core algorithmic modules with in-memory dummy data."""

    def test_01_utils_calculate_mode(self):
        """Verify mode calculation logic."""
        arr1 = np.array([0, 1, 1, 1, 2, 0])
        self.assertEqual(utils.calculate_mode(arr1), 1)

        arr2 = [3, 3, 4]
        self.assertEqual(utils.calculate_mode(arr2), 3)

        with self.assertRaises(ValueError):
            utils.calculate_mode(np.array([]))

    def test_02_data_windowing_math(self):
        """Verify sliding window segmentation and label assignment on synthetic DataFrame."""
        config = create_dummy_config()
        logger = SimpleNamespace(info=lambda x: None, warning=lambda x: None, error=lambda x: None)
        handler = DataHandler(csv_filepath="", config=config, logger=logger)

        # Synthetic DataFrame: 100 rows, 2 features, 1 Subject, distinct classes
        np.random.seed(42)
        dummy_df = pd.DataFrame({
            "Subject": ["S1"] * 100,
            "Acc_X": np.sin(np.linspace(0, 10, 100)),
            "Acc_Y": np.cos(np.linspace(0, 10, 100)),
            "Class": [0 if i < 50 else 1 for i in range(100)]
        })
        handler.raw_df = dummy_df
        handler.preprocess_labels()

        # Window size 20, overlap 10 -> stride 10
        # For 100 rows: windows at 0..20, 10..30, ..., 80..100 -> exactly 9 windows
        window_samples = 20
        overlap_samples = 10
        X_w, y_w = handler.apply_windowing_to_subjects(["S1"], window_samples, overlap_samples)

        self.assertEqual(X_w.shape, (9, 20, 2))
        self.assertEqual(y_w.shape, (9, 1))
        # Both classes must be represented in the windowed dataset
        self.assertEqual(set(y_w.flatten()), {0, 1})

    def test_03_feature_extractor_stft(self):
        """Verify STFT spectrogram dimensions and zero-padding handling."""
        config = create_dummy_config()
        logger = SimpleNamespace(info=lambda x: None, warning=lambda x: None, error=lambda x: None)
        fe = FeatureExtractor(config, logger)

        # 4 windows, 50 time samples, 3 channels
        X_dummy = np.random.randn(4, 50, 3)
        fs = 50
        nperseg = 10

        stft_res = fe.compute_stft_features(X_dummy, fs=fs, nperseg=nperseg)
        # Output shape should be (num_windows, time_bins, freq_bins, channels)
        self.assertEqual(stft_res.ndim, 4)
        self.assertEqual(stft_res.shape[0], 4)
        self.assertEqual(stft_res.shape[3], 3)
        self.assertFalse(np.isnan(stft_res).any())

    def test_04_chromosome_helper_and_bounds(self):
        """Verify chromosome generation, bounds checking, and mutation logic."""
        config = create_dummy_config()
        logger = SimpleNamespace(info=lambda x: None, warning=lambda x: None, error=lambda x: None, debug=lambda x: None)
        helper = ChromosomeHelper(num_classes=2, config=config, logger=logger)

        chrom_parts = helper.create_full_random_chromosome()
        self.assertEqual(len(chrom_parts), 6)  # [data, hp1d, hp2d, hp_lstm, hp_mlp, batch]

        # Verify data part length: 4 fixed genes + 2 class weight genes = 6
        self.assertEqual(len(chrom_parts[0]), 6)

        # Test mutation preserves bounds
        mutated_data = helper.mutate_data_part(chrom_parts[0][:])
        self.assertEqual(len(mutated_data), 6)
        # Window size index must be within range
        self.assertTrue(0 <= mutated_data[0] < len(config.data_preprocessing.WINDOW_SIZE_SECONDS_OPTIONS))

    def test_05_dynamic_model_construction_and_forward_pass(self):
        """Verify ModelBuilder constructs and compiles valid multi-stream Keras models."""
        np.random.seed(42)
        config = create_dummy_config()
        logger = SimpleNamespace(
            info=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
            debug=lambda *a, **k: None
        )

        input_shape_1d = (50, 4)
        input_shape_2d = (16, 20, 4)
        num_classes = 2

        builder = ModelBuilder(
            input_shape_1d=input_shape_1d,
            input_shape_2d=input_shape_2d,
            num_classes=num_classes,
            config=config,
            logger=logger
        )

        helper = ChromosomeHelper(num_classes=num_classes, config=config, logger=logger)
        model = None
        for _ in range(10):
            try:
                chrom_parts = helper.create_full_random_chromosome()
                _, hp1d, hp2d, hp_lstm, hp_mlp, _ = chrom_parts
                model = builder.build_model(
                    hp1d=hp1d,
                    hp2d=hp2d,
                    hp_lstm=hp_lstm,
                    hp_mlp=hp_mlp,
                    loss_gene=0,
                    gamma=2.0,
                    class_weights=np.ones(num_classes)
                )
                break
            except Exception:
                continue

        self.assertIsNotNone(model)
        self.assertIsInstance(model, tf.keras.Model)
        self.assertEqual(model.output_shape, (None, num_classes))

        # Test dummy forward pass
        dummy_1d = np.random.randn(1, *input_shape_1d).astype(np.float32)
        dummy_2d = np.random.randn(1, *input_shape_2d).astype(np.float32)
        preds = model.predict([dummy_1d, dummy_2d], verbose=0)

        self.assertEqual(preds.shape, (1, num_classes))
        self.assertAlmostEqual(float(np.sum(preds[0])), 1.0, places=4)

        tf.keras.backend.clear_session()


if __name__ == "__main__":
    unittest.main()
