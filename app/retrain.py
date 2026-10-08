

import os
import sys
import pickle
import json
import argparse
import logging
from types import SimpleNamespace


import utils
from trainer import ModelTrainer, retrain_and_evaluate_best_model
from genetic_optimizer import ChromosomeHelper
from model_architectures import ModelBuilder



def load_config(config_path):
    """
    Loads a JSON configuration file and converts it into a hierarchical SimpleNamespace.

    Input:
        config_path (str): Filepath to the saved run JSON configuration (e.g. 'results/<run_id>/config.json').

    Processing:
        1. Deserializes the JSON file into nested Python dictionaries and lists.
        2. Recursively parses dictionaries into types.SimpleNamespace objects to enable dot-access notation.
        3. Preserves dictionary keys as integers when all keys are numeric strings (e.g. per-class weight maps).

    Output:
        types.SimpleNamespace: Hierarchical namespace object representing the full run configuration.

    Subsequent Stage:
        - Passed directly to build_derived_ga_params(config) to assemble derived search bounds and gene types.
    """
    with open(config_path, 'r') as f:
        config_dict = json.load(f)

    def dict_to_sns(d):
        """
        Recursively converts nested dictionaries into SimpleNamespace objects.

        Input:
            d (Any): Arbitrary object (dict, list, or scalar value) to transform.

        Processing:
            - If dict with all integer-string keys, converts keys to int and recurses on values.
            - If standard dict, converts to SimpleNamespace with recursively transformed attributes.
            - If list, recursively applies transformation across all elements.
            - Otherwise returns primitive scalar unchanged.

        Output:
            Union[SimpleNamespace, dict, list, Any]: Transformed object hierarchy.

        Subsequent Stage:
            - Enables dot-accessible attribute syntax throughout the configuration object.
        """
        if isinstance(d, dict):
            if d and all(k.isdigit() for k in d.keys()):
                 return {int(k): dict_to_sns(v) for k, v in d.items()}

            return SimpleNamespace(**{k: dict_to_sns(v) for k, v in d.items()})
        elif isinstance(d, list):
            return [dict_to_sns(i) for i in d]
        return d

    return dict_to_sns(config_dict)





def build_derived_ga_params(config):
    """
    Dynamically builds chromosome gene order, variable bounds, and variable types for retraining.

    Input:
        config (types.SimpleNamespace): Hierarchical configuration object loaded from run directory.

    Processing:
        1. Assembles fixed gene order lists for Conv, Post-Conv, LSTM, MLP, and Network parameters.
        2. Maps continuous hyperparameter names ('dropout_rate', 'l1_reg', 'learning_rate') to 'real'
           and categorical/discrete parameters to 'int'.
        3. Multiplies block-level bounds by configured layer counts (N_CONV_BLOCKS_1D, N_CONV_BLOCKS_2D,
           N_LSTM_BLOCKS, N_MLP_BLOCKS) and appends post-processing bounds.
        4. Injects VARTYPE and VARBOUND lists into config.derived_ga_params.

    Output:
        types.SimpleNamespace: Configuration object enriched with complete derived GA vector boundaries.

    Subsequent Stage:
        - In retrain.py: Passed to retrain_and_evaluate_best_model() to configure ChromosomeHelper
          for decoding chromosome parts into Keras network layers.
    """
    ns = config.network_structure
    CONV_GENE_ORDER = ['is_active', 'filters', 'kernel_size', 'activation', 'padding', 'strides', 'use_bn', 'use_pool', 'pool_type']
    POST_CONV_GENE_ORDER = ['global_pooling', 'use_dropout', 'dropout_rate']

    LSTM_GENE_ORDER = ['is_active', 'units', 'activation', 'recurrent_dropout', 'use_bn', 'use_dropout', 'dropout_rate']

    MLP_GENE_ORDER = ['is_active', 'use_bn', 'use_dense', 'units', 'activation', 'use_dropout', 'dropout_rate']
    NETWORK_PARAMS_GENE_ORDER = ['l1_reg', 'learning_rate']

    VARTYPE_MAP = {'dropout_rate': 'real', 'recurrent_dropout': 'real', 'l1_reg': 'real', 'learning_rate': 'real'}


    varbound_conv_block = [getattr(ns.conv_block_bounds, key) for key in CONV_GENE_ORDER]
    vartype_conv_block = [VARTYPE_MAP.get(key, 'int') for key in CONV_GENE_ORDER]
    varbound_post_conv = [getattr(ns.post_conv_bounds, key) for key in POST_CONV_GENE_ORDER]
    vartype_post_conv = [VARTYPE_MAP.get(key, 'int') for key in POST_CONV_GENE_ORDER]

    varbound_lstm_block = [getattr(ns.lstm_block_bounds, key) for key in LSTM_GENE_ORDER]
    vartype_lstm_block = [VARTYPE_MAP.get(key, 'int') for key in LSTM_GENE_ORDER]

    varbound_mlp_block = [getattr(ns.mlp_block_bounds, key) for key in MLP_GENE_ORDER]
    vartype_mlp_block = [VARTYPE_MAP.get(key, 'int') for key in MLP_GENE_ORDER]
    varbound_network_params = [getattr(ns.network_params_bounds, key) for key in NETWORK_PARAMS_GENE_ORDER]
    vartype_network_params = [VARTYPE_MAP.get(key, 'int') for key in NETWORK_PARAMS_GENE_ORDER]

    varbound_conv1d = varbound_conv_block * ns.N_CONV_BLOCKS_1D + varbound_post_conv
    vartype_conv1d = vartype_conv_block * ns.N_CONV_BLOCKS_1D + vartype_post_conv
    varbound_conv2d = varbound_conv_block * ns.N_CONV_BLOCKS_2D + varbound_post_conv
    vartype_conv2d = vartype_conv_block * ns.N_CONV_BLOCKS_2D + vartype_post_conv
    varbound_mlp_shared = varbound_mlp_block * ns.N_MLP_BLOCKS + varbound_network_params
    vartype_mlp_shared = vartype_mlp_block * ns.N_MLP_BLOCKS + vartype_network_params

    varbound_hp_lstm = varbound_lstm_block * ns.N_LSTM_BLOCKS
    vartype_hp_lstm = vartype_lstm_block * ns.N_LSTM_BLOCKS


    config.derived_ga_params.VARTYPE_CONV1D = vartype_conv1d
    config.derived_ga_params.VARBOUND_CONV1D = varbound_conv1d
    config.derived_ga_params.VARTYPE_CONV2D = vartype_conv2d
    config.derived_ga_params.VARBOUND_CONV2D = varbound_conv2d

    config.derived_ga_params.VARBOUND_HP_LSTM = varbound_hp_lstm
    config.derived_ga_params.VARTYPE_HP_LSTM = vartype_hp_lstm

    config.derived_ga_params.VARTYPE_MLP_SHARED = vartype_mlp_shared
    config.derived_ga_params.VARBOUND_MLP_SHARED = varbound_mlp_shared
    return config

def main():
    """
    Main entry point for standalone retraining of the best evolved model from a completed GA run.

    Input:
        Command-line argument 'run_id' (str) identifying the target run directory under 'results/'.

    Processing:
        1. Parses command line arguments to locate results/<run_id>.
        2. Validates existence of config.json and best_individual.pkl.
        3. Loads configuration and computes derived search bounds.
        4. Deserializes best individual chromosome tuple (chromosome_parts, fitness_score).
        5. Multiplies trial epoch count by 4 for extended retraining.
        6. Calls retrain_and_evaluate_best_model() to train on pooled Train+Validation data
           and evaluate on held-out Test subjects.

    Output:
        None: Exports retrained Keras model checkpoint (*.keras), training history,
        confusion matrix, and test classification report into the run directory.

    Subsequent Stage:
        - Produces final publication-ready evaluation metrics and serialized model weights.
    """
    parser = argparse.ArgumentParser(description="Retrain and evaluate the best model from a GA run.")
    parser.add_argument(
        "run_id",
        type=str,
        help="The ID (directory name) of the completed GA run to process."
    )
    args = parser.parse_args()

    run_dir = os.path.join("results", args.run_id)
    if not os.path.isdir(run_dir):
        print(f"Error: Run directory not found at '{run_dir}'")
        sys.exit(1)


    logger = logging.getLogger("Retrainer")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


    config_path = os.path.join(run_dir, 'config.json')
    best_individual_path = os.path.join(run_dir, 'best_individual.pkl')

    if not os.path.exists(config_path) or not os.path.exists(best_individual_path):
        logger.error("Error: 'config.json' or 'best_individual.pkl' not found in the run directory.")
        sys.exit(1)

    config = load_config(config_path)
    config = build_derived_ga_params(config)

    with open(best_individual_path, 'rb') as f:
        best_individual = pickle.load(f)


    best_chromosome_parts = best_individual[0]
    best_fitness_score = best_individual[1]

    logger.info(f"Successfully loaded best individual and config for run '{args.run_id}'.")



    retrain_and_evaluate_best_model(
        best_individual_parts=best_chromosome_parts,
        best_individual_fitness=best_fitness_score,
        config=config,
        logger=logger,
        run_dir=run_dir,
        epochs_retrain=config.ga.EPOCHS_PER_TRIAL * 4
    )

if __name__ == "__main__":
    main()
