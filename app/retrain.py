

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
    """Loads a JSON config file and converts it to a SimpleNamespace."""
    with open(config_path, 'r') as f:
        config_dict = json.load(f)

    def dict_to_sns(d):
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
    This is a simplified version of the function in main_app.py, needed to
    correctly initialize ChromosomeHelper.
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
