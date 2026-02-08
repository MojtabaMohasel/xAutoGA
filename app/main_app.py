import os
import tempfile

# Force Matplotlib to use a temporary directory for its config/cache
os.environ['MPLCONFIGDIR'] = tempfile.mkdtemp()


import utils
from data_handler import DataHandler
from feature_extractor import FeatureExtractor
from genetic_optimizer import ChromosomeHelper, GeneticAlgorithm
from model_architectures import ModelBuilder
from trainer import ModelTrainer,retrain_and_evaluate_best_model
import numpy as np
import tensorflow as tf
import os
import json
import datetime
import logging
from types import SimpleNamespace
import argparse




def save_static_data_info(data_handler, config, run_dir):
    """
    Saves static dataset information to a JSON file at the beginning of a run.
    """
    logger = logging.getLogger()
    logger.info("Saving static data context for analysis...")


    def get_dist_str(df, subjects, labels):
        subject_df = df[df['Subject'].isin(subjects)]
        if subject_df.empty:
            return "    - No subjects assigned to this split."
        unique, counts = np.unique(subject_df['Class'], return_counts=True)
        total = len(subject_df)
        dist_map = dict(zip(unique, counts))
        return "\n".join([f"    - {labels[i]}: {dist_map.get(i, 0)} samples ({dist_map.get(i, 0)/total:.1%})" for i in range(len(labels))])

    class_dist_table = f"""
  - Training Subjects ({len(config.general.TRAIN_SUBJECTS)}):\n{get_dist_str(data_handler.processed_df, config.general.TRAIN_SUBJECTS, data_handler.class_labels)}
  - Validation Subjects ({len(config.general.VALID_SUBJECTS)}):\n{get_dist_str(data_handler.processed_df, config.general.VALID_SUBJECTS, data_handler.class_labels)}
  - Test Subjects ({len(config.general.TEST_SUBJECTS)}):\n{get_dist_str(data_handler.processed_df, config.general.TEST_SUBJECTS, data_handler.class_labels)}
"""
    try:
        feature_cols = data_handler.raw_df.columns.drop(['Class', 'Subject', 'Class_original'], errors='ignore')
    except:
        feature_cols = "N/A"

    static_context = {
        "DATA_SHAPE": f"{len(data_handler.raw_df)} raw samples across {len(np.unique(data_handler.raw_df['Subject']))} subjects.",
        "FEATURE_NAMES": ", ".join(feature_cols),
        "CLASSES": ", ".join(map(str, data_handler.class_labels)),
        "CLASS_DISTRIBUTION_TABLE": class_dist_table,
    }

    context_filepath = os.path.join(run_dir, "run_analysis_context.json")
    with open(context_filepath, 'w') as f:
        json.dump(static_context, f, indent=4)
    logger.info(f"Saved static analysis context to {context_filepath}")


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
    Dynamically builds the VARTYPE and VARBOUND lists for a unified chromosome
    that contains genes for all possible streams.
    """
    logger = logging.getLogger()
    logger.info("Dynamically building unified GA parameters from dictionary config...")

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
    vartype_mlp_block = [VARTYPE_MAP.get(key, 'int') for key in MLP_GENE_ORDER]
    varbound_mlp_block = [getattr(ns.mlp_block_bounds, key) for key in MLP_GENE_ORDER]
    varbound_network_params = [getattr(ns.network_params_bounds, key) for key in NETWORK_PARAMS_GENE_ORDER]
    vartype_network_params = [VARTYPE_MAP.get(key, 'int') for key in NETWORK_PARAMS_GENE_ORDER]


    config.derived_ga_params.VARBOUND_CONV1D = varbound_conv_block * ns.N_CONV_BLOCKS_1D + varbound_post_conv
    config.derived_ga_params.VARTYPE_CONV1D = vartype_conv_block * ns.N_CONV_BLOCKS_1D + vartype_post_conv
    config.derived_ga_params.VARBOUND_CONV2D = varbound_conv_block * ns.N_CONV_BLOCKS_2D + varbound_post_conv
    config.derived_ga_params.VARTYPE_CONV2D = vartype_conv_block * ns.N_CONV_BLOCKS_2D + vartype_post_conv
    config.derived_ga_params.VARBOUND_HP_LSTM = varbound_lstm_block * ns.N_LSTM_BLOCKS
    config.derived_ga_params.VARTYPE_HP_LSTM = vartype_lstm_block * ns.N_LSTM_BLOCKS
    config.derived_ga_params.VARBOUND_MLP_SHARED = varbound_mlp_block * ns.N_MLP_BLOCKS + varbound_network_params
    config.derived_ga_params.VARTYPE_MLP_SHARED = vartype_mlp_block * ns.N_MLP_BLOCKS + vartype_network_params

    logger.info("Unified GA parameters built successfully.")
    return config








def main():




    parser = argparse.ArgumentParser(description="Run the HAR NAS Genetic Algorithm.")
    parser.add_argument(
        '--resume_dir',
        type=str,
        default=None,
        help="Path to a previous run directory to resume the GA from."
    )
    parser.add_argument(
        '--log_level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
        help="Set the logging level for the console and file outputs. Default: INFO."
    )
    parser.add_argument(
        '--add_generations',
        type=int,
        default=None,
        help="Extend a run by adding this many more generations. Requires --resume_dir."
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.json',
        help="Path to the JSON configuration file. Default: config.json"
    )
    args = parser.parse_args()

    config = load_config(args.config)

    if args.add_generations is not None and args.resume_dir is None:
        parser.error("--add_generations requires --resume_dir to be specified.")


    log_level = getattr(logging, args.log_level.upper())

    run_dir = args.resume_dir
    if run_dir:

        checkpoint_path = os.path.join(run_dir, "ga_checkpoint.pkl")
        if not os.path.exists(checkpoint_path):
            print(f"Error: Resume directory specified but checkpoint file not found at {checkpoint_path}")
            return

        print(f"--- Resuming GA ---")
        print(f"Run directory: {run_dir}")

    else:

        run_timestamp = utils.get_timestamp()
        run_dir = os.path.join(config.general.RESULTS_DIR, f"{config.general.DATANAME_PREFIX}_{run_timestamp}")
        os.makedirs(run_dir, exist_ok=True)
        print(f"--- Starting new GA run in directory: {run_dir} ---")
    
    logger = utils.setup_logger(run_dir, config.general.DATANAME_PREFIX, level=log_level)
    logger.info(f"--- Starting HAR NAS Application ---")
    logger.info(f"Run directory: {run_dir}")
    logger.info(f"Loaded configuration from {args.config}")
    logger.info("--- GA Configuration ---")
    logger.info(f"Population Size: {config.ga.POPULATION_SIZE}, Generations: {config.ga.GENERATIONS}")
    logger.info(f"Optimization Metric: {config.ga.OPTIMIZATION_METRIC}")
    logger.info(f"Active Streams: CNN-1D={config.ga.ACTIVE_STREAMS.cnn_1d}, CNN-2D={config.ga.ACTIVE_STREAMS.cnn_2d}, LSTM={config.ga.ACTIVE_STREAMS.lstm}")
    logger.info("------------------------")




    config = build_derived_ga_params(config)

    data_handler = DataHandler(config.general.BASE_CSV_PATH, config, logger)
    try:
        data_handler.load_data()
        data_handler.preprocess_labels()
    except Exception as e:
        logger.error(f"Failed during data loading or preprocessing: {e}")
        return

    data_handler.generate_and_cache_datasets(
        window_size_options=config.data_preprocessing.WINDOW_SIZE_SECONDS_OPTIONS,
        overlap_ratio_options=config.data_preprocessing.OVERLAP_RATIO_OPTIONS,
        fs=config.general.FS,
        cache_dir=config.data_preprocessing.DATA_CACHE_DIR,
        train_subjects=config.general.TRAIN_SUBJECTS,
        valid_subjects=config.general.VALID_SUBJECTS,
        test_subjects=config.general.TEST_SUBJECTS
    )

    num_classes = data_handler.num_classes
    if num_classes == 0:
        logger.error("No classes found in data. Exiting.")
        return

    save_static_data_info(data_handler, config, run_dir)

    chromosome_helper = ChromosomeHelper(num_classes, config, logger)

    genetic_algo = GeneticAlgorithm(
        chromosome_helper=chromosome_helper,
        config=config,
        logger=logger,
        run_dir=run_dir,
        add_generations=args.add_generations
    )

    try:
        best_individual_from_ga, is_finished = genetic_algo.run()


        if is_finished and best_individual_from_ga:

            logger.info("Genetic Algorithm search phase completed successfully.")
            logger.info("Proceeding to final model retraining.")



            retrain_and_evaluate_best_model(
                best_individual_parts=best_individual_from_ga[0],
                best_individual_fitness=best_individual_from_ga[1],
                config=config,
                logger=logger,
                run_dir=run_dir,
                epochs_retrain=config.ga.EPOCHS_PER_TRIAL * 2
            )
        elif not is_finished:
            logger.warning("Genetic algorithm did not finish (stopped or resumed without completion). Skipping final retraining.")
        else:
            logger.error("Genetic algorithm finished but failed to return a valid best individual. Skipping final retraining.")

    except Exception as e:
        logger.exception(f"An error occurred during the Genetic Algorithm run or final evaluation: {e}")
    finally:
        tf.keras.backend.clear_session()
        logger.info("--- HAR NAS Application Finished ---")

if __name__ == "__main__":
    main()
