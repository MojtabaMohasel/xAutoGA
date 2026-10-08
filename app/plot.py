import os
import pickle
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import argparse
import glob
import re
from data_loader import load_individual_generations, get_num_classes_from_generations






def compute_counts_and_categories(all_generations_data):
    """
    Computes per-generation frequency counts for each categorical or discretized gene value.

    Input:
        all_generations_data (np.ndarray): 2D array of shape (num_generations, pop_size)
        containing gene values across all individuals and generations. May contain np.nan
        for conditionally inactive blocks.

    Processing:
        1. Filters out non-finite (np.nan) values representing inactive architectural blocks.
        2. Discovers all unique category values across the entire evolutionary run and sorts them.
        3. Builds a bijective mapping dictionary {category_value: category_index}.
        4. Allocates a (num_generations, num_categories) count matrix.
        5. Computes generation-wise frequency histograms using np.unique(..., return_counts=True).

    Output:
        Tuple[np.ndarray, dict, list]:
            - counts (np.ndarray): Matrix of shape (num_generations, num_categories) with occurrence counts.
            - categories (dict): Mapping from unique value to column index.
            - unique_values (list): Sorted list of all unique values observed.

    Subsequent Stage:
        - In plot.py: Passed directly to plot_stacked_bar() to normalize frequencies into
          proportions and render generational stacked bar charts.
    """
    if all_generations_data.size == 0:
        return np.array([]), {}, []
    num_generations, _ = all_generations_data.shape
    flat_data_no_nan = all_generations_data.flatten()
    flat_data_no_nan = flat_data_no_nan[~np.isnan(flat_data_no_nan)]
    if flat_data_no_nan.size == 0:
        return np.array([]), {}, []
    unique_values = sorted(list(np.unique(flat_data_no_nan)))
    categories = {value: index for index, value in enumerate(unique_values)}
    num_categories = len(categories)
    counts = np.zeros((num_generations, num_categories))
    for i in range(num_generations):
        gen_data = all_generations_data[i, :]
        gen_data_no_nan = gen_data[~np.isnan(gen_data)]
        if gen_data_no_nan.size > 0:
            unique_in_gen, counts_in_gen = np.unique(gen_data_no_nan, return_counts=True)
            for value, count in zip(unique_in_gen, counts_in_gen):
                if value in categories:
                    counts[i, categories[value]] = count
    return counts, categories, unique_values


def plot_stacked_bar(counts, categories, unique_values, title, save_path,
                     xlabel="Generation", ylabel="Proportion",
                     fig_size=(8, 4), colormap_name="viridis",
                     value_map=None, show_legend=True):
    """
    Renders and exports a normalized stacked bar plot showing evolutionary gene proportions over generations.

    Input:
        counts (np.ndarray): Matrix of shape (num_generations, num_categories) of occurrences.
        categories (dict): Mapping from unique category value to integer index.
        unique_values (list): Sorted unique category values.
        title (str): Chart title string.
        save_path (str): Destination file path for saving PNG figure.
        xlabel (str, optional): Label for X-axis (default: "Generation").
        ylabel (str, optional): Label for Y-axis (default: "Proportion").
        fig_size (tuple, optional): Dimensions of matplotlib figure (default: (8, 4)).
        colormap_name (str, optional): Matplotlib colormap name (default: "viridis").
        value_map (dict/list, optional): Mapping translating internal gene indices to human-readable strings.
        show_legend (bool, optional): Whether to display a legend (default: True).

    Processing:
        1. Computes per-generation proportions P = counts / row_sum, replacing NaNs with 0.
        2. Resolves human-readable labels for each category via value_map.
        3. Successively draws bar segments across generations using bottom offset accumulation.
        4. Formats axes, ticks, title, and external legend.
        5. Saves high-resolution figure to save_path and releases memory via plt.close(fig).

    Output:
        None: Exports figure to PNG on disk.

    Subsequent Stage:
        - Rendered in GUI dashboard (Plots tab) or reviewed by researcher to monitor genetic convergence.
    """
    if counts.size == 0 or not categories:
        print(f"Skipping plot '{title}' due to no data.")
        return
    num_generations, num_categories = counts.shape
    with np.errstate(divide='ignore', invalid='ignore'):
        proportions = counts / counts.sum(axis=1, keepdims=True)
    proportions = np.nan_to_num(proportions)
    fig, ax = plt.subplots(figsize=fig_size)
    try:
        cmap = plt.get_cmap(colormap_name, num_categories)
    except:
        cmap = cm.get_cmap(colormap_name, num_categories)
    bottom = np.zeros(num_generations)
    x = np.arange(num_generations)
    for idx, value in enumerate(unique_values):
        label_val = value
        if value_map:
            if isinstance(value_map, list):
                try: label_val = value_map[int(value)]
                except (IndexError, ValueError): label_val = str(value)
            elif isinstance(value_map, dict):
                 label_val = value_map.get(str(int(value)), value_map.get(int(value), value))
        label = str(label_val)
        try:
            if float(label).is_integer(): label = f"{int(float(label))}"
            else: label = f"{float(label):.2f}"
        except (ValueError, TypeError): pass
        ax.bar(x, proportions[:, idx], bottom=bottom, label=label, width=0.8,
               color=cmap(idx), edgecolor="black", linewidth=0.5)
        bottom += proportions[:, idx]
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i+1}" for i in range(num_generations)])
    ax.margins(x=0.01)
    ax.set_ylim(0, 1)
    if show_legend and unique_values:
        ax.legend(title="Values", bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {save_path}")





def load_config(config_path):
    """
    Loads JSON run configuration from file.

    Input:
        config_path (str): Filepath to the run configuration JSON.

    Processing:
        - Reads and parses the JSON file using standard json.load().

    Output:
        dict: Parsed configuration dictionary.

    Subsequent Stage:
        - Passed to get_gene_indices() and generate_plots() to extract stream options and bound dimensions.
    """
    with open(config_path, 'r') as f: return json.load(f)









def get_gene_indices(config, num_classes):
    """
    Builds a structural index dictionary locating each gene section within the chromosome.

    Input:
        config (dict): Run configuration dictionary containing network_structure and GA settings.
        num_classes (int): Number of target classification categories.

    Processing:
        1. Reads block bound lengths for conv, post-conv, lstm, mlp, and network params.
        2. Assigns 0-indexed integer offsets for preprocessing genes (window size, overlap, loss, gamma).
        3. Computes stream block start offsets and block step sizes for 1D-CNN, 2D-CNN, LSTM, and MLP heads.
        4. Encapsulates all offset dictionaries into a unified indices lookup table.

    Output:
        dict: Hierarchical dictionary of sub-part indices and block lengths.

    Subsequent Stage:
        - In plot.py: Passed into generate_plots() to extract specific gene columns from individuals.
    """
    indices = {}
    ns = config['network_structure']
    active_streams = config['ga']['ACTIVE_STREAMS']


    len_conv_block = len(ns['conv_block_bounds'])
    len_post_conv = len(ns['post_conv_bounds'])
    len_lstm_block = len(ns['lstm_block_bounds'])
    len_mlp_block = len(ns['mlp_block_bounds'])
    len_network_params = len(ns['network_params_bounds'])


    data_indices = {
        'window_size': 0, 'overlap_ratio': 1, 'loss_function': 2, 'gamma': 3,
        'class_weights_start': 4
    }
    indices['data'] = data_indices


    hp1d_indices = {
        'conv_blocks_start': 0,
        'post_conv_start': ns['N_CONV_BLOCKS_1D'] * len_conv_block
    }
    indices['hp1d'] = hp1d_indices


    hp2d_indices = {
        'conv_blocks_start': 0,
        'post_conv_start': ns['N_CONV_BLOCKS_2D'] * len_conv_block
    }
    indices['hp2d'] = hp2d_indices


    hp_lstm_indices = {'blocks_start': 0}
    indices['hp_lstm'] = hp_lstm_indices


    mlp_indices = {
        'blocks_start': 0,
        'network_params_start': ns['N_MLP_BLOCKS'] * len_mlp_block
    }
    indices['mlp'] = mlp_indices


    indices['batch_size'] = {'idx': 0}


    indices['len_conv_block'] = len_conv_block
    indices['len_lstm_block'] = len_lstm_block
    indices['len_mlp_block'] = len_mlp_block

    return indices

def plot_categorical(gene_data, title_prefix, save_dir, value_map=None, is_active_data=None):
    """
    Plots generational distribution of a categorical hyperparameter (e.g. activation, padding).

    Input:
        gene_data (np.ndarray): 2D array (num_generations, pop_size) of categorical gene indices.
        title_prefix (str): Prefix used for title and exported filename.
        save_dir (str): Directory where the PNG plot will be saved.
        value_map (dict/list, optional): Mapping translating integer indices to human-readable names.
        is_active_data (np.ndarray, optional): Boolean mask indicating whether the parent block is active.

    Processing:
        1. If is_active_data is supplied, sets inactive individuals' gene entries to np.nan.
        2. Computes occurrence frequencies across generations via compute_counts_and_categories().
        3. Formats save path and invokes plot_stacked_bar() to generate and save chart.

    Output:
        None: Saves PNG stacked bar chart to save_dir.

    Subsequent Stage:
        - Saved to results/<run_id>/figures/ for visual architecture search diagnostics.
    """
    if is_active_data is not None:
        gene_data[is_active_data == 0] = np.nan
    counts, categories, unique_values = compute_counts_and_categories(gene_data)
    save_path = os.path.join(save_dir, f"{title_prefix.replace(' ', '_')}.png")
    plot_stacked_bar(counts, categories, unique_values, title_prefix, save_path, value_map=value_map)

def plot_continuous(gene_data, title_prefix, save_dir, n_bins=5, is_active_data=None):
    """
    Discretizes a continuous hyperparameter into bins and plots its generational distribution.

    Input:
        gene_data (np.ndarray): 2D array (num_generations, pop_size) of continuous gene values.
        title_prefix (str): Prefix used for title and output PNG filename.
        save_dir (str): Directory where the plot will be saved.
        n_bins (int, optional): Number of discrete bins to divide continuous range into (default: 5).
        is_active_data (np.ndarray, optional): Boolean mask indicating if parent block is active.

    Processing:
        1. Masks out values corresponding to inactive blocks as np.nan.
        2. Finds min and max values across non-nan entries.
        3. Constructs n_bins uniform bins and discretizes values using np.digitize.
        4. Creates human-readable bin range labels (e.g. '[0.001, 0.005]').
        5. Computes bin counts and renders stacked bar plot via plot_stacked_bar().

    Output:
        None: Saves discretized continuous parameter PNG chart to save_dir.

    Subsequent Stage:
        - Used to observe evolutionary convergence/drift in continuous variables (learning rate, dropout, L1).
    """
    if is_active_data is not None:
        gene_data[is_active_data == 0] = np.nan
    gene_data_flat_no_nan = gene_data.flatten()[~np.isnan(gene_data.flatten())]
    if gene_data_flat_no_nan.size == 0:
        print(f"Skipping '{title_prefix}' as no individuals have this active.")
        return
    min_val, max_val = gene_data_flat_no_nan.min(), gene_data_flat_no_nan.max()
    bins = np.linspace(min_val, max_val, n_bins + 1) if abs(max_val - min_val) > 1e-9 else np.array([min_val - 0.5, min_val + 0.5])
    binned_data = np.full_like(gene_data, np.nan)
    mask = ~np.isnan(gene_data)
    binned_data[mask] = np.digitize(gene_data[mask], bins) - 1
    binned_data[binned_data == len(bins) - 1] = len(bins) - 2
    bin_labels = {i: f"[{bins[i]:.2g}, {bins[i+1]:.2g}]" for i in range(len(bins) - 1)}
    counts, categories, unique_values = compute_counts_and_categories(binned_data)
    save_path = os.path.join(save_dir, f"{title_prefix.replace(' ', '_')}.png")
    plot_stacked_bar(counts, categories, unique_values, title_prefix, save_path, value_map=bin_labels)

def plot_multiple_booleans(list_of_gene_data, labels, title_prefix, save_dir):
    """
    Plots side-by-side bar charts comparing activation proportions of multiple binary toggles.

    Input:
        list_of_gene_data (List[np.ndarray]): List of 2D arrays (num_generations, pop_size)
        representing binary toggles (e.g. [is_active, use_bn, use_pool]).
        labels (List[str]): Legend names for each toggle.
        title_prefix (str): Title and output filename prefix.
        save_dir (str): Directory where the PNG plot will be saved.

    Processing:
        1. Stacks gene arrays into a 3D tensor of shape (num_generations, pop_size, num_booleans).
        2. Computes the active population fraction per generation: sum(active) / pop_size.
        3. Plots side-by-side grouped bars for each generation with appropriate offset shifts.
        4. Saves the rendered figure to save_dir.

    Output:
        None: Saves grouped binary toggle PNG chart to save_dir.

    Subsequent Stage:
        - Used to evaluate architectural ablation decisions (batch norm adoption, pooling selection).
    """
    data = np.stack(list_of_gene_data, axis=-1)
    num_generations, pop_size, num_booleans = data.shape
    if pop_size == 0:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(num_generations)
    width = 0.8 / num_booleans
    try:
        cmap = plt.get_cmap("Pastel1", num_booleans)
    except:
        cmap = cm.get_cmap("Pastel1", num_booleans)
    for i, label in enumerate(labels):
        proportions = np.nansum(data[:, :, i], axis=1) / pop_size
        offset = width * i - (width * (num_booleans - 1) / 2)
        ax.bar(x + offset, proportions, width, label=label, color=cmap(i))
    ax.set_xlabel("Generation")
    ax.set_ylabel("Proportion of Population")
    ax.set_title(title_prefix.replace('_', ' '), fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i+1}" for i in range(num_generations)])
    ax.legend()
    ax.grid(axis='y', linestyle='--')
    ax.set_ylim(0, 1)
    save_path = os.path.join(save_dir, f"{title_prefix}.png")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    print(f"Saved plot: {save_path}")






def generate_plots(all_pops, config, idx, figures_dir, active_streams, num_classes):
    """
    Orchestrates generation of all evolutionary distribution charts across generations.

    Input:
        all_pops (List[list]): Ordered list of populations across generations from load_individual_generations().
        config (dict): Run configuration dictionary.
        idx (dict): Structural index mapping built by get_gene_indices().
        figures_dir (str): Output folder path for saving generated PNG figures.
        active_streams (dict): Boolean dictionary indicating which neural streams are enabled (cnn_1d, cnn_2d, lstm).
        num_classes (int): Number of target classification categories.

    Processing:
        1. Validates population availability and counts generations and population size.
        2. Defines closure get_gene_data(part_index, gene_sub_index) to extract 2D arrays for each gene.
        3. Generates data-preprocessing and training plots (window size, overlap ratio, loss function, gamma, batch size).
        4. For active 1D-CNN stream: generates block-level toggle, filter count, kernel size, activation, padding,
           stride, pooling type, and post-conv dropout plots.
        5. For active 2D-CNN stream: generates corresponding STFT 2D-convolutional hyperparameter plots.
        6. For active LSTM stream: generates LSTM unit count, activation, recurrent dropout, and layer dropout plots.
        7. For shared MLP head: generates dense unit count, activation, dropout, L1 penalty, and learning rate plots.

    Output:
        None: Emits PNG image files for every searchable hyperparameter into figures_dir.

    Subsequent Stage:
        - Files are written to disk under results/<run_id>/figures/, where they are monitored by
          PlottingEventHandler in the GUI and displayed to the user.
    """
    ns = config['network_structure']; mappings = config['mappings']
    num_generations = len(all_pops)
    if num_generations == 0 or not all_pops[0]:
        print("Not enough population data to generate plots.")
        return
    pop_size = len(all_pops[0])

    def get_gene_data(part_index, gene_sub_index):
        """
        Extracts a (num_generations, pop_size) matrix of values for a specific gene coordinate.

        Input:
            part_index (int): Chromosome segment index (0=data, 1=hp1d, 2=hp2d, 3=lstm, 4=mlp, -1=batch).
            gene_sub_index (int): Position of the target gene within the segment.

        Processing:
            - Loops over all generations and individuals, indexing into chromosome parts.
            - Fills non-existent or inactive indices with np.nan.

        Output:
            np.ndarray: 2D array of shape (num_generations, pop_size) containing gene values.

        Subsequent Stage:
            - Passed into plot_categorical(), plot_continuous(), or plot_multiple_booleans().
        """
        data = np.full((num_generations, pop_size), np.nan)
        for gen_idx, gen_pop in enumerate(all_pops):
            for ind_idx, individual in enumerate(gen_pop):
                try:
                    data[gen_idx, ind_idx] = individual[0][part_index][gene_sub_index]
                except IndexError:
                    continue
        return data


    plot_categorical(get_gene_data(0, idx['data']['window_size']), 'Data_Window_Size', figures_dir, value_map=dict(enumerate(config['data_preprocessing']['WINDOW_SIZE_SECONDS_OPTIONS'])))
    plot_categorical(get_gene_data(0, idx['data']['overlap_ratio']), 'Data_Overlap_Ratio', figures_dir, value_map=dict(enumerate(config['data_preprocessing']['OVERLAP_RATIO_OPTIONS'])))
    plot_categorical(get_gene_data(0, idx['data']['loss_function']), 'Data_Loss_Function', figures_dir, value_map={0: "CCE", 1: "Focal"})
    plot_categorical(get_gene_data(0, idx['data']['gamma']), 'Data_Gamma_Value', figures_dir, value_map=dict(enumerate(config['loss_function']['GAMMA_OPTIONS'])))
    plot_categorical(get_gene_data(-1, idx['batch_size']['idx']), 'Training_Batch_Size', figures_dir, value_map=dict(enumerate(config['ga']['BATCH_SIZES_OPTIONS'])))


    if active_streams.get("cnn_1d", False):
        hp1d_part_idx = 1
        for block in range(ns['N_CONV_BLOCKS_1D']):
            base = idx['hp1d']['conv_blocks_start'] + block * idx['len_conv_block']; title_prefix = f"CNN_1D_Block_{block}"
            is_active_data = get_gene_data(hp1d_part_idx, base + 0)
            plot_multiple_booleans([is_active_data, get_gene_data(hp1d_part_idx, base + 6), get_gene_data(hp1d_part_idx, base + 7)], ['Active', 'Use BN', 'Use Pool'], f"{title_prefix}_Toggles", figures_dir)
            plot_continuous(get_gene_data(hp1d_part_idx, base + 1), f"{title_prefix}_Filters", figures_dir, n_bins=8, is_active_data=is_active_data)
            plot_categorical(get_gene_data(hp1d_part_idx, base + 2), f"{title_prefix}_Kernel_Size", figures_dir, is_active_data=is_active_data)
            plot_categorical(get_gene_data(hp1d_part_idx, base + 3), f"{title_prefix}_Activation", figures_dir, value_map=mappings['ACTIVATION_MAP'], is_active_data=is_active_data)
            plot_categorical(get_gene_data(hp1d_part_idx, base + 4), f"{title_prefix}_Padding", figures_dir, value_map=mappings['PADDING_MAP'], is_active_data=is_active_data)
            plot_categorical(get_gene_data(hp1d_part_idx, base + 5), f"{title_prefix}_Strides", figures_dir, is_active_data=is_active_data)
            plot_categorical(get_gene_data(hp1d_part_idx, base + 8), f"{title_prefix}_Pool_Type", figures_dir, value_map={0: 'Max', 1: 'Avg'}, is_active_data=get_gene_data(hp1d_part_idx, base + 7))
        base = idx['hp1d']['post_conv_start']; title_prefix = f"Post_CNN_1D"
        plot_multiple_booleans([get_gene_data(hp1d_part_idx, base + 0), get_gene_data(hp1d_part_idx, base + 1)], ['Use Global Pool', 'Use Dropout'], f"{title_prefix}_Toggles", figures_dir)
        plot_continuous(get_gene_data(hp1d_part_idx, base + 2), f"{title_prefix}_Dropout_Rate", figures_dir, n_bins=5, is_active_data=get_gene_data(hp1d_part_idx, base + 1))


    if active_streams.get("cnn_2d", False):
        hp2d_part_idx = 2
        for block in range(ns['N_CONV_BLOCKS_2D']):
            base = idx['hp2d']['conv_blocks_start'] + block * idx['len_conv_block']; title_prefix = f"CNN_2D_Block_{block}"
            is_active_data = get_gene_data(hp2d_part_idx, base + 0)
            plot_multiple_booleans([is_active_data, get_gene_data(hp2d_part_idx, base + 6), get_gene_data(hp2d_part_idx, base + 7)], ['Active', 'Use BN', 'Use Pool'], f"{title_prefix}_Toggles", figures_dir)
            plot_continuous(get_gene_data(hp2d_part_idx, base + 1), f"{title_prefix}_Filters", figures_dir, n_bins=8, is_active_data=is_active_data)
            plot_categorical(get_gene_data(hp2d_part_idx, base + 2), f"{title_prefix}_Kernel_Size", figures_dir, is_active_data=is_active_data)
            plot_categorical(get_gene_data(hp2d_part_idx, base + 3), f"{title_prefix}_Activation", figures_dir, value_map=mappings['ACTIVATION_MAP'], is_active_data=is_active_data)
            plot_categorical(get_gene_data(hp2d_part_idx, base + 4), f"{title_prefix}_Padding", figures_dir, value_map=mappings['PADDING_MAP'], is_active_data=is_active_data)
            plot_categorical(get_gene_data(hp2d_part_idx, base + 5), f"{title_prefix}_Strides", figures_dir, is_active_data=is_active_data)
            plot_categorical(get_gene_data(hp2d_part_idx, base + 8), f"{title_prefix}_Pool_Type", figures_dir, value_map={0: 'Max', 1: 'Avg'}, is_active_data=get_gene_data(hp2d_part_idx, base + 7))
        base = idx['hp2d']['post_conv_start']; title_prefix = f"Post_CNN_2D"
        plot_multiple_booleans([get_gene_data(hp2d_part_idx, base + 0), get_gene_data(hp2d_part_idx, base + 1)], ['Use Global Pool', 'Use Dropout'], f"{title_prefix}_Toggles", figures_dir)
        plot_continuous(get_gene_data(hp2d_part_idx, base + 2), f"{title_prefix}_Dropout_Rate", figures_dir, n_bins=5, is_active_data=get_gene_data(hp2d_part_idx, base + 1))


    if active_streams.get("lstm", False):
        hp_lstm_part_idx = 3
        for block in range(ns['N_LSTM_BLOCKS']):
            base = idx['hp_lstm']['blocks_start'] + block * idx['len_lstm_block']; title_prefix = f"LSTM_Block_{block}"
            is_active_data = get_gene_data(hp_lstm_part_idx, base + 0)
            plot_multiple_booleans([is_active_data, get_gene_data(hp_lstm_part_idx, base + 4), get_gene_data(hp_lstm_part_idx, base + 5)], ['Active', 'Use BN', 'Use Dropout'], f"{title_prefix}_Toggles", figures_dir)
            plot_continuous(get_gene_data(hp_lstm_part_idx, base + 1), f"{title_prefix}_Units", figures_dir, n_bins=8, is_active_data=is_active_data)
            plot_categorical(get_gene_data(hp_lstm_part_idx, base + 2), f"{title_prefix}_Activation", figures_dir, value_map=mappings['ACTIVATION_MAP'], is_active_data=is_active_data)
            plot_continuous(get_gene_data(hp_lstm_part_idx, base + 3), f"{title_prefix}_Recurrent_Dropout", figures_dir, n_bins=5, is_active_data=is_active_data)
            plot_continuous(get_gene_data(hp_lstm_part_idx, base + 6), f"{title_prefix}_Dropout_Rate", figures_dir, n_bins=5, is_active_data=get_gene_data(hp_lstm_part_idx, base + 5))


    mlp_part_idx = 4
    for block in range(ns['N_MLP_BLOCKS']):
        base = idx['mlp']['blocks_start'] + block * idx['len_mlp_block']; title_prefix = f"MLP_Block_{block}"
        is_active_data = get_gene_data(mlp_part_idx, base + 0)
        plot_multiple_booleans([is_active_data, get_gene_data(mlp_part_idx, base + 1), get_gene_data(mlp_part_idx, base + 2), get_gene_data(mlp_part_idx, base + 5)], ['Active', 'Use BN', 'Use Dense', 'Use Dropout'], f"{title_prefix}_Toggles", figures_dir)
        plot_continuous(get_gene_data(mlp_part_idx, base + 3), f"{title_prefix}_Units", figures_dir, n_bins=8, is_active_data=is_active_data)
        plot_categorical(get_gene_data(mlp_part_idx, base + 4), f"{title_prefix}_Activation", figures_dir, value_map=mappings['ACTIVATION_MAP'], is_active_data=is_active_data)
        plot_continuous(get_gene_data(mlp_part_idx, base + 6), f"{title_prefix}_Dropout_Rate", figures_dir, n_bins=5, is_active_data=get_gene_data(mlp_part_idx, base + 5))

    base = idx['mlp']['network_params_start']
    plot_continuous(get_gene_data(mlp_part_idx, base + 0), "Network_L1_Regularization", figures_dir, n_bins=5)
    plot_continuous(get_gene_data(mlp_part_idx, base + 1), "Network_Learning_Rate", figures_dir, n_bins=5)





def main(run_id):
    """
    Command-line and automated execution handler for generating evolutionary trajectory plots.

    Input:
        run_id (str): Run folder identifier located under the 'results/' directory.

    Processing:
        1. Confirms the target run directory and loads config.json.
        2. Discovers and deserializes all checkpoint generation files using load_individual_generations().
        3. Dynamically infers the number of classes from chromosomes via get_num_classes_from_generations().
        4. Calculates chromosome structure gene offsets using get_gene_indices().
        5. Calls generate_plots() to create and save all visualization artifacts.

    Output:
        None: Populates results/<run_id>/figures/ with PNG plots.

    Subsequent Stage:
        - Plots are consumed by ConfiguratorApp GUI or published in research papers.
    """
    base_dir = "results"
    run_dir = os.path.join(base_dir, run_id)
    if not os.path.isdir(run_dir):
        print(f"Error: Run directory not found at '{run_dir}'")
        return
    config_path = os.path.join(run_dir, 'config.json')
    checkpoints_dir = os.path.join(run_dir, "archive_checkpoints")
    figures_dir = os.path.join(run_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)
    try:
        config = load_config(config_path)
    except FileNotFoundError:
        print(f"Error: config.json not found in '{run_dir}'")
        return

    network_mode = config.get('ga', {}).get('NETWORK_MODE', 'freq')
    print(f"Detected NETWORK_MODE: '{network_mode}'")


    all_pops = load_individual_generations(checkpoints_dir, config['general']['DATANAME_PREFIX'])
    if not all_pops:
        print("No generation checkpoint data found.")
        return

    num_classes = get_num_classes_from_generations(all_pops)
    if num_classes == 0:
        print("Could not determine number of classes from data.")
        return


    indices = get_gene_indices(config, num_classes)

    active_streams = config.get('ga', {}).get('ACTIVE_STREAMS', {})
    generate_plots(all_pops, config, indices, figures_dir, active_streams, num_classes)

    print("\nAll plots generated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize Genetic Algorithm population evolution for a specific run.")
    parser.add_argument("run_id", type=str, help="The ID of the run folder inside the 'results' directory (e.g., 'arem_20250805-180926').")
    args = parser.parse_args()
    main(args.run_id)
