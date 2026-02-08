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
    with open(config_path, 'r') as f: return json.load(f)









def get_gene_indices(config, num_classes):
    """Builds a map of gene indices for the unified chromosome."""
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
    if is_active_data is not None:
        gene_data[is_active_data == 0] = np.nan
    counts, categories, unique_values = compute_counts_and_categories(gene_data)
    save_path = os.path.join(save_dir, f"{title_prefix.replace(' ', '_')}.png")
    plot_stacked_bar(counts, categories, unique_values, title_prefix, save_path, value_map=value_map)

def plot_continuous(gene_data, title_prefix, save_dir, n_bins=5, is_active_data=None):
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
    ns = config['network_structure']; mappings = config['mappings']
    num_generations = len(all_pops)
    if num_generations == 0 or not all_pops[0]:
        print("Not enough population data to generate plots.")
        return
    pop_size = len(all_pops[0])

    def get_gene_data(part_index, gene_sub_index):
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
