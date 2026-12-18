import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import torch
from typing import Tuple
from tqdm import tqdm
import argparse
import datetime


def get_device() -> Tuple[str, torch.dtype]:
    """Detect and configure the best available device.

    Returns:
        Tuple of (device_name, torch_dtype)
    """
    print(50*"=.=")
    if torch.backends.mps.is_available():
        device = "mps"
        torch_dtype = torch.float32  # MPS works better with float32
        print("\nUsing MPS (Apple Silicon) device\n")
    elif torch.cuda.is_available():
        device = "cuda:0"
        torch_dtype = torch.float16
        print(f"\nUsing CUDA device: {torch.cuda.get_device_name(0)}\n")
    else:
        device = "cpu"
        torch_dtype = torch.float32
        print("\nUsing CPU device\n")
    print(50*"=.=")

    return device, torch_dtype


def load_config(config_path='config.yaml'):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_item_data(item_ids_path):
    """Load item (movie/book) IDs and genres from CSV."""
    print(f"Loading item (movie/book) data from {item_ids_path}")
    df = pd.read_csv(item_ids_path)
    # Sort genres alphabetically for consistency
    df['genres'] = df['genres'].apply(lambda x: ' '.join(sorted(x.split('|'))))
    print(f"Loaded {len(df)} items")    
    return df


def load_plots(item_df, plots_dir, item_id_str):
    """Load plot text files for each items (item (movie/book))."""
    print(f"Loading plots from {plots_dir}")
    plots_dir = Path(plots_dir)
    plots = []

    for _, row in tqdm(item_df.iterrows(), total=len(item_df), desc="Loading plots"):
        plot_file = plots_dir / f"{row[item_id_str]}.txt"
        # print(plot_file)
        if plot_file.exists():
            with open(plot_file, 'r', encoding='utf-8') as f:
                plot_text = f.read().strip()
            plots.append({'item_id': row['item_id'], 'plot': plot_text})
        else:
            raise Exception(f"Exception in load_plots --> Plot for item: {row['item_id']} not found.")

    plots_df = pd.DataFrame(plots)
    # Merge with /book data to get genres
    result = item_df.merge(plots_df, on='item_id', how='inner')
    print(f"Loaded {len(result)} plots")
    return result


def load_aspects_and_manifestations(extractions_path):
    """Load aspect extractions (aspects and manifestations) from CSV."""
    print(f"Loading aspect extractions from {extractions_path}")
    df = pd.read_csv(extractions_path, sep=';')
    print(f"Loaded {len(df)} aspect extractions for {len(df['item_id'].unique())} items")
    return df


def group_aspects_by_item(aspects_df, column_name='aspect'):
    """Group aspects or manifestations by items ID (item (movie/book))."""
    print(f"Grouping {column_name} by items...")
    # Concatenate all aspects/manifestations for each item (movie/book)
    grouped = aspects_df.groupby('item_id')[column_name].apply(
        lambda x: '. '.join(x.astype(str))
    ).reset_index()
    grouped.columns = ['item_id', f'{column_name}_text']
    print(f"Grouped {column_name} for {len(grouped)} items")
    return grouped


def group_aspect_tuples_by_item(aspects_df, columns, separator=' - ', column_name=None):
    """Group aspect tuples (aspect, definition, manifestation combinations) by item ID (item (movie/book)).

    Args:
        aspects_df: DataFrame with aspect data
        columns: List of column names to combine (e.g., ['aspect', 'manifestation'])
        separator: String to join the columns within each row (default: ' - ')
        column_name: Name for the output column (if None, will join column names with '_')

    Returns:
        DataFrame with item_id and the combined text column
    """
    if column_name is None:
        column_name = '_'.join(columns)

    print(f"Grouping {column_name} tuples by item...")

    def combine_row(row):
        """Combine multiple columns for a single row."""
        return separator.join(str(row[col]) for col in columns)

    def combine_item(group):
        """Combine all rows for an item."""
        return '\n'.join(group.apply(combine_row, axis=1))

    grouped = aspects_df.groupby('item_id').apply(combine_item).reset_index()
    grouped.columns = ['item_id', f'{column_name}_text']
    print(f"Grouped {column_name} for {len(grouped)} items")
    return grouped


def generate_embeddings(texts, model, batch_size=1, description="Generating embeddings"):
    """Generate embeddings for a list of texts."""
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc=description):
        batch = texts[i:i+batch_size]
        embeddings = model.encode(batch, convert_to_tensor=False, show_progress_bar=False)
        all_embeddings.append(embeddings)

    return np.vstack(all_embeddings)


def save_embeddings(ids, embeddings, output_path, embedding_name, mode, texts, model_name):
    """Save embeddings to disk in multiple formats and log information."""
    output_path = Path(output_path)

    # Create directories
    
    npy_dir = output_path / embedding_name / 'npy'
    
    npy_dir.mkdir(parents=True, exist_ok=True)

    # Save individual .npy files for each item (movie/book)
    for i, item_id in enumerate(ids):
        npy_file = npy_dir / f"{item_id}.npy"
        np.save(npy_file, embeddings[i])
    print(f"  Saved {len(ids)} .npy files to: {npy_dir}")

    # Write embedding information to log file
    info_file = output_path / 'EMBEDDING_INFO.txt'
    with open(info_file, 'a') as f:
        f.write(f"Datetime: {str(datetime.datetime.now())}\n")
        f.write(f"Mode: {mode}\n")
        f.write(f"Embedding model: {model_name}\n")        
        f.write(f".npy ({len(ids)} files) saved in: {npy_dir}\n")
        f.write(f"Size ids: {len(ids)}\n")
        f.write(f"Size embeddings: {embeddings.shape}\n")
        f.write(f"Examples:\n")
        for example_idx in range(2):
            f.write(f"\t{example_idx}. IDS: {ids[example_idx]}\n")
            # Truncate text to first 200 characters for readability
            #example_text = texts[example_idx][:200] + '...' if len(texts[example_idx]) > 200 else texts[example_idx]
            example_text = texts[example_idx]
            f.write(f"\t{example_idx}. TEXT: {example_text}\n")
        f.write(f"{'='*50}\n")
        f.write(f"{'='*50}\n")
        f.write(f"{'='*50}\n\n")

    print(f"  Logged info to: {info_file}")


def main():
    parser = argparse.ArgumentParser(description='Embedding generator')
    parser.add_argument('--media', type=str, default='movie', help='movie/book')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--type', type=str, default='all',
                       choices=[
                            'all', 
                            'genres', 
                            'plot',
                            'aspect',
                            'manifestation',
                            'definition',
                            'genres_plot', 
                            'aspect_definition_manifestation'
                            ],
                       help='Which embedding type to generate')

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Load data
    item_df = load_item_data(config['paths'][args.media]['item_ids'])
        
    plots_df = load_plots(item_df, config['paths'][args.media]['plots'], config['paths'][args.media]['item_identifier'])

    aspects_df = load_aspects_and_manifestations(config['paths'][args.media]['extractions'])

    # Merge aspects with item data to get genres
    aspects_df = aspects_df.merge(item_df[['item_id', 'genres']], on='item_id', how='inner')

    # Group aspects and manifestations by item (old method - separate columns)
    aspects_grouped = group_aspects_by_item(aspects_df, 'aspect')
    definition_grouped = group_aspects_by_item(aspects_df, 'definition')
    manifestations_grouped = group_aspects_by_item(aspects_df, 'manifestation')

    # Group aspect tuples by item (new method - preserving row structure)
    aspect_manifestation_grouped = group_aspect_tuples_by_item(
        aspects_df, ['aspect', 'manifestation'], separator=' - ', column_name='aspect_manifestation'
    )
    aspect_definition_grouped = group_aspect_tuples_by_item(
        aspects_df, ['aspect', 'definition'], separator=' - ', column_name='aspect_definition'
    )
    aspect_definition_manifestation_grouped = group_aspect_tuples_by_item(
        aspects_df, ['aspect', 'definition', 'manifestation'],
        separator=' - ', column_name='aspect_definition_manifestation'
    )

    # Merge all data together
    full_df = item_df[['item_id', 'genres']].copy()
    full_df = full_df.merge(plots_df[['item_id', 'plot']], on='item_id', how='left')
    full_df = full_df.merge(aspects_grouped, on='item_id', how='left')
    full_df = full_df.merge(definition_grouped, on='item_id', how='left')
    full_df = full_df.merge(manifestations_grouped, on='item_id', how='left')
    # Merge new tuple-based grouped data
    full_df = full_df.merge(aspect_manifestation_grouped, on='item_id', how='left')
    full_df = full_df.merge(aspect_definition_grouped, on='item_id', how='left')
    full_df = full_df.merge(aspect_definition_manifestation_grouped, on='item_id', how='left')

    print(f"\n\nfull_df.isna().any().any() --> {full_df.isna().any().any()}\n\n")
    full_df = full_df.fillna('')

    # Load embedding model
    model_device, _ = get_device()
    print(f"\nLoading embedding model: {config['embedding_model']}")
    model = SentenceTransformer(config['embedding_model'], trust_remote_code=True, device=model_device)
    
    model_name = config['embedding_model']

    output_dir = Path(config['paths'][args.media]['output_dir'])    
    batch_size = config['batch_size']

    print("\n" + "="*70)
    print("GENERATING EMBEDDINGS")
    print("="*70)

    # 1. Just genres
    if args.type in ['all', 'genres']:
        print("\n[1/8] Generating embeddings for: GENRES ONLY")
        texts = full_df['genres'].tolist()
        embeddings = generate_embeddings(texts, model, batch_size, "Genres")
        save_embeddings(full_df['item_id'].tolist(), embeddings, output_dir, 'embeddings_genres',
                       mode="GENRES", texts=texts, model_name=model_name)

    # 2. Just plot
    if args.type in ['all', 'plot']:
        print("\n[2/8] Generating embeddings for: PLOT ONLY")
        texts = full_df['plot'].tolist()
        embeddings = generate_embeddings(texts, model, batch_size, "Plot")
        save_embeddings(full_df['item_id'].tolist(), embeddings, output_dir, 'embeddings_plot',
                       mode="PLOT", texts=texts, model_name=model_name)

    # 3. Just aspect names (grouped by item (movie/book))
    if args.type in ['all', 'aspect']:
        print("\n[3/8] Generating embeddings for: ASPECT NAMES ONLY (grouped by item (movie/book))")
        # Filter out items without aspects
        df_with_aspects = full_df[full_df['aspect_text'] != ''].copy()
        texts = df_with_aspects['aspect_text'].tolist()
        embeddings = generate_embeddings(texts, model, batch_size, "Aspect names")
        save_embeddings(df_with_aspects['item_id'].tolist(), embeddings, output_dir, 'embeddings_aspect',
                       mode="ASPECT NAMES ONLY (grouped by item (movie/book))", texts=texts, model_name=model_name)
        
    # 4. Just definitions (grouped by item (movie/book))
    if args.type in ['all', 'definition']:
        print("\n[3.1/8] Generating embeddings for: DEFINITION ONLY (grouped by item (movie/book))")
        # Filter out items without definition
        df_with_definition = full_df[full_df['definition_text'] != ''].copy()
        texts = df_with_definition['definition_text'].tolist()
        embeddings = generate_embeddings(texts, model, batch_size, "Definition")
        save_embeddings(df_with_definition['item_id'].tolist(), embeddings, output_dir, 'embeddings_interpretation',
                       mode="DEFINITION ONLY (grouped by item (movie/book))", texts=texts, model_name=model_name)


    # 5. Just manifestation (grouped by item (movie/book))
    if args.type in ['all', 'manifestation']:
        print("\n[4/8] Generating embeddings for: MANIFESTATION ONLY (grouped by item (movie/book))")
        # Filter out items without manifestations
        df_with_manifestations = full_df[full_df['manifestation_text'] != ''].copy()
        texts = df_with_manifestations['manifestation_text'].tolist()
        embeddings = generate_embeddings(texts, model, batch_size, "Manifestations")
        save_embeddings(df_with_manifestations['item_id'].tolist(), embeddings, output_dir, 'embeddings_manifestation',
                       mode="MANIFESTATION ONLY (grouped by item (movie/book))", texts=texts, model_name=model_name)

    # 6. Genres + plot
    if args.type in ['all', 'genres_plot']:
        print("\n[5/8] Generating embeddings for: GENRES + PLOT")
        texts = [f"{g} - {p}" for g, p in zip(full_df['genres'], full_df['plot'])]
        embeddings = generate_embeddings(texts, model, batch_size, "Genres + Plot")
        save_embeddings(full_df['item_id'].tolist(), embeddings, output_dir, 'embeddings_genres_plot',
                       mode="GENRES + PLOT (String concat, then embedding)", texts=texts, model_name=model_name)


    # 7. Aspect + definition + manifestation (tuple-based, grouped by item (movie/book))
    if args.type in ['all', 'all_tuple', 'aspect_definition_manifestation']:
        print("\n[11/12] Generating embeddings for: ASPECT + DEFINITION + MANIFESTATION (tuple-based, grouped by item (movie/book))")
        df_with_data = full_df[full_df['aspect_definition_manifestation_text'] != ''].copy()
        texts = df_with_data['aspect_definition_manifestation_text'].tolist()
        embeddings = generate_embeddings(texts, model, batch_size, "Aspect + Definition + Manifestation")
        save_embeddings(df_with_data['item_id'].tolist(), embeddings, output_dir,
                       'embeddings_aspect_interpretation_manifestation',
                       mode="ASPECT + DEFINITION + MANIFESTATION (Tuple-based: aspect : definition : manifestation per row, newline separated)",
                       texts=texts, model_name=model_name)


    print("\n" + "="*70)
    print("ALL EMBEDDINGS GENERATED SUCCESSFULLY!")
    print(f"Output directory: {output_dir}")
    print("="*70)


if __name__ == '__main__':
    # Example usage:
    # python generate_embeddings.py --media movie
    main()
