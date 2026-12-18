# Data Directory

This directory contains all data processing, extraction, and preparation pipelines for the recommendation experiments.

## Directory Structure

### `/aspect_extraction`
Contains the complete pipeline for extracting hidden aspects using Large Language Models (LLMs):
- **Prompts**: Prompts for LLM-based aspect extraction
- **Extraction pipeline**: Scripts to run the extraction process at scale
- **Output cleaning**: Scripts to clean and normalize LLM outputs

#### Running the Extraction Pipeline
Execute `sh run.sh` to perform hidden aspect extraction using the `qwen3:30b-a3b` model. In `extractor.py`, set `item_type = 'book'` or `item_type = 'movie'` to extract hidden aspects for books (DBBook dataset) or movies (MovieLens-1M dataset), respectively. 

### `/data_textual_features`
Contains all textual data and generated embeddings:
- `extractions_and_plots_[MEDIA]`: Contains plots and extracted hidden aspects for media type [MEDIA] (MOVIES or BOOKS).
- `create_embeddings`: Scripts to create embeddings for each experimental configuration.
- `embeddings_output_[DATASET]`: Contains the generated embeddings for dataset [DATASET] used in the experiments, created using the scripts in `create_embeddings` and the [nomic-ai/nomic-embed-text-v1](https://huggingface.co/nomic-ai/nomic-embed-text-v1) model. Each folder represents a configuration (e.g., `embeddings_plot/`) where each item has its own embedding file in .npy format (e.g., `1.npy`). The embeddings generated here are used as side features for the recommendation systems.

#### Generating Embeddings
```bash
cd create_embeddings
# For MovieLens-1M
python generate_embeddings.py --media movie
# For DBBook
python generate_embeddings.py --media book
```

### `/data_dbbook` and `/data_movielens1m`
Contains the dataset preparation pipelines for DBBook and MovieLens-1M:
- **Notebooks**: Jupyter notebooks for data exploration and dataset creation (`process_dbbook.ipynb` and `process_ml1m.ipynb`).
- **Original data**: Raw DBBook data files (e.g., user-item interactions).

The raw MovieLens-1M data is not included, since its license does not allow redistribution. Download it from [GroupLens](https://grouplens.org/datasets/movielens/1m/) and extract it into `data_movielens1m/` (this creates `data_movielens1m/ml-1m/`):
```bash
cd data_movielens1m
wget https://files.grouplens.org/datasets/movielens/ml-1m.zip
unzip ml-1m.zip
```

The generated splits for cross-validation experiments are not included in the repository: running the notebooks creates them in `processed_dbbook_CV/` and `processed_movielens_1m_CV/`. They must then be copied to `mmrec_exp/mmrec/data_dbbook` and `mmrec_exp/mmrec/data_ml1m` for use in the experiments (see `mmrec_exp/README.md`).


## Installation
The file `requirements_data.txt` contains all dependencies required for hidden aspect extraction with LLM, embedding generation with the sentence-transformer library, and related tasks.

This project uses Conda as the environment management system with Python 3.11.8 and CUDA 12.4.

To install the required dependencies:
```bash
conda create -n data_env python=3.11.8
sh install_requirements.sh
```