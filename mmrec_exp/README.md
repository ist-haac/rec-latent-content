# Experiment MMREC

This directory contains the implementation and training scripts for recommendation systems used in our experiments.

## Directory Structure


### `/mmrec`
Main package containing the [MMRec framework](https://github.com/enoche/MMRec), data, and experiment execution scripts:

- **`/data_dbbook` and `/data_ml1m`**: DBBook and MovieLens-1M dataset files formatted for model training (interaction files (.inter), side feature embeddings, etc.). These files are copied from the main `/data/data_dbbook` and `/data/data_movielens1m` directories (see [Preparing the Data](#preparing-the-data)).

- **`/src`**: [MMRec](https://github.com/enoche/MMRec) framework source code with the following additional files:
   - **config.py**: Main configuration handler for models, side features, and parameters.
   - **get_results.py**: Script to calculate experiment results and save them in CSV format.
   - **run.py**: Main training script used to execute the experiments.

### `/requirements`
Contains requirements files and installation scripts for the recommender systems.

## Installation
The file `requirements/requirements_experiment.txt` contains all dependencies required to run the recommender system experiments.

This project uses Conda as the environment management system with Python 3.11.8 and CUDA 12.4.

To install the dependencies:
```bash
conda create -n rec_env python=3.11.8
cd requirements
sh install_requirements_experiment.sh
```

## Preparing the Data
To keep the repository small, the cross-validation splits are not included: they are generated deterministically by the data notebooks. Only the user-user graphs used by DRAGON (`user_graph_dict_fold_[k].npy` and `ml1m_user_graph_dict_fold_[k].npy`) are included.

1. Run the fold-generation cells (from the one loading `plot_ml1m_ratings.inter` / `dbbook.inter` onwards) of `data/data_movielens1m/process_ml1m.ipynb` and `data/data_dbbook/process_dbbook.ipynb`. They create `processed_movielens_1m_CV/` and `processed_dbbook_CV/`.
2. Copy the generated folds into this directory (from the repository root):
   ```bash
   cp -r data/data_movielens1m/processed_movielens_1m_CV/processed_movielens_1m_fold_[0-9] mmrec_exp/mmrec/data_ml1m/
   cp -r data/data_dbbook/processed_dbbook_CV/processed_dbbook_fold_[0-9] mmrec_exp/mmrec/data_dbbook/
   ```

The user-user graphs can also be regenerated with `mmrec/data_helpers/dualgnn-gen-u-u-matrix.py` (`python dualgnn-gen-u-u-matrix.py -d processed_movielens_1m`, `-d processed_dbbook`), but neighbours with the same weight may come out in a different order, so DRAGON results may slightly differ from the reported ones.

## Usage

### Running Experiments

1. **Run experiment for a specific model and dataset, specifying an output directory**:
   ```bash
   cd mmrec/src
   python run.py --model VBPR --dataset DBBOOK --basedir MY_EXPERIMENT_DIR
   ```

2. **Run experiments for all models on a specific dataset**:
   ```bash
   cd mmrec/src
   python run.py --dataset DBBOOK --basedir MY_EXPERIMENT_DIR_ALL_MODELS
   ```

3. **Extract results**:
   
   If `python run.py --model VBPR --dataset DBBOOK --basedir MY_EXPERIMENT_DIR` has been executed (single model):
   ```bash
   cd mmrec/src
   python get_results.py --model VBPR --dataset DBBOOK --folder MY_EXPERIMENT_DIR_ALL_MODELS
   ```

   If `python run.py --dataset DBBOOK --basedir MY_EXPERIMENT_DIR_ALL_MODELS` has been executed (all models):
   ```bash
   cd mmrec/src
   python get_results.py --dataset DBBOOK --folder MY_EXPERIMENT_DIR_ALL_MODELS
   ```

   After running `get_results.py`, the following CSV files will be created:
   - `average_results.csv`: Averaged results for all accuracy metrics at cutoffs $k \in \{10, 20\}$
   - `average_results_beyond.csv`: Averaged results for all beyond-accuracy metrics at cutoffs $k \in \{10, 20\}$
   - `single_results.csv`: Results for each fold on all accuracy metrics at cutoffs $k \in \{10, 20\}$
   - `single_results_beyond.csv`: Results for each fold on all beyond-accuracy metrics at cutoffs $k \in \{10, 20\}$ 


### Feature Configurations

After running an experiment (e.g., `python run.py --model VBPR --dataset DBBOOK --basedir MY_EXPERIMENT_DIR`), the script will create the directory `MY_EXPERIMENT_DIR/VBPR/RESULTS` containing results for all feature configurations for each fold (one subdirectory per configuration):
- `genres`: Genre information
- `plot`: Plot information
- `genres_aspect`: Genres + Aspect Name information
- `genres_interpretation`: Genres + Interpretation information
- `genres_manifestation`: Genres + Manifestation information
- `plot_aspect`: Plot + Aspect Name information
- `plot_interpretation`: Plot + Interpretation information
- `plot_manifestation`: Plot + Manifestation information
- `genres_plot_aspect`: Genres + Plot + Aspect Name information
- `genres_plot_interpretation`: Genres + Plot + Interpretation information
- `genres_plot_manifestation`: Genres + Plot + Manifestation information
- `genres_plot_aspect_interpretation_manifestation`: Genres + Plot + Aspect + Interpretation + Manifestation information