# LLM-based Textual Augmentation of Item Representations with Hidden Narrative Content for Recommender Systems

This repository contains the code and experiments for extracting latent narrative dimensions (hidden aspects) from textual data (movie plots and book plots) using Large Language Models (LLMs) and evaluating their impact on recommendation system performance.

## Repository Structure

### `/data`

Contains all data processing, LLM hidden aspects extraction, and preparation pipelines:
- **/aspect_extraction**: LLM-based hidden aspect extraction pipeline, including prompts, extraction scripts, and output cleaning utilities
- **/data_textual_features**: Movie and book plots used for hidden aspect extraction, extracted hidden aspects, and scripts to create embeddings for each configuration.
- **/data_dbbook**: Notebooks and scripts to process the DBBook dataset for training recommender systems, including original data
- **/data_movielens1m**: Notebooks and scripts to process the MovieLens-1M dataset for training recommender systems, including original data

For detailed information, please refer to `/data/README.md`.

---

### `/mmrec_exp`
Contains the [MMRec framework](https://github.com/enoche/MMRec) with recommendation system implementation, training scripts, and experiment execution utilities.

For detailed information, please refer to `/mmrec_exp/README.md`.

---
### `/result_analysis`
Contains scripts for result analysis, statistical evaluation, and visualization.

For detailed information, please refer to `/result_analysis/README.md`.
