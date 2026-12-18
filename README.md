# Enhancing Recommender Systems through LLM-based Item Representation Augmentation with Latent Narrative Signals

For personalized recommendation, conventional systems underuse the knowledge embedded in items, relying mainly on explicit features and surface-level 
information extracted from descriptions and reviews. Yet item descriptions can convey far richer content, especially in narrative domains such as movies 
and books, where plots convey unstated information that has great potential to impact user preferences. To fully exploit this additional content, 
we introduce a novel LLM-driven augmentation framework that uncovers latent narrative structures embedded in textual descriptions.
Our framework extracts hidden aspects representing narrative patterns and their concrete manifestations, capturing implicit semantic, affective, 
and experiential signals that a surface analysis of items' metadata does not reveal.
These signals are then transformed into semantic embeddings and injected into hybrid recommender architectures.
We evaluate our approach on MovieLens 1M (6,040 users and 2,209 movies) and DBbook (6,179 users and 4,217 books) across nine recommendation algorithms. 
Latent aspect augmentation yields consistent, statistically significant accuracy gains on most recommenders. Among recent state-of-the-art recommenders, DRAGON gains up to +32.3% in Recall, SMORE up to +6.9% in nDCG, and PGL up to +8.3% in Precision.
The concrete manifestations of these aspects produce the strongest gains among the different types of latent content we consider. Improvements also extend to recommendation novelty (EPC), while diversity results vary by model. Simpler models, such as VBPR, show limited sensitivity to this additional information.
Overall, our findings show that latent narrative structures in item metadata constitute a rich recommendation signal, particularly for advanced hybrid recommender systems.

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
