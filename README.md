# Bengali Poem Dataset
Stylometric research on Bengali Poems is still in its early stage of development. We have prepared a novel stylometric dataset, which has 6,070 poems of 137 poets stored in the textual format. To the best of our knowledge, this is the first stylometric dataset for Bengali poems. We are open to collaborating with you. Please feel free to open pull requests.

### Research Paper
Our first paper of this work has been published in the Proceedings of International Conference on Natural Language Processing and Information Retrieval ([NLPIR](http://nlpir.net)), 2022. The published paper can be found at this [link](https://shuhanmirza.com/files/NL069_NLPIR.pdf).

### Acknowledgement 
We thank the [bKash Limited](https://bkash.com) for funding this research partially.

## Project Evolution
Beyond the original dataset, this repository now includes implementation for:
- **Genre Classification**: Training a BanglaBERT model (see [banglabert_training.py](banglabert_training.py)) to classify Bengali poems.
- **Poetic Explainability**: Utilizes Llama-based poetic explainer ([llama_poetic_explainer.py](llama_poetic_explainer.py)).
- **Summarization**: mT5-based poem summarization ([mt5_summarization.py](mt5_summarization.py)).
- **Meter Extraction**: Automatic extraction of poetic meters ([meter_extraction.py](meter_extraction.py)).

## Getting Started
To train the genre classification model:
1. Ensure the dataset is prepared using [prepare_genre_data.py](prepare_genre_data.py).
2. Run [banglabert_training.py](banglabert_training.py).
3. Checkpoints will be saved in the `results/` directory (ignored by git due to file size).