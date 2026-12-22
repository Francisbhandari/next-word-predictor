# Next Word Predictor

A TensorFlow and Keras project that trains an LSTM-based language model to predict the next word in a sentence. The included corpus contains short, synthetic English sentences, and the notebook demonstrates both greedy (`argmax`) and temperature-based text generation.

## Repository files

- `next_word_predictor.ipynb` - notebook containing data preparation, model training, prediction, and model saving.
- `corpus.txt` - training text used by the notebook.

## Model

The notebook builds a sequential neural network with:

1. A Keras `Embedding` layer with 150-dimensional vectors.
2. One `LSTM` layer with 256 units.
3. A 256-unit `Dense` layer with sigmoid activation.
4. An output `Dense` layer with softmax activation over the tokenizer vocabulary.

The model is compiled with the Adam optimizer and categorical cross-entropy loss. Training is run for 100 epochs, and training accuracy and loss are plotted after fitting.

## Requirements

- Python 3
- TensorFlow / Keras
- NumPy
- Matplotlib
- Jupyter Notebook or JupyterLab

Install the Python dependencies with:

```bash
pip install tensorflow numpy matplotlib jupyter
```

## Getting started

1. Clone the repository:

   ```bash
   git clone https://github.com/Francisbhandari/next-word-predictor.git
   cd next-word-predictor
   ```

2. Start Jupyter:

   ```bash
   jupyter notebook
   ```

3. Open `next_word_predictor.ipynb`.
4. Run the notebook cells from top to bottom.

The notebook reads `corpus.txt` relative to the notebook's working directory. Run it from the repository directory so that the corpus and generated model paths resolve correctly.

## Usage

The notebook:

- tokenizes the text with `tensorflow.keras.preprocessing.text.Tokenizer`;
- creates prefix sequences for the next-word prediction task;
- pads sequences to a consistent length;
- converts labels to categorical vectors;
- trains the LSTM model;
- generates continuations from prompts such as `cat`, `they`, and `market`;
- saves the trained model as `text_generation_model.keras`.

Greedy generation selects the highest-probability next word repeatedly. Temperature sampling controls randomness by reshaping the predicted probability distribution before sampling.

## Example

```python
test = "they"

for _ in range(10):
    test1 = pad_sequences(
        tokenizer.texts_to_sequences([test]),
        maxlen=max_length - 1,
        padding="pre",
    )
    predicted_index = np.argmax(model.predict(test1)[0])

    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            test = test + " " + word
            break

print(test)
```

The generated output will vary based on training and model state.
