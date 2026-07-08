# Professional Documentation for Spam Detection Repository
 

```markdown
# Spam Detection using RNN, Word2Vec & TF-IDF

A comprehensive comparative study of spam detection techniques using traditional machine learning (TF-IDF) and deep learning (RNN with Word2Vec embeddings) approaches.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Models](#models)
- [Results](#results)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## 🔍 Overview

This project implements and compares two distinct approaches for spam detection in SMS messages:
1. **Traditional ML**: TF-IDF vectorization with Logistic Regression
2. **Deep Learning**: RNN with pre-trained GloVe Word2Vec embeddings

Using the SMS Spam Collection dataset, this project demonstrates how different NLP techniques can achieve high accuracy in distinguishing spam from legitimate messages.

## ✨ Features

- **Dual Approach**: Compares traditional ML and deep learning methods
- **Pre-trained Embeddings**: Uses GloVe 100-dimensional word vectors
- **TF-IDF Vectorization**: With custom text preprocessing pipeline
- **RNN Architecture**: Single LSTM layer with dropout regularization
- **Comprehensive Metrics**: Accuracy, Precision, Recall for both approaches
- **Clean Code**: Well-commented Jupyter notebooks with step-by-step implementation

## 🛠️ Tech Stack

- **Python**: 3.8+
- **Deep Learning**: TensorFlow 2.13 / Keras
- **NLP**: NLTK, Gensim
- **Machine Learning**: Scikit-learn
- **Data Manipulation**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn (optional)
- **Notebook Environment**: Jupyter

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Clone the Repository
```bash
git clone https://github.com/Baaabaei/spam-detection-using-RNN-Word2Vec-TF-IDF.git
cd spam-detection-using-RNN-Word2Vec-TF-IDF
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Download Required Data
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
```

### Download Pre-trained GloVe Embeddings
The RNN notebook will automatically download GloVe embeddings using Gensim:
```python
import gensim.downloader as api
wv_model = api.load('glove-wiki-gigaword-100')  # ~500MB download
```

## 🚀 Usage

### 1. TF-IDF Approach (Traditional ML)

Open and run `tf-idf.ipynb`:

```python
# Load dataset
data = pd.read_csv('spam.csv', encoding='latin-1')
data = data.drop(['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], axis=1)
data.columns = ['label', 'text']

# Preprocessing function with stopwords
def clean_data(text):
    text = "".join([c for c in text if c not in string.punctuation])
    tokens = re.split('\W+', text)
    sw = stopwords.words('english')
    return [token for token in tokens if token not in sw]

# TF-IDF Vectorization
tfidf_v = TfidfVectorizer(analyzer=clean_data)
X = tfidf_v.fit_transform(data['text'])

# Train Logistic Regression
lr = LogisticRegression()
lr_model = lr.fit(X_train, y_train)

# Evaluate
y_pred = lr_model.predict(X_test)
print(f'Precision: {precision_score(y_test, y_pred, pos_label="spam")}')
print(f'Recall: {recall_score(y_test, y_pred, pos_label="spam")}')
```

### 2. RNN + Word2Vec Approach (Deep Learning)

Open and run `rnn_word2vec.ipynb`:

```python
# Load and preprocess data
data = pd.read_csv('spam.csv', encoding='latin-1')
data.columns = ['label', 'text']
labels = np.where(data['label']=='spam', 1, 0)

# Tokenization and padding
tokenizer = Tokenizer(num_words=10000)
tokenizer.fit_on_texts(X_train)
X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train))

# Load pre-trained GloVe embeddings
import gensim.downloader as api
wv_model = api.load('glove-wiki-gigaword-100')

# Build embedding matrix
embedding_matrix = np.zeros((max_words, 100))
for word, index in tokenizer.word_index.items():
    if index < max_words and word in wv_model:
        embedding_matrix[index] = wv_model[word]

# Build RNN model
model = Sequential()
model.add(Embedding(input_dim=10000, output_dim=100, 
                    weights=[embedding_matrix], trainable=False))
model.add(LSTM(32, dropout=0, recurrent_dropout=0))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', 
              metrics=['accuracy', Precision(), Recall()])

# Train
history = model.fit(X_train_seq_padded, y_train, 
                    batch_size=32, epochs=10,
                    validation_data=(X_test_seq_padded, y_test))
```

## 🧠 Models

### 1. TF-IDF with Logistic Regression
- **Preprocessing**: Removes punctuation, stopwords, tokenization
- **Vectorization**: TF-IDF with custom analyzer
- **Classifier**: Logistic Regression
- **Performance**: High precision (~99%) but moderate recall (~62%)

### 2. RNN with Word2Vec (GloVe)
- **Embeddings**: 100-dimensional GloVe pre-trained vectors
- **Tokenization**: Keras Tokenizer (10,000 vocabulary)
- **Architecture**:
  - Embedding Layer (non-trainable)
  - LSTM Layer (32 units)
  - Dense Layer (32 units, ReLU)
  - Output Layer (1 unit, Sigmoid)
- **Training**: 10 epochs, batch size 32
- **Performance**: ~98% validation accuracy

## 📊 Results

### TF-IDF + Logistic Regression
| Metric | Score |
|--------|-------|
| Precision | 98.97% |
| Recall | 61.94% |

### RNN + Word2Vec (GloVe)
| Metric | Score |
|--------|-------|
| Training Accuracy | ~99.5% |
| Validation Accuracy | ~98.3% |
| Validation Precision | ~95.7% |
| Validation Recall | ~91.0% |

### Model Comparison
| Aspect | TF-IDF + LR | RNN + Word2Vec |
|--------|-------------|----------------|
| **Interpretability** | High | Low |
| **Training Time** | Fast (< 1 min) | Moderate (5-10 min) |
| **Memory Usage** | Low | High (embeddings) |
| **Performance** | Good precision | More balanced |

## 📁 Project Structure

```
spam-detection-using-RNN-Word2Vec-TF-IDF/
│
├── rnn_word2vec.ipynb          # Deep learning approach notebook
├── tf-idf.ipynb                # Traditional ML approach notebook
├── spam.csv                    # SMS Spam Collection dataset
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── LICENSE                     # MIT License
```

## 🔬 Dataset

The SMS Spam Collection dataset contains:
- **Total messages**: 5,574
- **Spam messages**: 747 (13.4%)
- **Ham messages**: 4,827 (86.6%)
- **Source**: UCI Machine Learning Repository

## 🚧 Limitations & Future Work

### Current Limitations
- No hyperparameter tuning performed
- Simple LSTM architecture without dropout tuning
- TF-IDF recall could be improved
- No cross-validation implemented

### Future Improvements
- [ ] Implement hyperparameter optimization
- [ ] Add bidirectional LSTM/GRU layers
- [ ] Use custom Word2Vec trained on dataset
- [ ] Implement early stopping to prevent overfitting
- [ ] Add more classifiers (SVM, Random Forest)
- [ ] Deploy model as a web API
- [ ] Add performance visualization (confusion matrices, ROC curves)
- [ ] Implement cross-validation

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a new branch (`git checkout -b feature/improvement`)
3. Make your changes
4. Commit your changes (`git commit -am 'Add new feature'`)
5. Push to the branch (`git push origin feature/improvement`)
6. Open a Pull Request

### Guidelines
- Follow PEP 8 style guide
- Add comments to explain your code
- Update documentation as needed
- Test your changes

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Author

- **Baaabaei** - *Initial work* - [GitHub Profile](https://github.com/Baaabaei)

## 🙏 Acknowledgments

- **Dataset**: SMS Spam Collection from UCI Machine Learning Repository
- **Embeddings**: GloVe (Global Vectors for Word Representation)
- **Libraries**: TensorFlow, Scikit-learn, NLTK, Gensim

## 📞 Contact

For questions or feedback, please open an issue on GitHub.

---

**⭐ If you find this project useful, please consider giving it a star!**
```
