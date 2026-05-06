Fake News Prediction System
A machine learning pipeline that classifies news articles as real or fake using TF-IDF vectorisation and classical NLP classifiers. Built with Python, scikit-learn, and NLTK.

🧠 How it works
Raw news articles are cleaned and preprocessed using NLTK, converted to numerical features via TF-IDF, and classified using Logistic Regression and Multinomial Naïve Bayes — both tuned with 5-fold cross-validated grid search. The best model is selected on a held-out dev set and evaluated once on a final test set.
Fake.csv + True.csv  →  Clean + Lemmatise  →  TF-IDF  →  LR / NB  →  Predict

📁 Project structure
Fake-News-Prediction-System/
├── fake_news_classifier.py   # Main pipeline script
├── Fake.csv                  # Fake news articles dataset
├── True.csv                  # Real news articles dataset
├── requirements.txt          # Python dependencies
└── README.md

🗂️ Dataset
FileLabelDescriptionFake.csv0Fake/fabricated news articlesTrue.csv1Verified real news articles
Both files are concatenated, shuffled, and split into 70% train / 20% dev / 10% test with stratification to preserve class balance.

Dataset source: Fake and Real News Dataset — Kaggle


⚙️ Pipeline steps
1. Data loading & labelling
Reads both CSVs, assigns binary labels (0 = fake, 1 = real), concatenates, and shuffles with random_state=42 for reproducibility.
2. Text cleaning

Removes Reuters bylines
Lowercases all text
Strips URLs with re.sub
Removes non-alphabetic characters

3. NLTK preprocessing

Tokenises with word_tokenize
Removes English stopwords
Keeps only alphabetic tokens
Lemmatises with WordNetLemmatizer

4. TF-IDF vectorisation
Fit only on the training set to prevent data leakage. max_features=5000, English stopwords applied.
5. Model training
Both models are tuned using GridSearchCV with 5-fold CV:
ModelHyperparameterSearch spaceLogistic RegressionC (regularisation)0.01, 0.1, 1, 10Multinomial Naïve Bayesalpha (Laplace smoothing)0.1, 0.5, 1.0, 2.0
6. Evaluation
The model with higher dev accuracy is selected and evaluated once on the held-out test set. Metrics reported: accuracy, precision, recall, F1, and confusion matrix.

📊 Results
ModelDev Accuracy (approx.)Logistic Regression~98–99%Multinomial Naïve Bayes~93–95%
Logistic Regression consistently outperforms NB on sparse TF-IDF features for this dataset.

🚀 Getting started
Prerequisites

Python 3.8+
pip

Installation
bashgit clone https://github.com/your-username/Fake-News-Prediction-System.git
cd Fake-News-Prediction-System
pip install -r requirements.txt
NLTK data downloads (one-time)
pythonimport nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
Run the pipeline
bashpython fake_news_classifier.py

🔍 Inference
Use the predict_news() function to classify any article text:
pythonresult = predict_news("New York governor questions the constitutionality of federal tax overhaul")
print(result)  # → REAL ✅
The function applies the same cleaning and vectorisation steps used during training before passing text to the best-fit model.

📦 Requirements
pandas
numpy
matplotlib
seaborn
scikit-learn
nltk
Install all at once:
bashpip install -r requirements.txt

🧪 Visualisations generated

Class distribution bar chart (Fake vs Real)
Text length histograms per class
Top 20 TF-IDF feature importance
Train / dev / test split bar chart
Model comparison (dev accuracy)
Confusion matrix heatmap


⚠️ Limitations

Domain-specific: Trained on a specific news corpus — may not generalise well to social media posts or other article styles.
Lexical bias: The model learns word patterns, not factual truth. A well-written fake article may still be misclassified.
Static vocabulary: TF-IDF is fit at training time; novel vocabulary in new articles is ignored.
No deep semantics: No contextual understanding — unlike transformer-based models (BERT, RoBERTa).


🔭 Possible extensions

Replace TF-IDF with sentence embeddings (sentence-transformers)
Fine-tune a BERT-based classifier for higher accuracy
Add a simple web interface with Gradio or Streamlit
Integrate explainability tools (LIME, SHAP) to show which words drive predictions


📄 License
MIT License — see LICENSE for details.
