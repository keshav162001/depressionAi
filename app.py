from flask import Flask, request, render_template
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources (first run only)
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')   # fix for new NLTK versions
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

app = Flask(__name__)

# -------------------------------
# Load the pre-trained ML model & TF-IDF vectorizer
# -------------------------------
try:
    with open('svm.pkl', 'rb') as model_file:
        model = pickle.load(model_file)

    # Update filename according to your project: "tfidf.pkl" or "vectorizer.pkl"
    with open('tfidf.pkl', 'rb') as vec_file:
        tfidf_vectorizer = pickle.load(vec_file)

    print('✅ Model and TF-IDF vectorizer loaded successfully!')
except FileNotFoundError:
    print("❌ Error: Model files not found. Please check svm.pkl / tfidf.pkl")
except Exception as e:
    print("❌ Error: An unexpected error occurred -", str(e))


# -------------------------------
# Text Preprocessing Functions
# -------------------------------
def remove_punctuations(text):
    """Remove punctuation from text"""
    translator = str.maketrans('', '', string.punctuation)
    return text.translate(translator)

def remove_stopwords(tokens):
    """Remove stopwords and lowercase the tokens"""
    return [word.lower() for word in tokens if word.lower() not in stop_words]

def lemmatize_tokens(tokens):
    """Lemmatize list of tokens"""
    return [lemmatizer.lemmatize(word) for word in tokens]

def preprocess_text(text):
    """Full preprocessing pipeline"""
    # remove punctuations
    text = remove_punctuations(text)
    # tokenize
    tokens = word_tokenize(text)
    # remove stopwords
    tokens = remove_stopwords(tokens)
    # lemmatize
    tokens = lemmatize_tokens(tokens)
    # join back into single string
    return " ".join(tokens)


# -------------------------------
# Flask Routes
# -------------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['text']
    preprocessed_text = preprocess_text(text)

    # Transform input with TF-IDF
    test_vector = tfidf_vectorizer.transform([preprocessed_text])

    # Prediction
    prediction = model.predict(test_vector)[0]

    print('------- PREDICTION ----:', prediction)

    if prediction == 1:
        result = 'Depressed'
    else:
        result = 'Not Depressed'

    return render_template('index.html', text=text, result=result)


# -------------------------------
# Run Flask App
# -------------------------------
if __name__ == '__main__':
    app.run(debug=True)
