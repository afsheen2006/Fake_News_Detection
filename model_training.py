import pandas as pd
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier

print("Starting Training...")
nltk.download('stopwords')
port_stem = PorterStemmer()
stop_words = set(stopwords.words('english'))

def stemming(content):
    stemmed_content = re.sub('[^a-zA-Z]', ' ', str(content))
    stemmed_content = stemmed_content.lower().split()
    stemmed_content = [port_stem.stem(word) for word in stemmed_content if word not in stop_words]
    return ' '.join(stemmed_content)

# Load Data
df = pd.read_csv("data.csv")
df = df.fillna(" ")
df["text"] = df["text"].apply(stemming)

# Train
vectorizer = TfidfVectorizer()
x = vectorizer.fit_transform(df["text"])
y = df["label"]
model = DecisionTreeClassifier()
model.fit(x, y)

# Save
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vector.pkl", "wb"))
print("Done! 'model.pkl' and 'vector.pkl' created.")