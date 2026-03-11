import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

port_stem = PorterStemmer()

def stemming(content):
    stemmed_content = re.sub('[^a-zA-Z]', ' ', str(content))
    stemmed_content = stemmed_content.lower().split()
    stemmed_content = [port_stem.stem(word) for word in stemmed_content if word not in stopwords.words('english')]
    return ' '.join(stemmed_content)

st.title("Fake News Detector")

try:
    model = pickle.load(open("model.pkl", "rb"))
    vect = pickle.load(open("vector.pkl", "rb"))
    
    user_input = st.text_area("Enter News:")
    if st.button("Predict"):
        cleaned = stemming(user_input)
        prediction = model.predict(vect.transform([cleaned]))
        st.write("Reliable" if prediction[0] == 0 else "Unreliable")
except FileNotFoundError:
    st.error("Please run 'train.py' first to create the model files!")