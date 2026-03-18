import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding,SimpleRNN,Dense
from tensorflow.keras.models import load_model

## Load ImDB datasets word index
word_index=imdb.get_word_index()
reversed_word_index={value:key for key,value in word_index.items()}

model = load_model('simple_rnn.imbd.h5')


#step2:Helper functions
# function to decoded reviews
def decoded_review(encoded_review):
    return ' '.join([reversed_word_index.get(i - 3, '?') for i in encoded_review])

## Function to Preprocess user input
def proprocess_text(text):
    words=text.lower().split()
    encoded_review=[word_index.get(word,2)+3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review],maxlen=500)



### prediction function
def predict_sentiment(review):
    preprocessed_input=proprocess_text(review)
    prediction=model.predict(preprocessed_input)

    sentiment='Positive' if prediction[0][0] > 0.5 else 'Negative'

    return sentiment,prediction[0][0]

import streamlit as st
## streamlit app
#streamlit app
st.title('IMDB movie Review Sentiment Analysis')
st.write('Enter a movie review to classify it as positive or negative.')

## user Input
user_input = st.text_area('Movie Review')

if st.button('Classify'):
    preprocessed_input=proprocess_text(user_input)

    ## make prediction
    prediction=model.predict(preprocessed_input)
    sentiment="Positive" if prediction[0][0] > 0.5 else 'Negative'

    ## Display the result
    st.write(f'Sentiment:{sentiment}')
    st.write(f'Prediction Score:{prediction[0][0]}')

else:
    st.write('Please enter a movie review')