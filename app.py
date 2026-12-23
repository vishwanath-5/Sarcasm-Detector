import streamlit as st
import sys
from model import MyModel
sys.modules['__main__'].MyModel = MyModel
import helper

st.title('Sarcastic News Headlines Detector')

text = st.text_input("Please Enter the text: ", "")

if st.button('Predict'):
    if text.strip():
        prediction = helper.predict(text)
        if prediction==1:
            st.header("It is Sarcastic")
        else:
            st.header("It is not Sarcastic")
    else:
        st.warning("Please enter some text!")