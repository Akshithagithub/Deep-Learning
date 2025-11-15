import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt
import os

# Title
st.title("😊 Emotion Detection App")
st.write("upload an image to check whether the person is **Happy** or **Not Happy**! ")

model=tf.keras.models.load_model(r"C:\Users\akshi\OneDrive\Desktop\happy_model.keras")

# File uploader
uploaded_file=st.file_uploader("choose an image...", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    #DIsplay uploaded image
    st.image(uploaded_file, caption='Uploaded Image', use_container_width=True)
    st.write("")
    st.write("Classifying..")
    
    # Preprocess image
    img=image.load_img(uploaded_file, target_size=(200,200))
    x=image.img_to_array(img)
    x=np.expand_dims(x,axis=0)
    x=x/200.0
    
    #prediction
    val=model.predict(x)
    
    # Display result
    if val<0.5:
        st.success("😊 The person is **Happy!**")
    else:
        st.error("😐 The person is **Not Happy.**")   