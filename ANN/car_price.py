import pandas as pd
import numpy as np
import tensorflow as tf
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

#Load dataset
df=pd.read_csv(r"E:\AVSCODE\deep learning\ANN\car_purchasing.csv", encoding='latin1')

# Data preprocessing
x=df.iloc[:,3:-1].values
y=df.iloc[:,-1].values.reshape(-1,1)

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.20,random_state=0)

sc_x=StandardScaler()
sc_y=StandardScaler()

x_train=sc_x.fit_transform(x_train)
x_test=sc_x.transform(x_test)
y_train=sc_y.fit_transform(y_train)
y_test=sc_y.transform(y_test)

ann=tf.keras.models.Sequential()
ann.add(tf.keras.layers.Dense(6, activation='relu', input_dim=x_train.shape[1]))
ann.add(tf.keras.layers.Dense(6,activation='relu'))
ann.add(tf.keras.layers.Dense(4,activation='relu'))
ann.add(tf.keras.layers.Dense(1))

ann.compile(optimizer='adam', loss="mse", metrics=["mse"])
ann.fit(x_train,y_train, batch_size=32, epochs=15, validation_data=(x_test,y_test))

st.title("Car Price Prediction App")

st.sidebar.header("Input Features")
gender=st.sidebar.number_input("gender", min_value=0)
age=st.sidebar.number_input("age", min_value=0, max_value=100, step=1)
annual_Salary=st.sidebar.number_input("annual Salary",min_value=1000)
credit_card_debt=st.sidebar.number_input("credit card debt",min_value=1000)
net_worth=st.sidebar.number_input("net worth",min_value=1000)

# Transform the user input
user_data=np.array([[gender, age, annual_Salary, credit_card_debt, net_worth ]])
user_data=sc_x.transform(user_data)

# predict churn
if st.button("Predict"):
    prediction=ann.predict(user_data)
    prediction=sc_y.inverse_transform(prediction)
    st.write(f"The car price prediction is: **{prediction}**")
    
    y_pred=ann.predict(x_test)
    r2=r2_score(y_test,y_pred)
    st.write(f"Model Performance: **{r2}**")
