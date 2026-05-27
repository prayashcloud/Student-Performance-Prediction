import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

#Loading the data

data=pd.read_csv("student_data.csv")

#Features and targets 

x= data[['studytime','absences','failures','G1','G2']]
y=data['G3']

#SPLit data

x_train,x_test,y_train,y_test=train_test_split(x,y, test_size=0.2,random_state=42)

#train model

model=LinearRegression()
model.fit(x_train,y_train)

#Streamlit example

st.title("🎓 EduInsight AI")

st.write("Student Performance prediction system")


#User input

studytime= st.slider("study time",1,2,5)
failures=st.slider("failures",0,5,0)
absences=st.slider("absences",0,30,5)
G1= st.slider("First period grade(G1)",0,20,10)
G2=st.slider("Second period grade(G2)",0,20,10)

#Creating input data frame

new_student=pd.DataFrame({
    'studytime':[studytime],
    'absences':[absences],
    'failures':[failures],
    
    'G1':[G1],
    'G2':[G2]
})

#Prediction Button


if st.button("Predict Final Grade"):
    prediction= model.predict(new_student)

    st.success(f"Predicted final Grades:{prediction[0]:.2f}/20")