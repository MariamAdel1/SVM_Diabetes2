import streamlit as st
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
df = pd.read_csv(r"D:\NTI_taskes\dataset\diabetes.csv")
df.head()
df.isna().sum()
df.info()
df.describe()
cols_with_zero=['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI']
for col in cols_with_zero:
    df[col]=df[col].replace(0,df[col].median())
df.describe()
df.head()
sns.heatmap(df.corr(), annot=True)
plt.show()
X=df[['Glucose','Insulin','BMI','Age']]
y=df['Outcome']
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)
X_train,X_test,y_train,y_test=train_test_split(X_scaled, y, test_size=0.2,stratify=y,random_state=42)  
for c in [0.1, 1, 10, 100]:
    svm = SVC(kernel='linear', C=c)
    svm.fit(X_train,y_train)
    acc = accuracy_score(y_test, svm.predict(X_test))
    print("C=",c," Accuracy=",acc)  
svm_model=SVC(kernel='linear',C=100)
svm_model.fit(X_train,y_train)
y_pred_svm=svm_model.predict(X_test)
accuracy_svm=accuracy_score(y_test,svm_model.predict(X_test))
print("SVM Accuracy:",accuracy_svm)
log_R=LogisticRegression(max_iter=1000)
log_R.fit(X_train,y_train)
y_pred_log=log_R.predict(X_test)
accuracy_log=accuracy_score(y_test,y_pred_log)
print("Logistic Regression Accuracy:",accuracy_log)

# --- Streamlit App UI ---
st.title('Diabetes Prediction System')
st.write('This is a machine learning project to predict diabetes.')
st.sidebar.header('Patient Data')

def user_input_features():
    
    glucose = st.sidebar.slider('Glucose Level', 0, 200, 120)
    insulin = st.sidebar.slider('Insulin', 0, 846, 79)
    bmi = st.sidebar.slider('BMI', 0.0, 67.1, 33.0)
    age = st.sidebar.slider('Age', 21, 81, 29)

    data = {
        
        'Glucose': glucose,
        'Insulin': insulin,
        'BMI': bmi,
        'Age': age
    }
    features = pd.DataFrame(data, index=[0])
    return features

# Get user input
input_df = user_input_features()

# Show user input
st.subheader('User Input parameters')
st.write(input_df)

# Prediction Button
if st.button('Predict'):
    # Standardize the user input data
    input_scaled = scaler.transform(input_df)
   
    
    # Make Prediction
    prediction=svm_model.predict(input_scaled)
    st.subheader('Prediction Result:')
    if prediction[0] == 0:
        st.success('The person is NOT Diabetic.')
    else:
        st.error('The person is Diabetic.')
