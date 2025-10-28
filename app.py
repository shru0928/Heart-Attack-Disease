import streamlit as st
import pandas as pd
import numpy as np
import pickle
import base64

#Function to download Link for a DataFrame as a CSV file
def get_binary_file_downloader_html(df):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()  # some strings <-> bytes conversions necessary here
    href = f'<a href="data:file/csv;base64,{b64}" download="presdicy=tions.csv">Download Predictions CSV File</a>'
    return href

st.title("Heart Disease Predictor")
tab1,tab2,tab3 = st.tabs(['Predict', 'Bulk Predict', 'Model Information'])

with tab1:
    age = st.number_input("Age(years)", min_value=0, max_value=150)
    sex = st.selectbox("Sex", ["Male", "Female"])
    chest_pain_type = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"])    
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300)
    cholesterol = st.number_input(" Serum Cholesterol (mm/dl)", min_value = 0)
    fasting_bs = st.selectbox("Fasting Blood Sugar", ["<= 120 mg/dl", "=> 120 mg/dl"])
    resting_ecg = st.selectbox("Resting ECG Results", ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
    max_hr = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=202)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"])
    oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=10.0)
    st_slope = st.selectbox("Slope of the Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])


#Convert categorical inputs to numeric
sex = 0 if sex == "Male" else 1
chest_pain = ["Atypical Angina", "Non-Anginal Pain", "Asymptomatic", "Typical Angina"].index(chest_pain_type)
fasting_bs = 1 if fasting_bs == "> 120 mg/dl" else 0
resting_ecg = ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"].index(resting_ecg)
exercise_angina = 1 if exercise_angina == "Yes" else 0
st_slope = ["Upsloping", "Flat", "Downsloping"].index(st_slope)

#Creae a DataFrame with user inputs
input_data = pd.DataFrame({

    'Age': [age],
    'Sex': [sex],
    'ChestPainType': [chest_pain],
    'RestingBP': [resting_bp], 
    'Cholesterol': [cholesterol],
    'FastingBS': [fasting_bs],
    'RestingECG': [resting_ecg],
    'MaxHR': [max_hr],
    'ExerciseAngina': [exercise_angina], 
    'Oldpeak': [oldpeak],
    'ST_Slope': [st_slope]
})



algonames = ['Decision Tree', 'Random Forest', 'Logistic Regression', 'Support Vector Machine']
modelnames = ['DecisionTree.pkl', 'RandomForest.pkl', 'LogisticRegression.pkl', 'SVM.pkl']

predictions = []
def predict_heart_disease(data):
    for modelname in modelnames:
        model = pickle.load(open(modelname, 'rb'))
        prediction = model.predict(data)
        predictions.append(prediction[0])
    return predictions


# Create a submit button to make predictions
if st.button("Submit"):
    st.subheader('Results.....')
    st.markdown('----------------------')

    results = predict_heart_disease(input_data)

    for i in range(len(predictions)):
        st.subheader(algonames[i])
        if results == 0:
            st.write("No Heart Disease Detected.")
        else:
            st.write("Heart Disease Detected.")
        st.markdown('--------------------')
    


with tab2:
    st.title("Upload CSV File")

    st.subheader('Instructions to note before uploading the file:')
    st.info("""
            1. NO Nan values allowed.
            2. Total 11 features in this order ('Age', 'Sex', 'ChestPainType','RestingBP', 'Cholestrol', 'FastingBP', 'RestingECG', 'MaxHR', 'ExerciseAngia','Oldpeak', 'ST_Slope').\n
            3. Check the spelling of the features names.
            4. Feature vaues conventions:\n
                 - Age: age of the patiennt [years]\n
                 - Sex: sex of the patient [0; Male, 1: Female]\n
                 - ChestPainType: chest pain type [3: Typical Angina, 0: Atypical Angina, 1: Non-Anginal Pain, 2: Asymptomatic]\n
                 - RestingBP: resting blood pressure [mm Hg]\n
                 - Cholestrol: serum cholestrol [mm/dl]\n
                 - FastingBS: fasting blood sugar[1: if FatingBS > 120 mg/dl, 0: otherwise]\n
                 - RestingECG: resting electrocardiogram results [0; Normal, 1: ST-T Wave Abnormality, 2: Left Ventricular Hypertrophy]\n
                 - MaxHR: maximum heart rate achieved [Numeric value between 60 and 202]\n
                 - ExerciseAngina: exercise-induced angina [1: Yes, 0: No]\n
                 - Oldpeak: oldpeak = ST [Numeric value measured in depression]\n
                 - ST_Slope: slope of the peak exercise ST segment [0: Upsloping, 1: Flat, 2: Downsloping]\n
            

            """)
    # Create a file uploader in the sidebar
    uploaded_file = st.file_uploader("Upload a CSV file", type="csv")
    if uploaded_file is not None:
        #Read the uploaded CSV file into a DataFrame
        input_data = pd.read_csv(uploaded_file)
        model = pickle.load(open('LogisticRegression.pkl', 'rb'))


        #Ensurig that the input DataFrame matches the expected columns and formats
        expected_columns = ['Age', 'Sex', 'ChestPainType','RestingBP', 'Cholestrol', 'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina','Oldpeak', 'ST_Slope' ]

        if set (expected_columns).issubset(input_data.columns):

         input_data['Prediction LR'] = ''

         for i in range(len(input_data)):
                arr = input_data.iloc[i,:-1].values
                input_data['Prediction'][i] = model.predict([arr])[0]
         input_data.to_csv('PredictedHeart.csv')


         # Display the predictions
         st.subheader("Predictions:")
         st.write(input_data)


         #Create a button to download the uploaded CSV file
         st.markdown(get_binary_file_downloader_html(input_data), unsafe_allow_html=True)
        else:

             st.warning("Please make sure the uploaded file has the correct columns,")
        
      


    else:
        st.info("Upload a SV file to get predictions.")
with tab3:
    import plotly.express as px
    data = {'Decision Tree': 80.97, 'Random Forest': 87.50, 'Logistic Regression': 85.86, 'Support Vector Machine': 84.22}
    Models = list(data.keys())
    Accuracies = list(data.values())
    df = pd.DataFrame(list(zip(Models,Accuracies)), columns = ['Models', 'Accuracies'])
    fig = px.bar(df, y='Accuracies', x='Models')
    st.plotly_chart(fig)


        
       
 