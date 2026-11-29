# now for creating frontened we can use html,css,javascript,backend as jyango,flask
# ab fastly iska frontened banane kk liye use krenge streamlit
# kyuki pickling ke liye joblib use kiya tha isliye unpickling ke liye bhi yahi use krenge 
# streamlit ui add krke deta h 
import streamlit as st
import pandas as pd
import joblib

# sabse pehle model ko load kr lenge 

model = joblib.load("KNN_heart.pkl")
scalar = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

# ab model aa chuka now let's collect the data toh collect krne ke liye sabse pehle UI create krenge 

st.title("Heart stroke prediction")

# title ke st.markdown likhenge jisse jo subtitle h wo dikh jayega 

st.markdown("Provide the following details") 

# ab jo detail lenge wo apne data ko dekhte hue lenge jo data tha uske hesab se 

age= st.slider("Age",18,100,40) # Slider se koi bhi insan slide krke apni age de skta isme 40 pe wo wo setup rahega aur 18 se 40 ja skta 
sex = st.selectbox("SEX",['M','F']) #ab slectbox lenge kyuki isme koi ek cheez choose krni M or F
chest_pain = st.selectbox("Chest Pain Type",["ATA","NAP","TA","ASY"]) # chest paintype alag alga the toh toh jo bhi wo chestpain type dega wha 1 likh denge baki jagah automatic 0 fill out ho jayega
resting_bp = st.number_input("Resting Blood Pressure(mm Hg)",80,200,120) # resting bp wahi no input me lega wo kyuki wo numeric term tha isliye use kiya 
cholesterol = st.number_input("Cholesterol (mg/dl)",100,600,200) # ab firse ye continuous variable tha toh iske st.number input use krenge yaha 100 se 200 range rahegi aur 200 given rahega
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL",[0,1]) # fasting bs me ya toh vo 0 hoga ya h blood sugar
resting_ecg = st.selectbox("Resting ECG",["Normal","ST","LVH"]) # normal data me toh ye teen type hi the lekin jab banay tha toh one hot encode krke alag alag kr diye the colms ko toh main cheez toh jo pehle sinle coln tha wahi mangenge baki khud se change kr lenge 
max_hr = st.slider("Max Heart Rate",60,220,150) # 150 yaha default set rahega baki range 60 se 150 rahegi
exercise_angina = st.selectbox("Exercise-Induced Angina",["Y","N"])
oldpeak = st.slider("Oldpeak(ST Depression)",0.0,6.0,1.0)
st_slope = st.selectbox("ST Slope",["Up","Flat","Down"]) # means ab jitni cheeze h sari mangli, ab heart disease toh predict krni h toh vo ham ni mangenge 

# ab jo real data tha jiske basis pe hum predict kr rai the waha 16 features the(coln) the sab ni mange main main mange toh ab jo st_slope liya agar usme koi flat mangega toh wo 1  aur up and down 0 dal denge

# ab prediction button dalenge

if st.button("Predict"):  # ab kisi ne ye button dabaya toh ye wali condition true ho jayegi aur iske baad loop ke andar new raw input data create krenge aur raw data create krne ke liye line like loop ke andar
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_'+ sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1

    }
# ab agar hume apne model se prediction krwani h toh ab hume sari cheez as a dataframe chaiye, toh is statement ke andar hi ibout dataframe create krenge
    input_df =pd.DataFrame([raw_input])  # after create dataframe ab hum fill bhi krenge in missing values ko kyuki humare pass 16 values the, kyuki16 columns .pkl se nikal rahe the aur humne use expected coluns ke andar save kr liya tha  

    for col in expected_columns:
        if col not in input_df.columns: # agar koi coln input col me exist ni krta toh usko 0 kr denge 
            input_df[col] = 0

    # ab record kr dete h toh record krne ke liye input_col krdenge expected coln        
    input_df = input_df[expected_columns] # now input data frame is ready, ab jo bhi input data frame aayega usko scale kr denge 

    # ab humne scaled input se  kr diya kyu , par agar model logistic regeression ya naive bayes h toh hum likh skte wo name ,model wale loop me ki scaling na kre
    scaled_input = scalar.transform(input_df)
    # ab prediction kyuki model hume already import kr liya tha .pkl file ka use krke 
    prediction = model.predict(scaled_input)[0]

    # ab jo prediction hoga use hum print krna chahenge toh show result krdenge 
    if prediction ==1:
        st.error("High Risk of Heart Disease")
    else:
        st.success("Low Risk of Heart Disease")   


        # ab bs run krne ke liye terminal me likh denge streamlit run app.py
        # 
# ab isko wo log use kr skte jiske pass report ready h bas check krne k liye 
# 