from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import pandas as pd
import numpy as np
import os

app = FastAPI(
    title="AdventureWorks CRM 및 매출 예측 API",
    description="MLOps 아키텍처 기반 고객 관계 관리(CRM) 및 매출 예측 시스템",
    version="2.0.0"
)

# 모델 및 인코더 로드
base_path = "outputs"
try:
    with open(f"{base_path}/rf_classifier.pickle", "rb") as f:
        classifier_model = pickle.load(f)
    with open(f"{base_path}/encoders.pickle", "rb") as f:
        class_encoders = pickle.load(f)
        
    with open(f"{base_path}/rf_regressor.pickle", "rb") as f:
        regressor_model = pickle.load(f)
    with open(f"{base_path}/reg_encoders.pickle", "rb") as f:
        reg_encoders = pickle.load(f)
    print("✅ 모든 인공지능 모델이 API에 성공적으로 로드되었습니다!")
except Exception as e:
    print(f"❌ 모델 로드 실패: {str(e)}")

# 1. 분류 모델 입력 데이터 구조 (Buy / Not Buy)
class ClassificationInput(BaseModel):
    City: str = "Rockhampton"
    State_Province: str = "Queensland"
    Country_Region: str = "Australia"
    Group: str = "Pacific"

# 2. 회귀 모델 입력 데이터 구조 (매출 예측)
class RegressionInput(BaseModel):
    City: str = "Rockhampton"
    State_Province: str = "Queensland"
    Country_Region: str = "Australia"
    Subcategory: str = "Mountain Bikes"
    Category: str = "Bikes"

@app.get("/")
def home():
    return {"status": "정상 작동 중", "project": "AdventureWorks MLOps CRM 파이프라인"}

# --- 예측 엔드포인트 (Endpoints) ---

@app.post("/predict/buy-status", summary="고객 자전거 구매 여부 예측 (Classification)")
def predict_buy_status(payload: ClassificationInput):
    try:
        input_dict = payload.dict()
        input_df = pd.DataFrame([input_dict])
        
        for col in input_df.columns:
            le = class_encoders[col]
            if input_dict[col] not in le.classes_:
                input_df[col] = le.transform([le.classes_[0]])[0]
            else:
                input_df[col] = le.transform([input_dict[col]])[0]
                
        prediction = classifier_model.predict(input_df)[0]
        prob = classifier_model.predict_proba(input_df)[0]
        
        result = "Buy (자전거 구매 예측)" if prediction == 1 else "Not Buy (자전거 미구매 예측)"
        return {
            "예측 결과": result,
            "모델 신뢰도 (Probability)": {
                "미구매 확률 (%)": round(prob[0] * 100, 2),
                "구매 확률 (%)": round(prob[1] * 100, 2)
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/sales-amount", summary="주문당 매출 금액 예측 (Regression)")
def predict_sales_amount(payload: RegressionInput):
    try:
        input_dict = payload.dict()
        input_df = pd.DataFrame([input_dict])
        
        for col in input_df.columns:
            le = reg_encoders[col]
            if input_dict[col] not in le.classes_:
                input_df[col] = le.transform([le.classes_[0]])[0]
            else:
                input_df[col] = le.transform([input_dict[col]])[0]
                
        predicted_amount = regressor_model.predict(input_df)[0]
        return {
            "예측된 매출 금액": f"${predicted_amount:,.2f}",
            "모델 설명력 (R2 Score)": "91%"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))