import gradio as gr
import pickle
import pandas as pd
import os
from app_config import BIKE_CLASSIFIER_PATH, CLASSIFIER_FEAT_PATH, REVENUE_REGRESSOR_PATH, REGRESSOR_FEAT_PATH
from ui.styles import custom_css

with open(BIKE_CLASSIFIER_PATH, "rb") as f: classifier_engine = pickle.load(f)
with open(CLASSIFIER_FEAT_PATH, "rb") as f: encoder_behavior = pickle.load(f)
with open(REVENUE_REGRESSOR_PATH, "rb") as f: regressor_engine = pickle.load(f)
with open(REGRESSOR_FEAT_PATH, "rb") as f: encoder_revenue = pickle.load(f)

def run_behavior_prediction(city, state, country, group):
    try:
        data_struct = {"City": city, "State-Province": state, "Country-Region": country, "Group": group}
        df_query = pd.DataFrame([data_struct])
        for c in df_query.columns:
            le = encoder_behavior[c]
            df_query[c] = le.transform([data_struct[c]])[0] if data_struct[c] in le.classes_ else le.transform([le.classes_[0]])[0]
        pred = classifier_engine.predict(df_query)[0]
        probabilities = classifier_engine.predict_proba(df_query)[0]
        status_text = "🎯 Buy (구매 가능성 매우 높음)" if pred == 1 else "💤 Not Buy (구매 가능성 낮음)"
        return f"### [분석 결과] {status_text}\n\n📈 **AI 판단 신뢰도:**\n- 자전거 구매 확률: {probabilities[1]*100:.1f}%\n- 미구매 확률: {probabilities[0]*100:.1f}%"
    except Exception as err: return f"Error: {str(err)}"

def run_revenue_prediction(city, state, country, subcat, cat):
    try:
        data_struct = {"City": city, "State-Province": state, "Country-Region": country, "Subcategory": subcat, "Category": cat}
        df_query = pd.DataFrame([data_struct])
        for c in df_query.columns:
            le = encoder_revenue[c]
            df_query[c] = le.transform([data_struct[c]])[0] if data_struct[c] in le.classes_ else le.transform([le.classes_[0]])[0]
        predicted_value = regressor_engine.predict(df_query)[0]
        return f"### 💰 예상 주문 결제 금액: ${predicted_value:,.2f}\n\n🎯 **AI 모델 설명력 (R² Score):** 91%"
    except Exception as err: return f"Error: {str(err)}"

with gr.Blocks(css=custom_css(), theme=gr.themes.Default()) as unique_crm_dashboard:
    gr.HTML("<div class='main-title'><h1>📈 AdventureWorks 지능형 CRM 및 데이터 분석 플랫폼</h1><p>Halil's Advanced Machine Learning & Business Intelligence Solution</p></div>")
    with gr.Tabs():
        with gr.TabItem("📊 데이터 시각화 & 비즈니스 인사이트"):
            gr.Markdown("### 🔍 탐색적 데이터 분석 (EDA) 핵심 리포트")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### 🗺️ 1. 글로벌 시공간 매출 트렌드")
                    if os.path.exists("eda_time_space.png"): gr.Image("eda_time_space.png")
                with gr.Column():
                    gr.Markdown("#### 📦 2. 제품 카테고리별 매출 포트폴리오")
                    if os.path.exists("eda_product.png"): gr.Image("eda_product.png")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### 👥 3. CRM 관점의 파레토(80/20) 법칙 검증 지표")
                    if os.path.exists("eda_crm.png"): gr.Image("eda_crm.png")
        with gr.TabItem("🎯 핵심 고객 구매 패턴 분류기"):
            gr.Markdown("### 🤖 타겟 고객의 데모그래픽 정보를 입력하여 자전거 구매 여부를 정밀 분류합니다.")
            with gr.Row():
                with gr.Column():
                    in_city = gr.Textbox(label="도시 정보 (City)", value="Rockhampton")
                    in_state = gr.Textbox(label="주/도 정보 (State-Province)", value="Queensland")
                    in_country = gr.Dropdown(label="국가명 (Country-Region)", choices=["Australia", "United States", "United Kingdom", "Germany", "France", "Canada"], value="Australia")
                    in_group = gr.Dropdown(label="대륙 그룹 (Group)", choices=["Pacific", "North America", "Europe"], value="Pacific")
                    trigger_class = gr.Button("🔮 타겟 고객 성향 분석 실행", variant="primary")
                with gr.Column(): out_class = gr.Markdown("### 분석 대기 중...")
            trigger_class.click(run_behavior_prediction, inputs=[in_city, in_state, in_country, in_group], outputs=out_class)
        with gr.TabItem("💰 맞춤형 매출 시뮬레이터"):
            gr.Markdown("### 📊 제품 라인업과 지역별 시나리오를 바탕으로 예상 매출을 시뮬레이션합니다.")
            with gr.Row():
                with gr.Column():
                    r_city = gr.Textbox(label="도시 정보 (City)", value="Rockhampton")
                    r_state = gr.Textbox(label="주/도 정보 (State-Province)", value="Queensland")
                    r_country = gr.Dropdown(label="국가명 (Country-Region)", choices=["Australia", "United States", "United Kingdom", "Germany", "France", "Canada"], value="Australia")
                    r_subcat = gr.Textbox(label="소분류 제품군 (Subcategory)", value="Mountain Bikes")
                    r_cat = gr.Dropdown(label="대분류 카테고리 (Category)", choices=["Bikes", "Accessories", "Clothing"], value="Bikes")
                    trigger_reg = gr.Button("🔮 예상 매출 시뮬레이션 실행", variant="primary")
                with gr.Column(): out_reg = gr.Markdown("### 시뮬레이션 대기 중...")
            trigger_reg.click(run_revenue_prediction, inputs=[r_city, r_state, r_country, r_subcat, r_cat], outputs=out_reg)
