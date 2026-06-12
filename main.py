from fastapi import FastAPI
import gradio as gr
from api.model_routes import regression_router, classification_router
from gradio_ui import unique_crm_dashboard

adventure_crm_api = FastAPI(
    title="AdventureWorks Advanced CRM Intelligence API",
    description="Custom-built MLOps pipeline for sales forecasting",
    version="3.0.0"
)

adventure_crm_api.include_router(regression_router, prefix="/api/v1/models")
adventure_crm_api.include_router(classification_router, prefix="/api/v1/models")

app = gr.mount_gradio_app(adventure_crm_api, unique_crm_dashboard, path="/")
