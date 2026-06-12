from fastapi import APIRouter
regression_router = APIRouter()
classification_router = APIRouter()
@regression_router.get("/status")
def reg_status(): return {"system": "Revenue forecasting module is operational"}
@classification_router.get("/status")
def class_status(): return {"system": "Customer behavior classifier is operational"}
