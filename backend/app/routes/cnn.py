from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services import cnn_engine
router=APIRouter()
@router.get("/status")
def status():
    return {"available":cnn_engine.TORCH_AVAILABLE,"model":"ResNet18 pretrained on ImageNet","error":None if cnn_engine.TORCH_AVAILABLE else getattr(cnn_engine,"TORCH_ERROR","Not installed")}
@router.post("/predict")
def predict(file:UploadFile=File(...)):
    if file.content_type not in ("image/jpeg","image/png","image/jpg"): raise HTTPException(400,"Upload a PNG or JPEG image")
    try:
        data=file.file.read()
        if len(data)>8*1024*1024: raise HTTPException(413,"Image must be 8 MB or smaller")
        return cnn_engine.predict(data)
    except HTTPException: raise
    except Exception as e: raise HTTPException(400,str(e))
@router.get("/trace/{trace_id}/feature-map/{layer}/{channel}")
def fmap(trace_id:str,layer:str,channel:int):
    try: return cnn_engine.feature_map(trace_id,layer,channel)
    except KeyError as e: raise HTTPException(404,str(e))
    except Exception as e: raise HTTPException(400,str(e))
@router.get("/model-info")
def info():
    return {"name":"ResNet18","family":"Residual CNN","dataset":"ImageNet-1K","classes":1000,"input":"RGB, model-specific preprocessing to 224x224","stages":["Conv1","BatchNorm","ReLU","MaxPool","Layer1","Layer2","Layer3","Layer4","Adaptive AvgPool","Fully Connected"]}
