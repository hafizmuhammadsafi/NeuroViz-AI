import io, base64, uuid
from PIL import Image
import numpy as np
TRACES={}
try:
    import torch
    import torch.nn.functional as F
    from torchvision.models import resnet18, ResNet18_Weights
    TORCH_AVAILABLE=True
except Exception as import_error:
    TORCH_AVAILABLE=False
    TORCH_ERROR=str(import_error)

MODEL=None; WEIGHTS=None; LABELS=None

def load_model():
    global MODEL,WEIGHTS,LABELS
    if not TORCH_AVAILABLE: raise RuntimeError("PyTorch/torchvision unavailable. Install the optional CNN dependencies; details: "+TORCH_ERROR)
    if MODEL is None:
        WEIGHTS=ResNet18_Weights.DEFAULT
        MODEL=resnet18(weights=WEIGHTS).eval()
        LABELS=WEIGHTS.meta["categories"]
    return MODEL

def img_b64(array):
    a=np.asarray(array)
    if a.dtype!=np.uint8:
        a=np.nan_to_num(a); a=(a-a.min())/(a.max()-a.min()+1e-8)*255
        a=a.astype(np.uint8)
    im=Image.fromarray(a)
    buf=io.BytesIO(); im.save(buf,format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def predict(image_bytes):
    model=load_model()
    img=Image.open(io.BytesIO(image_bytes)).convert("RGB")
    transform=WEIGHTS.transforms()
    tensor=transform(img).unsqueeze(0)
    captures={}; handles=[]
    modules={"Conv1":model.conv1,"BatchNorm":model.bn1,"ReLU":model.relu,"MaxPool":model.maxpool,"Layer1":model.layer1,"Layer2":model.layer2,"Layer3":model.layer3,"Layer4":model.layer4,"AvgPool":model.avgpool,"Classifier":model.fc}
    for key,mod in modules.items():
        handles.append(mod.register_forward_hook(lambda m,i,o,k=key: captures.__setitem__(k,o.detach().cpu())))
    with torch.inference_mode(): logits=model(tensor)
    for h in handles: h.remove()
    probs=torch.softmax(logits,dim=1)[0]
    top=probs.topk(5)
    names=["Input Image","Preprocessing","Conv1","BatchNorm","ReLU","MaxPool","Layer1","Layer2","Layer3","Layer4","Adaptive AvgPool","Fully Connected"]
    metadata={"Input Image":{"shape":[1,3,224,224],"description":"Image presented to the model."},"Preprocessing":{"shape":[1,3,224,224],"description":"Resize/crop and normalize using the model's official transform."}}
    stagekeys=["Conv1","BatchNorm","ReLU","MaxPool","Layer1","Layer2","Layer3","Layer4","AvgPool","Classifier"]
    stages=[]
    for name,key in zip(names[2:],stagekeys):
        t=captures[key]; shape=list(t.shape)
        if key=="Classifier": shape=[1,1000]
        stages.append({"id":key,"name":name,"shape":shape,"description":{ "Conv1":"Initial convolution learns basic visual patterns.","BatchNorm":"Normalizes activations using learned parameters and running statistics.","ReLU":"Keeps positive activations and sets negative values to zero.","MaxPool":"Downsamples by selecting local maxima.","Layer1":"Residual stage with 64-channel features.","Layer2":"Residual stage with 128-channel features.","Layer3":"Residual stage with 256-channel features.","Layer4":"Residual stage with 512-channel features.","AvgPool":"Spatially aggregates the final feature maps.","Classifier":"Produces scores for the model's 1000 ImageNet classes."}[key],"channels":int(shape[1]) if len(shape)>2 else None})
    trace_id=str(uuid.uuid4()); TRACES[trace_id]={"captures":captures,"image":img,"tensor":tensor,"logits":logits.detach(),"model":model}
    return {"trace_id":trace_id,"input":{"width":img.width,"height":img.height,"preview":"data:image/png;base64,"+img_b64(np.array(img))},"architecture":[{"id":"input","name":"Input Image","shape":[1,3,224,224],"description":"RGB image resized and normalized for ResNet18."},{"id":"preprocess","name":"Preprocessing","shape":[1,3,224,224],"description":"Official ResNet18 preprocessing transforms."}]+stages,"top5":[{"index":int(i),"label":LABELS[int(i)],"score":float(probs[int(i)])} for i in top.indices],"note":"Top scores are softmax outputs, not guaranteed calibrated probabilities. This model predicts among ImageNet's 1000 classes."}

def feature_map(trace_id,layer,channel):
    if trace_id not in TRACES: raise KeyError("Trace not found or expired")
    captures=TRACES[trace_id]["captures"]
    if layer not in captures: raise KeyError("Unknown layer")
    t=captures[layer]
    if t.ndim<3: raise ValueError("This stage has no spatial feature maps")
    channel=int(channel)
    if channel<0 or channel>=t.shape[1]: raise ValueError("Channel index out of range")
    m=t[0,channel].numpy(); m=(m-m.min())/(m.max()-m.min()+1e-8)
    from matplotlib import colormaps
    colored=(colormaps.get_cmap("viridis")(m)[...,:3]*255).astype(np.uint8)
    return {"layer":layer,"channel":channel,"shape":list(t.shape),"map":"data:image/png;base64,"+img_b64(colored),"min":float(t[0,channel].min()),"max":float(t[0,channel].max()),"mean":float(t[0,channel].mean())}
