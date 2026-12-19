"""REST routes for the CNN Explorer (``/api/cnn/*``): upload, per-layer details, feature maps, Grad-CAM."""
import logging

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ..services import cnn_engine as E
from ..utils.trace_store import store
from ..utils.validation import ValidationError, read_image

router = APIRouter()
log = logging.getLogger("neuroviz.cnn")


def _trace(tid: str):
    """Fetch a stored trace or answer 404 (traces expire after 15 minutes)."""
    try:
        return store.get(tid)
    except KeyError:
        raise HTTPException(404, "Trace not found or expired. Please run the image again.")


@router.get("/model-info")
def model_info():
    """Architecture and explanations of ResNet18; works before any image is uploaded."""
    return E.model_info()


@router.post("/predict")
def predict(file: UploadFile = File(...)):
    """Validate the upload, run ONE real forward pass and keep the captured trace in memory."""
    try:
        img = read_image(file)
    except ValidationError as e:
        raise HTTPException(400, str(e))
    try:
        result, data = E.run_trace(img)
    except Exception:
        log.exception("inference failed")
        raise HTTPException(503, "Could not run the model. On the first run an internet connection is needed to "
                                 "download the pretrained weights (~45 MB). See the server log for details.")
    result["trace_id"] = store.put(data)
    log.info("trace %s created, top-1 = %s", result["trace_id"], result["top5"][0]["label"])
    return result


@router.get("/trace/{tid}/layer/{lid}")
def layer(tid: str, lid: str):
    """Shapes, statistics and extras for one stage of a captured trace."""
    try:
        return E.layer_detail(_trace(tid), lid)
    except KeyError:
        raise HTTPException(404, "Unknown layer.")


@router.get("/trace/{tid}/layer/{lid}/feature-map/{ch}")
def feature_map(tid: str, lid: str, ch: int, size: int = Query(112, ge=16, le=448),
                cmap: str = Query("viridis", pattern="^(viridis|gray)$")):
    """PNG of one feature-map channel of a stage."""
    try:
        png = E.feature_map_png(_trace(tid), lid, ch, size, cmap)
    except (ValueError, IndexError) as e:
        raise HTTPException(400, str(e))
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=600"})


class GradcamReq(BaseModel):
    trace_id: str
    class_index: int | None = Field(default=None, ge=0, le=999)


@router.post("/gradcam")
def gradcam(req: GradcamReq):
    """Grad-CAM heat-map for a class (default: the top-1 prediction)."""
    try:
        return E.gradcam(_trace(req.trace_id), req.class_index)
    except HTTPException:
        raise
    except Exception:
        log.exception("gradcam failed")
        raise HTTPException(500, "Grad-CAM failed. See the server log.")


@router.get("/conv1-filter/{ch}")
def conv1_filter(ch: int):
    """One learned 7x7x3 filter of the first convolution."""
    try:
        return E.conv1_filter(ch)
    except IndexError as e:
        raise HTTPException(400, str(e))
