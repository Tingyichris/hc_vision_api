# HC Vision API

Local CPU inference service for the `plate_detect` Raspberry Pi clients. The
HTTP request and response format intentionally matches the existing Roboflow
client, so the device-side detection pipeline does not need to change.

## Setup

Use Python 3.11 on the inference computer:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
```

Start the service:

```powershell
.\.venv\Scripts\hc-vision-api.exe
```

Defaults live in `src/hc_vision_api/constants.py` (weight
`~/hc_vision_api/weights/weights.pt`, port `7000`). Queue and batch settings
can be overridden with `HC_VISION_*` environment variables; the supplied start
script loads them from `.env` when that file exists.

```powershell
.\start.ps1
```

Health endpoints:

- `GET /healthz`: process and queue health.
- `GET /readyz`: whether the model is loaded and ready.

## Roboflow-compatible inference

The existing client sends a base64-encoded JPEG as the raw request body:

```http
POST /-v4qph/-j7pjz-4-yolo26n-seg-t1
Content-Type: application/x-www-form-urlencoded
Authorization: Bearer
```

Successful responses contain `predictions`, with center-based bounding boxes
and instance mask polygons in `points`. Requests wait in a bounded FIFO queue.
The service returns HTTP 429 when the queue is full and HTTP 503 when a request
waits too long.

The model performs one blank CPU warm-up inference during application startup.
`/readyz` becomes available only after that warm-up has completed, so the first
camera request does not pay the model initialization cost.


