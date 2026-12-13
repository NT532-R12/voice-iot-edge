"""Lightweight local Pi web UI for manual control, mic recording, and Edge vs Server testing."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from edge.gateway import SmartRoomGateway

_HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Raspberry Pi Smart Room Edge</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 760px; margin: 24px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
    .card { background: #1e293b; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    button { background: #2563eb; color: #fff; border: none; padding: 8px 14px; border-radius: 6px; cursor: pointer; margin: 4px 4px 4px 0; }
    button.off { background: #475569; }
    button.warn { background: #059669; }
    pre { background: #020617; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 13px; }
    .row { display: flex; gap: 12px; flex-wrap: wrap; }
  </style>
</head>
<body>
  <h2>Raspberry Pi 4B — Smart Room Edge Gateway</h2>
  <div class="card">
    <h3>Cảm biến & Trạng thái</h3>
    <div id="stateBox">Đang tải...</div>
    <div class="row" style="margin-top:10px;">
      <button onclick="control('fan', true)">Bật Quạt</button>
      <button class="off" onclick="control('fan', false)">Tắt Quạt</button>
      <button onclick="control('led', true)">Bật Đèn</button>
      <button class="off" onclick="control('led', false)">Tắt Đèn</button>
      <button class="warn" onclick="setMode('edge')">Chế độ Edge AI</button>
      <button class="warn" onclick="setMode('server')">Chế độ Server AI</button>
    </div>
  </div>
  <div class="card">
    <h3>Thử nghiệm Giọng nói</h3>
    <button onclick="recordMic()">Thu âm từ Mic Pi (4s)</button>
    <input type="file" id="wavFile" accept="audio/*" />
    <button onclick="uploadWav()">Gửi file WAV</button>
    <pre id="voiceResult">Chưa có kết quả.</pre>
  </div>
<script>
async function refresh() {
  const r = await fetch('/api/edge/state');
  const d = await r.json();
  document.getElementById('stateBox').innerHTML =
    `Nhiệt độ: <b>${d.telemetry?.temperature ?? '-'}°C</b> | Độ ẩm: <b>${d.telemetry?.humidity ?? '-'}%</b> | Ánh sáng: <b>${d.telemetry?.light_lux ?? '-'} lux</b><br>` +
    `Quạt: <b>${d.status.fan ? 'BẬT' : 'TẮT'}</b> | Đèn: <b>${d.status.led ? 'BẬT' : 'TẮT'}</b> | Auto: <b>${d.status.auto_mode}</b> | Inference: <b>${d.status.inference_mode}</b>`;
}
async function control(target, value) {
  await fetch('/api/edge/control', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({target, value})});
  refresh();
}
async function setMode(mode) {
  await fetch('/api/edge/mode', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({mode})});
  refresh();
}
async function recordMic() {
  document.getElementById('voiceResult').textContent = 'Đang thu âm và xử lý...';
  const r = await fetch('/api/edge/voice/record', {method:'POST'});
  document.getElementById('voiceResult').textContent = JSON.stringify(await r.json(), null, 2);
  refresh();
}
async function uploadWav() {
  const file = document.getElementById('wavFile').files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  document.getElementById('voiceResult').textContent = 'Đang xử lý...';
  const r = await fetch('/api/edge/voice/upload', {method:'POST', body: fd});
  document.getElementById('voiceResult').textContent = JSON.stringify(await r.json(), null, 2);
  refresh();
}
refresh();
setInterval(refresh, 4000);
</script>
</body>
</html>"""


class _ControlReq(BaseModel):
    target: str
    value: bool


class _ModeReq(BaseModel):
    mode: str


def create_edge_ui_app(gateway: SmartRoomGateway) -> FastAPI:
    app = FastAPI(title="Smart Room Edge Local UI")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _HTML_PAGE

    @app.get("/api/edge/state")
    def state() -> dict:
        r = gateway.latest_reading
        return {
            "telemetry": (
                {"temperature": r.temperature, "humidity": r.humidity, "light_lux": r.light_lux}
                if r
                else None
            ),
            "status": gateway.current_status_payload(),
            "mqtt_connected": gateway.mqtt.connected,
        }

    @app.post("/api/edge/control")
    def control(req: _ControlReq) -> dict:
        if req.target == "auto_mode":
            return gateway.set_auto_mode(req.value, source="edge_ui")
        return gateway.set_device(req.target, req.value, source="edge_ui")

    @app.post("/api/edge/mode")
    def switch_mode(req: _ModeReq) -> dict:
        try:
            return {"inference_mode": gateway.set_inference_mode(req.mode)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/edge/voice/record")
    def record_and_run(
        mode: Optional[Literal["edge", "server"]] = None,
        language_hint: Optional[str] = None,
        execute: bool = True,
    ) -> dict:
        return gateway.record_and_process(mode=mode, language_hint=language_hint, execute=execute)

    @app.get("/api/edge/voice/capabilities")
    def voice_capabilities() -> dict:
        return {"recognition_only": True, "execute_field": "execute", "api_version": 1}

    @app.post("/api/edge/voice/upload")
    async def upload_and_run(
        file: UploadFile = File(...),
        mode: Optional[Literal["edge", "server"]] = Form(default=None),
        language_hint: Optional[str] = Form(default=None),
        execute: bool = Form(default=True),
    ) -> dict:
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        try:
            with tmp:
                content = await file.read()
                if not content:
                    raise HTTPException(status_code=400, detail="Uploaded audio file is empty")
                tmp.write(content)
            try:
                return await run_in_threadpool(
                    gateway.process_voice_file, Path(tmp.name), mode=mode,
                    language_hint=language_hint, execute=execute,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    return app
