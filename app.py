"""Punto de entrada unificado para produccion local y Hugging Face Spaces."""

import os
import uvicorn

try:
    import spaces  # Debe importarse antes que torch en Hugging Face ZeroGPU
    import gradio as gr
    from fastapi import FastAPI
    HAS_HF_SPACES = True
    # En ZeroGPU mantenemos la inferencia FastAPI en CPU (~40 ms) para evitar
    # tensores offloaded fuera de callbacks @spaces.GPU.
    os.environ.setdefault("YUGI_DEVICE", "cpu")
except ImportError:
    HAS_HF_SPACES = False

from backend.main import app as yugi_app

if HAS_HF_SPACES:
    @spaces.GPU
    def _hf_gpu_ready() -> str:
        return "ok"

    with gr.Blocks() as _hf_demo:
        _btn = gr.Button("Estado")
        _out = gr.Textbox()
        _btn.click(fn=_hf_gpu_ready, outputs=_out)

    app = FastAPI()
    app = gr.mount_gradio_app(app, _hf_demo, path="/gradio", ssr_mode=False)
    app.mount("/", yugi_app)
else:
    app = yugi_app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
