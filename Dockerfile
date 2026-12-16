FROM python:3.10-slim

# Evitar prompts interactivos y buffering en los logs de la consola
# Puerto 7860 por defecto (estándar de Hugging Face Spaces); Render inyecta $PORT
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860

# Dependencias mínimas del sistema para OpenCV (headless) y Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Usuario no-root (UID 1000 requerido por Hugging Face Spaces)
RUN useradd -m -u 1000 user

WORKDIR /app

# Instalar PyTorch y torchvision versión CPU primero
# Esto ahorra más de 2 GB de descarga de CUDA innecesaria y acelera el despliegue
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Copiar requirements e instalar el resto de dependencias
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar el código del proyecto, frontend, backend y artefactos con permisos para UID 1000
# (necesario para que /api/gallery/add pueda actualizar gallery.pt y guardar fotos en vivo)
COPY --chown=user:user backend/ ./backend/
COPY --chown=user:user dev/ ./dev/
COPY --chown=user:user frontend/ ./frontend/
COPY --chown=user:user artifacts/ ./artifacts/
COPY --chown=user:user data/ ./data/
RUN chown -R user:user /app/artifacts /app/data

USER user

# El puerto 7860 por defecto (o el provisto por $PORT en otros servicios cloud)
EXPOSE 7860

# Arranque del servidor web FastAPI
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
