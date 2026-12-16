"""Motor de inferencia: identifica una carta buscando su vecino mas cercano.

Pipeline (GuiaEstudio/06_YuGiOh_Triplet.md):
    foto -> inference_transform -> EmbeddingNet -> vector 128-D (||e||_2 = 1)
         -> distancia Euclidiana L2 exacta contra la galeria -> top-k vecinos
         -> decision binaria de pertenencia con umbral dinamico tau*:
              d_min <= tau* => recognized = True  (carta conocida en galeria)
              d_min >  tau* => recognized = False (no es carta / desconocida)

Mejoras de distancias y umbral:
- Distancia L2 exacta (compute_mode="donot_use_mm_for_euclid_dist") compartida
  con dev/threshold.py, evitando errores numericos cerca de d = 0.
- Similitud porcentual geometricamente consistente con la esfera unitaria S^127:
  cos(theta) = 1 - d^2 / 2 (100% en d=0, 0% en vectores ortogonales d=sqrt(2)).
- Recalibracion DINAMICA del umbral en milisegundos al agregar cartas o
  promediar embeddings en caliente, usando artifacts/val_calibration_cache.pt.
"""

import os
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
# Se agrega dev/ al path para reutilizar model.py, transforms.py y threshold.py.
sys.path.insert(0, str(PROJECT_DIR / "dev"))

from model import EmbeddingNet  # noqa: E402
from threshold import (  # noqa: E402
    calibrate_from_cache,
    cosine_from_l2,
    l2_distances,
    similarity_pct_from_l2,
)
from transforms import inference_transform  # noqa: E402

ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
IMAGES_DIR = PROJECT_DIR / "data" / "yugioh_card_images"
VAL_CACHE_PATH = ARTIFACTS_DIR / "val_calibration_cache.pt"

FALLBACK_THRESHOLD = 0.68


class CardIdentifier:
    """Carga modelo + galeria UNA sola vez y responde consultas."""

    def __init__(self):
        forced_device = os.environ.get("YUGI_DEVICE")
        if forced_device:
            self.device = torch.device(forced_device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()

        # --- Modelo entrenado (dev/train.py) ---
        checkpoint = torch.load(ARTIFACTS_DIR / "model.pt", map_location=self.device,
                                weights_only=False)
        self.model = EmbeddingNet(embedding_dim=checkpoint["embedding_dim"],
                                  pretrained=False)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # --- Galeria de referencia y umbral calibrado (dev/build_gallery.py) ---
        gallery = torch.load(ARTIFACTS_DIR / "gallery.pt", map_location="cpu",
                             weights_only=False)
        self.embeddings = gallery["embeddings"].to(self.device)  # [N, 128]
        self.ids = [str(i) for i in gallery["ids"]]
        self.names = list(gallery["names"])
        self.threshold = float(gallery.get("distance_threshold", FALLBACK_THRESHOLD))
        self.threshold_calibration = gallery.get("threshold_calibration", {})

        # Cache de embeddings de validacion (fuera de train) para recalibrar tau
        # dinamicamente en milisegundos si cambia la galeria en produccion.
        self.val_cache = None
        if VAL_CACHE_PATH.exists():
            self.val_cache = torch.load(VAL_CACHE_PATH, map_location="cpu",
                                        weights_only=False)

    def compute_embedding(self, image: Image.Image) -> torch.Tensor:
        """Calcula el vector de embedding 128-D L2-normalizado para una imagen."""
        query = inference_transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            query_emb = self.model(query)  # [1, 128], ||e||_2 = 1
        return query_emb

    def identify(self, image: Image.Image, top_k: int = 5) -> dict:
        """Devuelve las top_k cartas mas cercanas y si supera el umbral tau*."""
        query_emb = self.compute_embedding(image)

        with self.lock:
            embeddings_snap = self.embeddings
            names_snap = list(self.names)
            ids_snap = list(self.ids)
            tau_snap = self.threshold

        # Distancia Euclidiana L2 exacta (sin cancelacion numerica cerca de 0).
        dists = l2_distances(query_emb, embeddings_snap).squeeze(0)

        k = min(top_k, len(names_snap))
        top_dists, top_idx = torch.topk(dists, k=k, largest=False)

        matches = []
        for d, i in zip(top_dists, top_idx):
            d_val = float(d.item())
            matches.append({
                "name": names_snap[i],
                "image_id": ids_snap[i],
                "distance": round(d_val, 4),
                "cosine_similarity": round(float(cosine_from_l2(d_val)), 4),
                "similarity_pct": similarity_pct_from_l2(d_val),
            })

        # Decision binaria basada UNICAMENTE en d_min <= tau*.
        recognized = matches[0]["distance"] <= tau_snap if matches else False

        return {
            "recognized": recognized,
            "threshold": round(tau_snap, 4),
            "matches": matches,
        }

    def _recalibrate_threshold_locked(self) -> None:
        """Recalibra dinamicamente self.threshold al cambiar la galeria (requiere lock)."""
        if self.val_cache is None:
            return
        tau, info, _ = calibrate_from_cache(self.embeddings, self.val_cache)
        self.threshold = float(tau)
        self.threshold_calibration = info

    def average_embedding(self, target_id: str | None = None, target_name: str | None = None,
                          image: Image.Image = None, alpha: float = 0.5) -> dict:
        """Promedia el embedding de una carta existente con una nueva foto real.

        Matematica sobre S^127:
        v = alpha * e_viejo + (1 - alpha) * e_nuevo
        e_final = v / ||v||_2  (renormalizacion L2 obligatoria a norma unitaria)
        """
        if image is None:
            raise ValueError("Se requiere una imagen para promediar.")

        target_str_id = str(target_id).strip() if target_id else ""
        target_name_clean = target_name.strip().lower() if target_name else ""

        new_emb = self.compute_embedding(image)  # [1, 128]

        with self.lock:
            target_idx = -1
            if target_str_id:
                for idx, cid in enumerate(self.ids):
                    if cid == target_str_id:
                        target_idx = idx
                        break
            if target_idx == -1 and target_name_clean:
                for idx, name in enumerate(self.names):
                    if name.strip().lower() == target_name_clean:
                        target_idx = idx
                        break

            if target_idx == -1:
                raise ValueError(
                    f"No se encontro la carta objetivo (id={target_id}, name={target_name}) en la galeria."
                )

            old_emb = self.embeddings[target_idx:target_idx + 1]  # [1, 128]
            blended = alpha * old_emb + (1.0 - alpha) * new_emb
            if float(blended.norm(p=2).item()) < 1e-8:
                blended = new_emb
            norm_emb = F.normalize(blended, p=2, dim=-1)  # [1, 128]
            self.embeddings[target_idx] = norm_emb.squeeze(0)

            self._recalibrate_threshold_locked()
            self._save_gallery()

            card_name = self.names[target_idx]
            card_id = self.ids[target_idx]
            gallery_len = len(self.names)
            tau_now = self.threshold

        updated_dist = float(l2_distances(new_emb, norm_emb).item())

        return {
            "success": True,
            "action": "averaged",
            "card_name": card_name,
            "image_id": card_id,
            "new_distance": round(updated_dist, 4),
            "threshold": round(tau_now, 4),
            "gallery_size": gallery_len,
        }

    def add_card(self, name: str, image: Image.Image, image_id: str | None = None) -> dict:
        """Agrega una nueva carta a la galeria y recalibra dinamicamente el umbral."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("El nombre de la carta no puede estar vacio.")

        cid = str(image_id).strip() if image_id else str(int(time.time() * 1000))
        new_emb = self.compute_embedding(image)  # [1, 128]

        with self.lock:
            self.embeddings = torch.cat([self.embeddings, new_emb], dim=0)
            self.ids.append(cid)
            self.names.append(clean_name)
            self._recalibrate_threshold_locked()
            self._save_gallery()
            gallery_len = len(self.names)
            tau_now = self.threshold

        try:
            IMAGES_DIR.mkdir(parents=True, exist_ok=True)
            img_path = IMAGES_DIR / f"{cid}.jpg"
            image.convert("RGB").save(img_path, format="JPEG", quality=92)
        except Exception as e:
            print(f"Advertencia: no se pudo guardar imagen de nueva carta: {e}")

        return {
            "success": True,
            "action": "added",
            "card_name": clean_name,
            "image_id": cid,
            "threshold": round(tau_now, 4),
            "gallery_size": gallery_len,
        }

    def _save_gallery(self) -> None:
        """Persistencia atomica de la galeria y su umbral a artifacts/gallery.pt."""
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = ARTIFACTS_DIR / "gallery.pt.tmp"
        out_path = ARTIFACTS_DIR / "gallery.pt"

        torch.save({
            "embeddings": self.embeddings.detach().cpu(),
            "ids": list(self.ids),
            "names": list(self.names),
            "distance_threshold": self.threshold,
            "threshold_calibration": self.threshold_calibration,
        }, tmp_path)
        tmp_path.replace(out_path)
