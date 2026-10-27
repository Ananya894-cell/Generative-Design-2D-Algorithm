"""
online_image_gen.py — Online (cloud) image generation with FLUX.1 schnell
on Cloudflare Workers AI.

* Offline mode (SDXL-Turbo in phase1_vision.py) keeps its own generator.
* FluxOnlineGenerator.generate() has the same inputs/outputs as
  SDXLTurboGenerator.generate(): it writes generated_raw_N.png and
  silhouette_N.png and returns a list of binary masks (0=object, 255=bg),
  so the contour + Phase 2/3/4 steps run exactly as they do offline.
* Needs in .env:  CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN

Picture quality
---------------
FLUX tends to add branches/leaves around a subject and to crop long parts
(tails, legs).  Two things counter that:

  1. The prompt asks for the subject ALONE, complete, with a wide empty margin
     on a seamless white backdrop (written positively: FLUX has no negative
     prompt and handles "no leaves" badly).
  2. Every picture is checked with assess_plain_background_subject()
     (phase1_vision).  A picture where something touches the edge or where
     extra objects surround the subject is thrown away and generated again
     with a new seed (at most MAX_RETRY_ROUNDS extra rounds; only the missing
     candidates are requested again, so a clean first batch costs nothing
     extra).  If still not clean, the cleanest pictures are used.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from PIL import Image

from phase1_vision import (
    ImageSilhouetteExtractor,
    assess_plain_background_subject,
)

load_dotenv()
logger = logging.getLogger(__name__)

MODEL = "@cf/black-forest-labs/flux-1-schnell"
MAX_PROMPT_CHARS = 2000

# Extra generation rounds allowed to replace unusable pictures.  Each round
# only requests the candidates that are still missing.  0 = never regenerate.
# Every extra picture uses part of the free daily Cloudflare allowance.
MAX_RETRY_ROUNDS = 2

_session = requests.Session()


class FluxOnlineError(RuntimeError):
    """Raised when the online (cloud) image generation cannot complete."""


def _credentials() -> Tuple[str, str]:
    account_id = (os.getenv("CLOUDFLARE_ACCOUNT_ID") or "").strip()
    token = (os.getenv("CLOUDFLARE_API_TOKEN") or "").strip()
    if not account_id or not token:
        raise FluxOnlineError(
            "CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN is missing in your .env file."
        )
    return account_id, token


def _error_text(resp: requests.Response) -> str:
    try:
        data = resp.json()
        errors = data.get("errors")
        if errors:
            return "; ".join(
                str(e.get("message", e)) if isinstance(e, dict) else str(e)
                for e in errors
            )
    except Exception:
        pass
    return (resp.text or "")[:300]


def _decode_image(resp: requests.Response, size: Optional[Tuple[int, int]]) -> Image.Image:
    ctype = resp.headers.get("content-type", "")
    if ctype.startswith("image/"):
        raw = resp.content
    else:
        data = resp.json()
        if data.get("success") is False:
            raise FluxOnlineError(f"Cloudflare error: {data.get('errors')}")
        result = data.get("result") or {}
        b64 = result.get("image") if isinstance(result, dict) else None
        if not b64:
            raise FluxOnlineError("Cloudflare returned no image.")
        raw = base64.b64decode(b64)

    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if size and img.size != tuple(size):
        img = img.resize(tuple(size), Image.LANCZOS)
    return img


def generate_flux_online(
    prompt: str,
    steps: int = 4,
    seed: Optional[int] = None,
    size: Optional[Tuple[int, int]] = (512, 512),
) -> Image.Image:
    """One FLUX image from Cloudflare. Returns a PIL RGB image."""
    account_id, token = _credentials()
    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        f"/ai/run/{MODEL}"
    )
    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "prompt": str(prompt)[:MAX_PROMPT_CHARS],
        "steps": int(max(1, min(8, steps))),
    }
    if seed is not None:
        payload["seed"] = int(seed)

    last_error: Exception = FluxOnlineError("Online image generation failed.")

    for attempt in range(1, 4):
        try:
            resp = _session.post(url, headers=headers, json=payload, timeout=(5, 90))
        except requests.exceptions.RequestException as exc:
            last_error = FluxOnlineError(
                f"Could not reach Cloudflare ({exc}). Check your internet connection."
            )
            time.sleep(0.8 * attempt)
            continue

        if resp.ok:
            return _decode_image(resp, size)

        message = _error_text(resp)
        logger.warning("Cloudflare HTTP %s: %s", resp.status_code, message)

        # If the API rejects the seed, retry the same request without it.
        if resp.status_code == 400 and "seed" in payload:
            payload.pop("seed")
            last_error = FluxOnlineError(f"HTTP 400: {message}")
            continue

        if resp.status_code in (401, 403):
            raise FluxOnlineError(
                "Cloudflare rejected the API token or Account ID. "
                "Check both values in .env."
            )

        if "allocation" in message.lower() or "4006" in message:
            raise FluxOnlineError(
                "The free daily Cloudflare limit has been used up. "
                "It resets daily at 00:00 UTC. Use Offline mode meanwhile."
            )

        if resp.status_code == 429 or resp.status_code >= 500:
            last_error = FluxOnlineError(f"HTTP {resp.status_code}: {message}")
            time.sleep(1.0 * attempt)
            continue

        raise FluxOnlineError(f"HTTP {resp.status_code}: {message}")

    raise last_error


class FluxOnlineGenerator:
    """
    Online counterpart of SDXLTurboGenerator.

    text prompt -> 3 clean FLUX images (requested in parallel, unusable ones
    replaced) -> same ImageSilhouetteExtractor as offline -> binary masks.
    """

    # FLUX has no negative prompt and copes badly with "no leaves", so the
    # unwanted extras are avoided by describing what the picture IS:
    # the subject alone, complete, small in a wide empty white frame.
    PROMPT_TEMPLATE = (
        "{subject}. Isolated studio cut-out of this single subject alone, "
        "complete full-body view with every part fully visible "
        "(the whole tail, legs and feet included), centered in a wide shot so "
        "the subject fills only about half of the frame and a broad empty "
        "white margin surrounds it on all four sides, floating on a seamless "
        "pure white backdrop with nothing else in the picture, evenly lit, "
        "crisp clean outline, clear distinct silhouette."
    )

    def __init__(
        self,
        output_size: Tuple[int, int] = (512, 512),
        num_candidates: int = 3,
        steps: int = 4,
        max_retry_rounds: int = MAX_RETRY_ROUNDS,
    ):
        self.output_size = output_size
        self.num_candidates = max(1, int(num_candidates))
        self.steps = max(1, min(8, int(steps)))
        self.max_retry_rounds = max(0, int(max_retry_rounds))

    # ------------------------------------------------------------------
    def _request_batch(self, full_prompt: str, count: int) -> list:
        """Request `count` pictures at the same time (new random seeds)."""
        seeds = random.sample(range(1, 2**31 - 1), count)

        def _one(seed):
            try:
                return generate_flux_online(
                    full_prompt, self.steps, seed, self.output_size
                )
            except Exception as exc:  # collected by the caller
                return exc

        with ThreadPoolExecutor(max_workers=count) as pool:
            return list(pool.map(_one, seeds))

    # ------------------------------------------------------------------
    def _collect_images(self, full_prompt: str) -> List[Image.Image]:
        """Return `num_candidates` pictures, replacing unusable ones."""
        good: List[Image.Image] = []
        fallback: list = []        # (score, reason, image) of rejected pictures
        errors: list = []
        needed = self.num_candidates

        for round_no in range(self.max_retry_rounds + 1):
            if needed <= 0:
                break

            results = self._request_batch(full_prompt, needed)
            got_any = False

            for result in results:
                if not isinstance(result, Image.Image):
                    errors.append(result)
                    continue
                got_any = True

                bgr = cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
                info = assess_plain_background_subject(bgr)
                if info["ok"]:
                    good.append(result)
                else:
                    fallback.append((info["score"], info["reason"], result))
                    logger.info(
                        "FLUX picture rejected (round %d): %s",
                        round_no + 1, info["reason"],
                    )

            if not got_any:
                break  # every request failed; retrying will not help

            needed = self.num_candidates - len(good)
            if needed > 0 and round_no < self.max_retry_rounds:
                logger.info(
                    "%d clean picture(s) still missing; generating again.", needed
                )

        # Clean pictures first, then the cleanest of the rejected ones.
        images = good[: self.num_candidates]
        fallback.sort(key=lambda t: t[0], reverse=True)
        for _score, _reason, img in fallback:
            if len(images) >= self.num_candidates:
                break
            images.append(img)

        if not images:
            first = errors[0] if errors else None
            if isinstance(first, FluxOnlineError):
                raise first
            raise FluxOnlineError(str(first) if first else "No image was returned.")
        if errors:
            logger.warning("%d FLUX request(s) failed.", len(errors))
        return images

    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        output_path: Optional[str] = None,
        raw_output_path: Optional[str] = "generated_raw",
    ) -> List[np.ndarray]:
        subject = str(prompt).strip().rstrip(".")
        if not subject:
            raise FluxOnlineError("The text prompt is empty.")
        full_prompt = self.PROMPT_TEMPLATE.format(subject=subject)

        # 1. Get clean pictures (parallel requests, unusable ones replaced).
        images = self._collect_images(full_prompt)

        base_sil = Path(output_path).with_suffix("") if output_path else None
        base_raw = Path(raw_output_path).with_suffix("") if raw_output_path else None

        # 2. Remove files of the previous run so old candidates never mix in.
        for base in (base_sil, base_raw):
            if base is not None:
                for old in base.parent.glob(base.name + "_*.png"):
                    try:
                        old.unlink()
                    except OSError:
                        pass

        # 3. Same silhouette extraction as the offline path.
        masks: List[np.ndarray] = []
        for i, img in enumerate(images, start=1):
            if base_raw is not None:
                img.save(f"{base_raw}_{i}.png")

            fd, tmp_path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            try:
                img.save(tmp_path)
                extractor = ImageSilhouetteExtractor(
                    output_size=self.output_size,
                    generated_image=True,
                )
                mask = extractor.extract_from_image(
                    image_path=tmp_path,
                    prompt=prompt,
                    output_path=f"{base_sil}_{i}.png" if base_sil is not None else None,
                )
                masks.append(mask)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        return masks