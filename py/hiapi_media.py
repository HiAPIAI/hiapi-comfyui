"""Media conversion between ComfyUI values and HiAPI result files.

Everything here is defensive: a result kind the running ComfyUI cannot
represent degrades to None plus a log line instead of failing the whole run.
"""

from __future__ import annotations

import io
import logging
import mimetypes
import os
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import requests
from PIL import Image

LOGGER = logging.getLogger("hiapi.comfyui")

DOWNLOAD_TIMEOUT_SECONDS = 180
MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024
DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_BACKOFF_SECONDS = 2.0
USER_AGENT = "hiapi-comfyui/0.1 (+https://hiapi.ai)"

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
VIDEO_EXTS = (".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v")
AUDIO_EXTS = (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".pcm")


# --------------------------------------------------------------------------
# directories
# --------------------------------------------------------------------------
def temp_dir():
    try:
        import folder_paths

        return Path(folder_paths.get_temp_directory())
    except Exception:
        path = Path(tempfile.gettempdir()) / "hiapi_comfyui"
        path.mkdir(parents=True, exist_ok=True)
        return path


def _unique_path(directory, stem, suffix):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{stem}_{uuid.uuid4().hex[:8]}{suffix}"


# --------------------------------------------------------------------------
# tensors <-> files
# --------------------------------------------------------------------------
def tensor_to_png_bytes(image):
    """ComfyUI IMAGE (B,H,W,C float 0-1) -> PNG bytes. Uses the first frame."""
    if image is None:
        return None
    array = image
    if hasattr(array, "detach"):
        array = array.detach().cpu().numpy()
    array = np.asarray(array, dtype=np.float32)
    while array.ndim > 3:
        array = array[0]
    if array.ndim == 2:
        array = array[..., None]
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    array = np.clip(array[..., :3] * 255.0, 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def png_bytes_to_tensor(content):
    import torch

    with Image.open(io.BytesIO(content)) as image:
        rgb = image.convert("RGB")
        array = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(array)[None, ...]


def image_files_to_tensor(paths):
    """One or more local images -> a ComfyUI IMAGE batch (first frame if sizes differ)."""
    import torch

    tensors = []
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            tensors.append(np.asarray(rgb, dtype=np.float32) / 255.0)
    if not tensors:
        return None
    first = tensors[0]
    if all(t.shape == first.shape for t in tensors):
        return torch.from_numpy(np.stack(tensors, axis=0))
    LOGGER.info("[HiAPI] result images differ in size; returning the first one")
    return torch.from_numpy(first)[None, ...]


# --------------------------------------------------------------------------
# downloading results
# --------------------------------------------------------------------------
def _suffix_for(url, content_type, kind):
    guessed = os.path.splitext(url.split("?")[0])[1].lower()
    pool = {"image": IMAGE_EXTS, "video": VIDEO_EXTS, "audio": AUDIO_EXTS}.get(kind)
    if guessed in (pool or ()):  # keep a usable extension when the URL has one
        return guessed
    if content_type:
        ext = mimetypes.guess_extension(content_type.split(";")[0].strip())
        if ext and (pool is None or ext in pool or ext == ".jpe"):
            return ".jpg" if ext == ".jpe" else ext
    return {"image": ".png", "video": ".mp4", "audio": ".mp3"}.get(kind, ".bin")


def download_to_temp(url, kind="file", prefix="hiapi"):
    """Download a result URL into ComfyUI's temp dir and return the path.

    Result hosts are plain CDNs, so a flaky TLS connection is retried a few
    times instead of failing a run that HiAPI already charged for.
    """
    last_error = None
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            return _download_once(url, kind, prefix)
        except Exception as exc:  # network, TLS, HTTP 5xx, truncated body
            last_error = exc
            if attempt < DOWNLOAD_ATTEMPTS:
                LOGGER.info("[HiAPI] download attempt %s failed (%s); retrying", attempt, exc)
                time.sleep(DOWNLOAD_BACKOFF_SECONDS * attempt)
    raise RuntimeError(f"download failed after {DOWNLOAD_ATTEMPTS} attempts: {last_error}") from last_error


def _download_once(url, kind, prefix):
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_SECONDS, headers=headers)
    try:
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "")
        path = _unique_path(temp_dir(), f"{prefix}_{kind}", _suffix_for(url, content_type, kind))
        written = 0
        with open(path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 16):
                if not chunk:
                    continue
                written += len(chunk)
                if written > MAX_DOWNLOAD_BYTES:
                    handle.close()
                    path.unlink(missing_ok=True)
                    raise ValueError(f"result file is larger than {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB")
                handle.write(chunk)
        if written == 0:
            path.unlink(missing_ok=True)
            raise ValueError("empty result file")
        return path
    finally:
        response.close()


def url_kind(url, declared=None):
    """Best-effort image/video/audio classification for a result URL."""
    declared = (declared or "").lower()
    if declared in ("image", "video", "audio"):
        return declared
    for needle, kind in (("image", "image"), ("video", "video"), ("audio", "audio")):
        if needle in declared:
            return kind
    suffix = os.path.splitext(url.split("?")[0])[1].lower()
    if suffix in IMAGE_EXTS:
        return "image"
    if suffix in VIDEO_EXTS:
        return "video"
    if suffix in AUDIO_EXTS:
        return "audio"
    return "file"


# --------------------------------------------------------------------------
# ComfyUI value construction
# --------------------------------------------------------------------------
def audio_tensor_from_file(path):
    """Decode an audio file to ComfyUI's AUDIO dict {"waveform", "sample_rate"}."""
    import torch

    try:
        return _audio_with_av(path)
    except Exception as exc:
        LOGGER.info("[HiAPI] av could not decode %s (%s); trying torchaudio", path, exc)
    try:
        import torchaudio

        waveform, sample_rate = torchaudio.load(str(path))
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(0)
        return {"waveform": waveform.float(), "sample_rate": int(sample_rate)}
    except Exception as exc:
        raise ValueError(f"could not decode the audio result ({exc})") from exc


def _audio_with_av(path):
    import av
    import torch

    chunks = []
    sample_rate = None
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("no audio stream")
        stream = container.streams.audio[0]
        sample_rate = stream.codec_context.sample_rate
        for frame in container.decode(stream):
            chunks.append(_frame_to_planar(frame))
    if not chunks:
        raise ValueError("empty audio stream")
    channels = int(chunks[0].shape[0])
    if any(int(chunk.shape[0]) != channels for chunk in chunks):
        raise ValueError("the channel layout changes inside the file")
    waveform = torch.cat(chunks, dim=1).unsqueeze(0)  # (1, channels, samples)
    return {"waveform": waveform, "sample_rate": int(sample_rate or 44100)}


def _frame_to_planar(frame):
    """One decoded AV frame as float (channels, samples).

    PyAV hands back planar frames as (channels, samples), but interleaved ones
    as (1, samples * channels). ComfyUI wants (channels, samples), so split
    interleaved data by the frame's channel count instead of trusting axis 0.
    """
    import torch

    array = np.asarray(frame.to_ndarray())
    layout = getattr(frame, "layout", None)
    channels = int(getattr(layout, "nb_channels", 0) or 0)
    if not channels:
        channels = int(array.shape[0]) if array.ndim == 2 else 1
    if bool(getattr(getattr(frame, "format", None), "is_planar", False)):
        data = array if array.ndim == 2 else array.reshape(1, -1)
    else:
        flat = array.reshape(-1)
        if channels <= 1:
            data = flat.reshape(1, -1)
        elif flat.size % channels:
            raise ValueError("interleaved audio does not divide by its channel count")
        else:
            data = flat.reshape(-1, channels).T
    if int(data.shape[0]) != channels:
        raise ValueError(f"decoded {data.shape[0]} channels but the frame says {channels}")
    return _to_float_pcm(torch.from_numpy(np.ascontiguousarray(data)))


def _to_float_pcm(waveform):
    """PCM integer samples -> floats in [-1, 1], as ComfyUI's own audio loader does."""
    import torch

    if waveform.dtype == torch.float32:
        return waveform
    if waveform.dtype == torch.int16:
        return waveform.float() / (2 ** 15)
    if waveform.dtype == torch.int32:
        return waveform.float() / (2 ** 31)
    if waveform.dtype == torch.uint8:
        return (waveform.float() - 128.0) / 128.0
    return waveform.float()


def video_value_from_file(path):
    """ComfyUI VIDEO value for a downloaded file, if this version has one."""
    try:
        from comfy_api.latest._input_impl import VideoFromFile

        return VideoFromFile(Path(path))
    except Exception as exc:
        LOGGER.info("[HiAPI] this ComfyUI build has no VIDEO type (%s); the file path is returned instead", exc)
        return None


def has_video_type():
    try:
        from comfy_api.latest._input_impl import VideoFromFile  # noqa: F401

        return True
    except Exception:
        return False
