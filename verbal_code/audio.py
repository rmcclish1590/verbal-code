import logging
import threading
import wave
from dataclasses import dataclass
from typing import Any

import numpy as np
import sounddevice as sd

logger = logging.getLogger("verbal_code")

_PCM_MAX_AMPLITUDE = 32767
_PCM_MIN_AMPLITUDE = -32768
_PCM_SAMPLE_WIDTH = 2


def trim_silence(
    audio: np.ndarray,
    sample_rate: int,
    threshold_db: float = -40.0,
    frame_ms: int = 30,
    padding_ms: int = 150,
) -> np.ndarray:
    """Trim leading and trailing silence from float32 audio in [-1, 1].

    Frames of ``frame_ms`` are classified by RMS energy against
    ``threshold_db`` (relative to full scale); everything before the first and
    after the last voiced frame is dropped, keeping ``padding_ms`` of context
    on each side so soft utterance onsets aren't clipped.  Returns an empty
    array when no frame crosses the threshold, and the input unchanged when it
    is shorter than one frame.
    """
    start, end = speech_bounds(audio, sample_rate, threshold_db, frame_ms,
                               padding_ms)
    return audio[start:end]


def speech_bounds(
    audio: np.ndarray,
    sample_rate: int,
    threshold_db: float = -40.0,
    frame_ms: int = 30,
    padding_ms: int = 150,
) -> tuple[int, int]:
    """The ``[start, end)`` sample range ``trim_silence`` keeps; ``(0, 0)``
    when nothing crosses the threshold."""
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = len(audio) // frame_len
    if n_frames == 0:
        return 0, len(audio)

    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    threshold = 10.0 ** (threshold_db / 20.0)
    voiced = np.flatnonzero(rms > threshold)
    if voiced.size == 0:
        return 0, 0

    padding = int(sample_rate * padding_ms / 1000)
    start = max(0, int(voiced[0]) * frame_len - padding)
    end = min(len(audio), (int(voiced[-1]) + 1) * frame_len + padding)
    return start, end


#: audio.release_tail_ms when the config doesn't set it (MCC-247).
DEFAULT_RELEASE_TAIL_MS = 300


def release_tail_seconds(config: dict) -> float:
    """How long the microphone keeps recording after the hotkey is
    released (``audio.release_tail_ms``); 0 for none."""
    value = (config.get("audio") or {}).get("release_tail_ms",
                                             DEFAULT_RELEASE_TAIL_MS)
    return float(value or 0) / 1000.0


#: How much of the end of a recording ``tail_level_dbfs`` measures (MCC-246).
TAIL_LEVEL_MS = 300


def tail_level_dbfs(audio: np.ndarray, sample_rate: int,
                    window_ms: int = TAIL_LEVEL_MS) -> float:
    """RMS level of the last ``window_ms`` of ``audio`` in dBFS; ``-inf``
    for digital silence or empty audio."""
    n = max(1, int(sample_rate * window_ms / 1000))
    tail = np.asarray(audio[-n:], dtype=np.float64)
    if tail.size == 0:
        return float("-inf")
    rms = float(np.sqrt(np.mean(tail**2)))
    return 20.0 * np.log10(rms) if rms > 0 else float("-inf")


@dataclass(frozen=True)
class BatchAudio:
    """The audio a batch engine gets, and what the trim took (MCC-246)."""

    audio: np.ndarray
    trimmed_start_s: float
    trimmed_end_s: float
    tail_dbfs: float  # the last TAIL_LEVEL_MS before trimming

    @property
    def silent(self) -> bool:
        return len(self.audio) == 0

    def log_line(self) -> str:
        """One log line of levels and durations, never content."""
        level = ("-inf" if self.tail_dbfs == float("-inf")
                 else f"{self.tail_dbfs:.1f}")
        return (f"Batch audio: trimmed {self.trimmed_start_s:.2f}s from the "
                f"start, {self.trimmed_end_s:.2f}s from the end; last "
                f"{TAIL_LEVEL_MS} ms at {level} dBFS")


def prepare_batch_audio(
    audio: np.ndarray,
    sample_rate: int,
    trim: bool = True,
    threshold_db: float = -40.0,
) -> BatchAudio:
    """What the app hands a batch engine: ``audio`` with leading and
    trailing silence trimmed (when ``trim``), plus how much was removed from
    each end and how loud the end of the recording was. The app and the
    last-words benchmark (``scripts/last_words.py``) both go through here."""
    tail_db = tail_level_dbfs(audio, sample_rate)
    if not trim or len(audio) == 0:
        return BatchAudio(audio, 0.0, 0.0, tail_db)
    start, end = speech_bounds(audio, sample_rate, threshold_db=threshold_db)
    if end <= start:
        return BatchAudio(audio[:0], 0.0, len(audio) / sample_rate, tail_db)
    return BatchAudio(audio[start:end], start / sample_rate,
                      (len(audio) - end) / sample_rate, tail_db)


def split_at_quiet_points(
    audio: np.ndarray,
    sample_rate: int,
    max_seconds: float,
    search_seconds: float = 5.0,
    frame_ms: int = 30,
) -> list[np.ndarray]:
    """Split ``audio`` into pieces no longer than ``max_seconds``.

    Each cut lands in the quietest ``frame_ms`` frame within the last
    ``search_seconds`` of the allowed window, so it falls in a pause between
    words rather than through one — a fixed-stride split clips whichever word
    straddles the boundary.  Audio that already fits is returned as one piece.
    """
    max_len = max(1, int(max_seconds * sample_rate))
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    search_len = min(max_len, int(search_seconds * sample_rate))

    pieces: list[np.ndarray] = []
    start = 0
    while len(audio) - start > max_len:
        window_start = start + max_len - search_len
        n_frames = search_len // frame_len
        if n_frames == 0:
            cut = start + max_len
        else:
            window = audio[window_start : window_start + n_frames * frame_len]
            frames = window.reshape(n_frames, frame_len).astype(np.float64)
            rms = np.sqrt(np.mean(frames**2, axis=1))
            quietest = int(np.argmin(rms))
            cut = max(start + 1, window_start + quietest * frame_len + frame_len // 2)
        pieces.append(audio[start:cut])
        start = cut
    pieces.append(audio[start:])
    return pieces


class AudioCapture:
    """Captures audio from a sounddevice input stream into a single buffer.

    Chunks are appended once per callback; a read cursor lets the streaming
    consumer walk the same list the batch path concatenates on stop, so
    nothing is stored twice.  Thread-safe: buffer access is guarded by a
    condition, start/stop by a lock.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_size: int = 1024,
        device_index: int | None = None,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.device_index = device_index

        self._chunks: list[np.ndarray] = []
        self._read_pos = 0
        self._chunk_ready = threading.Condition()
        self._stream: sd.InputStream | None = None
        self._lock = threading.Lock()
        self._running = False

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            logger.warning("Audio callback status: %s", status)
        chunk = indata[:, 0].copy()
        with self._chunk_ready:
            self._chunks.append(chunk)
            self._chunk_ready.notify_all()

    def start(self) -> None:
        """Open the input stream and begin collecting audio chunks."""
        with self._lock:
            if self._running:
                return
            with self._chunk_ready:
                self._chunks = []
                self._read_pos = 0
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                blocksize=self.chunk_size,
                device=self.device_index,
                dtype="float32",
                callback=self._callback,
            )
            self._stream.start()
            self._running = True
            logger.info(
                "Audio capture started (rate=%d, device=%s)",
                self.sample_rate,
                self.device_index,
            )

    def stop(self) -> np.ndarray:
        """Stop the stream and return all captured audio as a single array."""
        with self._lock:
            if not self._running:
                return np.array([], dtype=np.float32)
            self._stream.stop()  # type: ignore[union-attr]
            self._stream.close()  # type: ignore[union-attr]
            self._stream = None
            self._running = False
            with self._chunk_ready:
                chunks = list(self._chunks)
            logger.info("Audio capture stopped, %d chunks recorded", len(chunks))
            if chunks:
                return np.concatenate(chunks)
            return np.array([], dtype=np.float32)

    def get_chunk(self, timeout: float = 0.1) -> np.ndarray | None:
        """Return the next unread chunk, or None if none arrives in time.

        Reading advances a cursor over the session buffer; the chunks stay in
        place for the batch concatenation on stop.
        """
        with self._chunk_ready:
            if self._read_pos >= len(self._chunks):
                self._chunk_ready.wait(timeout)
            if self._read_pos >= len(self._chunks):
                return None
            chunk = self._chunks[self._read_pos]
            self._read_pos += 1
            return chunk

    def get_all_chunks(self) -> list[np.ndarray]:
        """Return all currently unread chunks and advance past them."""
        with self._chunk_ready:
            chunks = self._chunks[self._read_pos :]
            self._read_pos = len(self._chunks)
            return chunks

    @staticmethod
    def list_devices() -> str:
        """Return a human-readable string of available audio devices."""
        return str(sd.query_devices())

    @staticmethod
    def save_wav(path: str, audio: np.ndarray, sample_rate: int = 16000) -> None:
        """Write a mono float32 array to a 16-bit PCM WAV file at ``path``."""
        pcm = np.clip(
            audio * _PCM_MAX_AMPLITUDE,
            _PCM_MIN_AMPLITUDE,
            _PCM_MAX_AMPLITUDE,
        ).astype(np.int16)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(_PCM_SAMPLE_WIDTH)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
