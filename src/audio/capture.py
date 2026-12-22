"""
Abrir o stream do microfone em taxa fixa, aplicar VAD para 
cortar silêncio e entregar buffers limpos (além de um feedback
sonoro curto).
"""

from __future__ import annotations

import collections
import logging
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import sounddevice as sd
import numpy as np

from src.brain.schemas import AudioSettings

logger = logging.getLogger("weaver.audio.capture")

try:
    import webrtcvad
except ImportError:
    webrtcvad = None

@dataclass(frozen=True)
class CaptureResult:
    audio_f32: np.ndarray
    sample_rate: int
    duration_sec: float
    speech_frames: int
    stopped_by_silence: bool
    
class AudioCapture:
    """
    Captura áudio mono do microfone com pré-roll,
    VAD e parada por silêncio
    """
    
    def __init__(
        self, settings: AudioSettings,
        *, vad_aggressiveness: int = 2,
        pre_roll_ms: int = 300,
        silence_timeout_sec: float = 1.0,
        min_speech_sec: float = 0.25,
        energy_threshold: float = 0.012,
        ) -> None:
        
        self.settings = settings
        self.sample_rate = settings.sample_rate
        self.channels = settings.channels
        self.frame_samples = settings.frame_samples
        self.max_seconds = settings.listen_seconds
        self.input_device = settings.input_device
        
        self.silence_timeout_sec = silence_timeout_sec
        self.min_speech_sec = min_speech_sec
        self.energy_threshold = energy_threshold
        
        self._pre_roll_frames = max(
            1, int((pre_roll_ms/1000.0)*self.sample_rate/self.frame_samples)
        )
        self._vad = self._init_vad(vad_aggressiveness)
        
    @staticmethod
    def _init_vad(agressiveness: int):
        if webrtcvad is None:
            logger.warning("webrtcvad indisponível; usando fallback por energia RMS.")
            return None
        return webrtcvad.Vad(max(0, min(3, agressiveness)))
    
    def _is_speech(self, pcm_i16: np.ndarray) -> bool:
        frame_ms = (len(pcm_i16) / self.sample_rate)*1000.0
        vad_compatible = (
            self._vad is not None
            and self.channels == 1
            and self.sample_rate in (8000, 16000, 32000, 48000)
            and round(frame_ms) in (10, 20, 30)
        )
        
        if vad_compatible:
            try:
                return bool(self._vad.is_speech(pcm_i16.tobytes(), self.sample_rate))
            except Exception:
                logger.debug("Falha no VAD; usando fallback RMS.", exc_info=True)
                
        rms = float(np.sqrt(np.mean((pcm_i16.astype(np.float32)/32768.0)**2)))
        return rms >= self.energy_threshold
    
    def record_command(
        self, *,
        pre_roll_pcm: list[np.ndarray] | None = None,
        max_seconds: float | None = None,
    ) -> CaptureResult:
        """
        Grava um comando após o wake word até atingir silêncio ou
        limite de tempo.
        """
        limit_sec = self.max_seconds if max_seconds is None else max_seconds
        max_frames = max(1, int((limit_sec*self.sample_rate) / self.frame_samples))
        frame_duration_sec = self.frame_samples / self.sample_rate
        
        pre_roll: collections.deque[np.ndarray] = collections.deque(
            maxlen=self._pre_roll_frames
        )
        if pre_roll_pcm:
            for chunk in pre_roll_pcm[-self._pre_roll_frames :]:
                pre_roll.append(np.asarray(chunk, dtype=np.int16).reshape(-1))
                
        collected: list[np.ndarray] = list(pre_roll)
        speech_frames = 0
        heard_speech = False
        last_voice_ts = time.monotonic()
        stopped_by_silence = False
        
        stream_kwargs: dict[str, object] = {
            "samplerate": self.sample_rate,
            "channels": self.channels,
            "dtype": "int16",
            "blocksize": self.frame_samples,
        }
        if self.input_device is not None:
            stream_kwargs["device"] = self.input_device
            
        with sd.InputStream(**stream_kwargs) as stream:
            for _ in range(max_frames):
                pcm, overflowed = stream.read(self.frame_samples)
                if overflowed:
                    logger.warning("Overflow no buffer de entrada do microfone.")
                
                frame = pcm.reshape(-1).astype(np.int16, copy=False)
                collected.append(frame)
                
                is_speech = self._is_speech(frame)
                now = time.monotonic()
                
                if is_speech:
                    speech_frames += 1
                    heard_speech = True
                    last_voice_ts = now
                elif heard_speech:
                    min_frames = int(self.min_speech_sec / frame_duration_sec)
                    if speech_frames >= min_frames and (now - last_voice_ts) >=  self.silence_timeout_sec:
                        stopped_by_silence = True
                        break
                    
        if not collected:
            empty = np.zeros(0, dtype=np.float32)
            return CaptureResult(empty, self.sample_rate, 0.0, 0, False)
        
        merged_i16 = np.concatenate(collected)
        audio_f32 = (merged_i16.astype(np.float32) / 32768.0).clip(-1.0, 1.0)
        duration_sec = len(audio_f32) / self.sample_rate
        
        return CaptureResult(
            audio_f32=audio_f32,
            sample_rate=self.sample_rate,
            duration_sec=duration_sec,
            speech_frames=speech_frames,
            stopped_by_silence=stopped_by_silence,
        )
        
    def save_wav(self, audio_f32: np.ndarray, output_path: Path) -> Path:
        """
        Salva áudio float32 [-1, 1] em WAV PCM 16-bit para inspeção
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pcm_i16 = (np.clip(audio_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
        
        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm_i16.tobytes())
            
        return output_path
    
    def list_input_devices() -> list[tuple[int, str, int]]:
        """
        Lista dispositivos com canais de entrada disponíveis no
        PipeWire/PortAudio
        """
        devices = []
        for idx, dev in enumerate(sd.query_devices()):
            max_in = int(dev.get("max_input_channels", 0))
            if max_in > 0:
                devices.append((idx, str(dev.get("name", "unknown")), max_in))
        return devices