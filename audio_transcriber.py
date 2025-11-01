import whisper
import numpy as np
import tempfile
import soundfile as sf
import os
from typing import Optional
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class AudioTranscriber:
    """Audio transcription using OpenAI's Whisper model."""
    
    def __init__(self, model_name: str = "base", device: Optional[str] = None):
        self.model_name = model_name
        self.device = device
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the Whisper model with proper device handling."""
        try:
            # Check if CUDA is available and requested
            import torch
            
            if self.device is None:
                # Auto-detect best available device
                if torch.cuda.is_available():
                    self.device = "cuda"
                    logger.info("Auto-detected CUDA GPU, using GPU acceleration")
                else:
                    self.device = "cpu"
                    logger.info("CUDA not available, using CPU")
            
            # Validate device choice
            if self.device.startswith("cuda") and not torch.cuda.is_available():
                logger.warning("CUDA requested but not available, falling back to CPU")
                self.device = "cpu"
            
            logger.info(f"Loading Whisper model: {self.model_name} on {self.device}")
            
            # Load model with explicit device mapping for CPU compatibility
            if self.device == "cpu":
                self.model = whisper.load_model(self.model_name, device="cpu")
            else:
                self.model = whisper.load_model(self.model_name, device=self.device)
            
            logger.info(f"Model loaded successfully on device: {self.model.device}")
            
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            # Try fallback to CPU if GPU loading failed
            if self.device != "cpu":
                logger.info("Attempting fallback to CPU...")
                try:
                    self.device = "cpu"
                    self.model = whisper.load_model(self.model_name, device="cpu")
                    logger.info("Successfully loaded model on CPU as fallback")
                except Exception as fallback_e:
                    logger.error(f"CPU fallback also failed: {fallback_e}")
                    raise fallback_e
            else:
                raise
    
    def _resample_audio(self, audio_data: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """
        Resample audio data to target sample rate.
        Simple resampling using numpy interpolation (no additional dependencies).
        
        Args:
            audio_data (np.ndarray): Input audio data
            orig_sr (int): Original sample rate
            target_sr (int): Target sample rate
        
        Returns:
            np.ndarray: Resampled audio data
        """
        if orig_sr == target_sr:
            return audio_data
        
        # Calculate the ratio and new length
        duration = len(audio_data) / orig_sr
        new_length = int(duration * target_sr)
        
        # Simple linear interpolation resampling
        old_indices = np.linspace(0, len(audio_data) - 1, len(audio_data))
        new_indices = np.linspace(0, len(audio_data) - 1, new_length)
        resampled_audio = np.interp(new_indices, old_indices, audio_data)
        
        return resampled_audio.astype(np.float32)
    
    def transcribe_file(self, audio_path: str, language: Optional[str] = None) -> dict:
        """Transcribe audio from a file using soundfile to avoid ffmpeg dependency."""
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        logger.info(f"Transcribing file: {audio_path}")
        
        try:
            # Load audio using soundfile instead of letting Whisper use ffmpeg
            audio_data, sample_rate = sf.read(audio_path)
            
            # Convert to the format Whisper expects
            if len(audio_data.shape) > 1:
                audio_data = np.mean(audio_data, axis=1)  # Convert stereo to mono
            
            if audio_data.dtype != np.float32:
                audio_data = audio_data.astype(np.float32)
            
            # Resample to 16kHz if needed
            if sample_rate != 16000:
                logger.info(f"Resampling from {sample_rate}Hz to 16000Hz")
                audio_data = self._resample_audio(audio_data, sample_rate, 16000)
            
            result = self.model.transcribe(audio_data, language=language)
            logger.info(f"Transcription completed. Text length: {len(result['text'])}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to transcribe file {audio_path}: {e}")
            raise
    
    def transcribe_array(self, audio_array: np.ndarray, sample_rate: int, 
                        language: Optional[str] = None) -> dict:
        """Transcribe audio from a NumPy array."""
        if audio_array is None or len(audio_array) == 0:
            raise ValueError("Audio array is empty or None")
        
        # Convert stereo to mono if needed
        if len(audio_array.shape) > 1 and audio_array.shape[1] > 1:
            logger.info("Converting stereo audio to mono")
            audio_array = np.mean(audio_array, axis=1)
        
        if audio_array.dtype != np.float32:
            audio_array = audio_array.astype(np.float32)
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            temp_path = temp_file.name
        
        try:
            sf.write(temp_path, audio_array, sample_rate)
            result = self.transcribe_file(temp_path, language=language)
            return result
        except Exception as e:
            logger.error(f"Failed to transcribe audio array: {e}")
            raise
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def transcribe_recorded_chunk(self, audio_chunk: np.ndarray, 
                                 sample_rate: int = 44100, 
                                 chunk_type: str = "unknown",
                                 language: Optional[str] = None) -> dict:
        """Transcribe audio chunk from record_chunk function output."""
        if audio_chunk is None or len(audio_chunk) == 0:
            raise ValueError("Audio chunk is empty or None")
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        chunk_id = f"{chunk_type}_{timestamp}"
        
        logger.info(f"Transcribing {chunk_type} chunk: {chunk_id}")
        
        result = self.transcribe_array(audio_chunk, sample_rate, language=language)
        
        # Add chunk metadata
        result['chunk_id'] = chunk_id
        result['chunk_duration'] = len(audio_chunk) / sample_rate
        result['sample_rate'] = sample_rate
        
        return result
    
