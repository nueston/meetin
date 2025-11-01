import sounddevice as sd
import soundfile as sf
import numpy as np
import os
from datetime import datetime


class AudioRecorder:
    def __init__(self, chunk_seconds=6, sample_rate=44100, channels=2, out_dir='out'):
        self.chunk_seconds = chunk_seconds
        self.sample_rate = sample_rate
        self.channels = channels
        self.input_device = sd.default.device[0]  # Default input device
        self.output_device = None  # To be set if output capture is available
        self.out_dir = out_dir

    def record_chunk(self):
        print(f"Recording {self.chunk_seconds}s from device {self.input_device}...")
        audio = sd.rec(int(self.chunk_seconds * self.sample_rate), samplerate=self.sample_rate, channels=self.channels, device=self.input_device)
        sd.wait()
        return audio

    def save_chunk(self, audio, prefix):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{prefix}_{timestamp}.wav"
        filepath = os.path.join(self.out_dir, filename)
        sf.write(filepath, audio, self.sample_rate)
        return filepath

    def configure(self):
        # List devices
        print("Available audio devices:")
        print(sd.query_devices())
        # Choose input and output devices
        self.input_device = sd.default.device[0]  # Default input
        self.output_device = None
        # Find WASAPI hostapi index
        wasapi_index = None
        for idx, hostapi in enumerate(sd.query_hostapis()):
            if hostapi['name'] == 'Windows WASAPI':
                wasapi_index = idx
                break
        # For WASAPI loopback (output capture), use sounddevice's WASAPI support (Windows only)
        for idx, dev in enumerate(sd.query_devices()):
            if wasapi_index is not None and dev['hostapi'] == wasapi_index and dev['max_output_channels'] > 0 and 'Loopback' in dev['name']:
                output_device = idx
                break

        if self.output_device is None:
            print("No WASAPI loopback device found for output capture. Only input will be recorded.")

