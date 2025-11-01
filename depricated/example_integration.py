"""
Example integration of AudioTranscriber with record_audio_chunks.py

This file demonstrates how to use the AudioTranscriber class to transcribe
audio directly from the record_chunk function output, as well as from saved files.
"""

import sounddevice as sd
import soundfile as sf
import numpy as np
import os
from datetime import datetime
from audio_transcriber import AudioTranscriber, quick_transcribe

# Settings (matching record_audio_chunks.py)
CHUNK_SECONDS = 6
SAMPLE_RATE = 44100  # CD quality
CHANNELS = 2  # Stereo
OUT_DIR = 'out'

os.makedirs(OUT_DIR, exist_ok=True)

def record_chunk(device, chunk_seconds, sample_rate, channels):
    """Same function as in record_audio_chunks.py"""
    print(f"Recording {chunk_seconds}s from device {device}...")
    audio = sd.rec(int(chunk_seconds * sample_rate), samplerate=sample_rate, channels=channels, device=device)
    sd.wait()
    return audio

def save_chunk(audio, sample_rate, channels, prefix):
    """Same function as in record_audio_chunks.py"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{prefix}_{timestamp}.wav"
    filepath = os.path.join(OUT_DIR, filename)
    sf.write(filepath, audio, sample_rate)
    print(f"Saved: {filepath}")
    return filepath

def record_and_transcribe_example():
    """
    Example showing how to record audio and transcribe it in real-time.
    This integrates the recording functionality with transcription.
    """
    print("=== Record and Transcribe Example ===")
    
    # Initialize the transcriber once (loads the model)
    try:
        transcriber = AudioTranscriber(model_name="base")  # You can use "tiny" for faster processing
        print(f"Transcriber ready: {transcriber.get_model_info()}")
    except Exception as e:
        print(f"Failed to initialize transcriber: {e}")
        print("Make sure Whisper is installed: pip install openai-whisper")
        return
    
    # List devices
    print("\nAvailable audio devices:")
    print(sd.query_devices())
    
    # Use default input device
    input_device = sd.default.device[0]
    
    try:
        print(f"\nStarting recording from device {input_device}...")
        print("Press Ctrl+C to stop\n")
        
        while True:
            # Record audio chunk
            audio_chunk = record_chunk(input_device, CHUNK_SECONDS, SAMPLE_RATE, CHANNELS)
            
            # Save the chunk to file
            saved_filepath = save_chunk(audio_chunk, SAMPLE_RATE, CHANNELS, 'input')
            
            # Method 1: Transcribe directly from the recorded array
            try:
                print("Transcribing from audio array...")
                result = transcriber.transcribe_recorded_chunk(
                    audio_chunk, 
                    sample_rate=SAMPLE_RATE, 
                    chunk_type="input"
                )
                print(f"📝 Transcription (from array): {result['text']}")
                print(f"   Duration: {result['chunk_duration']:.1f}s")
                
            except Exception as e:
                print(f"❌ Transcription from array failed: {e}")
            
            # Method 2: Transcribe from the saved file (alternative approach)
            try:
                print("Transcribing from saved file...")
                result = transcriber.transcribe_file(saved_filepath)
                print(f"📁 Transcription (from file): {result['text']}")
                
            except Exception as e:
                print(f"❌ Transcription from file failed: {e}")
            
            print("-" * 60)
            
    except KeyboardInterrupt:
        print("\nStopped recording and transcription.")

def transcribe_existing_files_example():
    """
    Example showing how to transcribe existing .wav files in the out directory.
    """
    print("=== Transcribe Existing Files Example ===")
    
    if not os.path.exists(OUT_DIR):
        print(f"Directory {OUT_DIR} doesn't exist. Run record_audio_chunks.py first.")
        return
    
    # Find all .wav files in the out directory
    wav_files = [f for f in os.listdir(OUT_DIR) if f.endswith('.wav')]
    
    if not wav_files:
        print(f"No .wav files found in {OUT_DIR}. Record some audio first.")
        return
    
    print(f"Found {len(wav_files)} .wav files in {OUT_DIR}")
    
    # Initialize transcriber
    try:
        transcriber = AudioTranscriber(model_name="base")
        print(f"Transcriber ready: {transcriber.get_model_info()}")
    except Exception as e:
        print(f"Failed to initialize transcriber: {e}")
        return
    
    # Transcribe each file
    for wav_file in sorted(wav_files):
        filepath = os.path.join(OUT_DIR, wav_file)
        print(f"\nTranscribing: {wav_file}")
        
        try:
            result = transcriber.transcribe_file(filepath)
            print(f"📝 Text: {result['text']}")
            print(f"   Language: {result.get('language', 'unknown')}")
            
        except Exception as e:
            print(f"❌ Failed to transcribe {wav_file}: {e}")

def quick_transcribe_example():
    """
    Example using the quick_transcribe convenience function.
    """
    print("=== Quick Transcribe Example ===")
    
    # Check if we have any files to transcribe
    if os.path.exists(OUT_DIR):
        wav_files = [f for f in os.listdir(OUT_DIR) if f.endswith('.wav')]
        if wav_files:
            sample_file = os.path.join(OUT_DIR, wav_files[0])
            try:
                text = quick_transcribe(sample_file, model_name="base")
                print(f"Quick transcription of {wav_files[0]}:")
                print(f"📝 {text}")
            except Exception as e:
                print(f"Quick transcription failed: {e}")
        else:
            print("No .wav files found for quick transcription example.")
    else:
        print("No out directory found. Record some audio first.")

if __name__ == "__main__":
    print("AudioTranscriber Integration Examples")
    print("====================================")
    
    # Check if whisper is available
    try:
        import whisper
        print("✅ Whisper is available")
    except ImportError:
        print("❌ Whisper not found. Install it with: pip install openai-whisper")
        print("   Or check your proxy configuration if you're behind a corporate firewall.")
        exit(1)
    
    # Run examples
    choice = input("\nChoose example:\n1. Record and transcribe in real-time\n2. Transcribe existing files\n3. Quick transcribe demo\nEnter choice (1-3): ")
    
    if choice == "1":
        record_and_transcribe_example()
    elif choice == "2":
        transcribe_existing_files_example()
    elif choice == "3":
        quick_transcribe_example()
    else:
        print("Invalid choice. Running transcribe existing files example...")
        transcribe_existing_files_example()