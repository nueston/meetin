"""
Test script to verify AudioTranscriber setup without ffmpeg dependency.
This script tests the transcription functionality using direct audio array processing.
"""

import numpy as np
from audio_transcriber import AudioTranscriber
import os

def test_transcriber_without_ffmpeg():
    """Test the AudioTranscriber using array-based method (no ffmpeg required)."""
    
    print("Testing AudioTranscriber (array-based, no ffmpeg required)")
    print("=" * 60)
    
    try:
        # Initialize transcriber
        print("1. Initializing AudioTranscriber...")
        transcriber = AudioTranscriber(model_name="tiny")  # Use tiny for faster testing
        print(f"✅ Transcriber loaded: {transcriber.get_model_info()}")
        
        # Create a simple test audio (sine wave - should transcribe as silence or noise)
        print("\n2. Creating test audio (sine wave)...")
        duration = 2.0  # 2 seconds
        sample_rate = 16000  # Whisper's preferred sample rate
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        # Create a simple sine wave (this won't produce meaningful transcription, but tests the pipeline)
        frequency = 440  # A4 note
        audio_data = 0.1 * np.sin(2 * np.pi * frequency * t).astype(np.float32)
        
        print(f"✅ Test audio created: {audio_data.shape}, {sample_rate}Hz")
        
        # Test transcription using array method
        print("\n3. Testing array-based transcription...")
        result = transcriber.transcribe_array(audio_data, sample_rate)
        
        print(f"✅ Transcription successful!")
        print(f"   Text: '{result['text']}'")
        print(f"   Language: {result.get('language', 'unknown')}")
        print(f"   Duration: {len(audio_data) / sample_rate:.1f}s")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_with_existing_audio():
    """Test transcription with existing audio files if available."""
    
    print("\n" + "=" * 60)
    print("Testing with existing audio files")
    print("=" * 60)
    
    out_dir = 'out'
    if not os.path.exists(out_dir):
        print(f"No '{out_dir}' directory found. Run the recording first.")
        return
    
    # Find WAV files
    wav_files = [f for f in os.listdir(out_dir) if f.endswith('.wav')]
    if not wav_files:
        print(f"No .wav files found in '{out_dir}' directory.")
        return
    
    try:
        transcriber = AudioTranscriber(model_name="tiny")
        print(f"✅ Transcriber loaded: {transcriber.get_model_info()}")
        
        # Test with the first available file
        test_file = os.path.join(out_dir, wav_files[0])
        print(f"\n📁 Testing with file: {test_file}")
        
        result = transcriber.transcribe_file(test_file)
        print(f"✅ File transcription successful!")
        print(f"   Text: '{result['text']}'")
        print(f"   Language: {result.get('language', 'unknown')}")
        
        return True
        
    except Exception as e:
        print(f"❌ File transcription test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("AudioTranscriber Test Suite")
    print("=" * 60)
    print("This script tests the AudioTranscriber without requiring ffmpeg.")
    print()
    
    # Test 1: Array-based transcription (no ffmpeg)
    test1_success = test_transcriber_without_ffmpeg()
    
    # Test 2: File-based transcription (uses improved method)
    test2_success = test_with_existing_audio()
    
    print("\n" + "=" * 60)
    print("TEST RESULTS SUMMARY")
    print("=" * 60)
    print(f"Array-based transcription: {'✅ PASS' if test1_success else '❌ FAIL'}")
    print(f"File-based transcription:  {'✅ PASS' if test2_success else '❌ FAIL'}")
    
    if test1_success:
        print("\n🎉 AudioTranscriber is working correctly!")
        print("   You can now use main.py for recording and transcription.")
    else:
        print("\n⚠️  There are issues with the AudioTranscriber setup.")
        print("   Check that Whisper is properly installed.")
    
    print("\nNext steps:")
    print("1. Run 'python main.py' to start recording with transcription")
    print("2. The improved version uses array-based processing (no ffmpeg required)")

if __name__ == "__main__":
    main()