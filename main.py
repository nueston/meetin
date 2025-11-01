

from record_audio_chunks import AudioRecorder
from audio_transcriber import AudioTranscriber
import os
import threading
import queue
import time
import logging
from typing import Any, Tuple

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def recorder_worker(recorder: AudioRecorder, out_q: "queue.Queue[Tuple[Any,str]]", stop_event: threading.Event):
    """Producer thread: records audio chunks and pushes (array, filepath) to queue."""
    logger.info("Recorder thread started")
    while not stop_event.is_set():
        try:
            # Record audio chunk - AudioRecorder.record_chunk() takes no parameters
            audio = recorder.record_chunk()
            
            # Save chunk - AudioRecorder.save_chunk(audio, prefix) returns filepath
            audio_path = recorder.save_chunk(audio, 'input')
            
            # Push to queue for transcription
            try:
                out_q.put((audio, audio_path), timeout=1.0)
                logger.info("Queued audio chunk: %s", audio_path)
            except queue.Full:
                logger.warning("Transcription queue full; dropping chunk: %s", audio_path)
                
        except Exception:
            logger.exception("Error in recorder thread")
            # Continue on error to keep recording

    logger.info("Recorder thread stopping")


def transcriber_worker(transcriber: AudioTranscriber, in_q: "queue.Queue[Tuple[Any,str]]", stop_event: threading.Event):
    """Consumer thread: takes items from queue and runs transcription."""
    logger.info("Transcriber thread started")
    while not (stop_event.is_set() and in_q.empty()):
        try:
            audio, path = in_q.get(timeout=1.0)
        except queue.Empty:
            continue

        logger.info("Transcribing chunk from: %s", path)
        try:
            # Use array-based transcription (avoids ffmpeg dependency)
            result = transcriber.transcribe_recorded_chunk(audio, sample_rate=44100, chunk_type='input')
            logger.info("Transcription done: %s", (result.get('text') or '')[:80])
            print(f"📝 Transcription: {result.get('text')}")
        except Exception:
            logger.exception("Array transcription failed, trying file fallback")
            try:
                if path and os.path.exists(path):
                    result = transcriber.transcribe_file(path)
                    logger.info("File transcription done: %s", (result.get('text') or '')[:80])
                    print(f"📝 Transcription (file): {result.get('text')}")
                else:
                    logger.error("Audio file not found for fallback transcription: %s", path)
            except Exception:
                logger.exception("Fallback transcription also failed for %s", path)

        in_q.task_done()

    logger.info("Transcriber thread stopping")


def main():
    # Settings
    CHUNK_SECONDS = 20
    SAMPLE_RATE = 44100  # CD quality
    CHANNELS = 2  # Stereo
    OUT_DIR = 'out'

    os.makedirs(OUT_DIR, exist_ok=True)

    # Create an instance of the AudioRecorder
    recorder = AudioRecorder(CHUNK_SECONDS, SAMPLE_RATE, CHANNELS, OUT_DIR)
    # Configure the recorder (discovers devices)
    recorder.configure()

    # Create transcriber instance (optional)
    transcriber = None
    try:
        transcriber = AudioTranscriber(model_name="medium", device="cuda")
        logger.info("Transcriber initialized")
    except Exception:
        logger.exception("Failed to initialize transcriber; transcription will be disabled")

    # Queue for passing audio between threads
    q: "queue.Queue[Tuple[Any,str]]" = queue.Queue(maxsize=8)
    stop_event = threading.Event()

    # Start recorder thread
    recorder_thread = threading.Thread(target=recorder_worker, args=(recorder, q, stop_event), name='RecorderThread', daemon=True)
    recorder_thread.start()

    # Start transcriber thread only if we have a transcriber
    if transcriber is not None:
        transcriber_thread = threading.Thread(target=transcriber_worker, args=(transcriber, q, stop_event), name='TranscriberThread', daemon=True)
        transcriber_thread.start()
    else:
        transcriber_thread = None

    logger.info("Recording and transcription threads started. Press Ctrl+C to stop.")

    try:
        # Main thread just waits for keyboard interrupt
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        logger.info("Shutdown requested, signaling threads to stop...")
        stop_event.set()

        # Wait for queue to drain and threads to finish
        recorder_thread.join(timeout=5.0)
        if transcriber_thread:
            transcriber_thread.join(timeout=10.0)

        logger.info("Shutdown complete")


if __name__ == "__main__":
    main()
