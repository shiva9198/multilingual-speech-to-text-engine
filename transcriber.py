from faster_whisper import WhisperModel
import logging

class Transcriber:
    def __init__(self, model_size="large-v3", device="cpu", compute_type="int8"):
        self.logger = logging.getLogger("rich")
        
        # Check for local model first to avoid downloading
        import os
        local_model_path = os.path.join(os.getcwd(), "whisper")
        
        if os.path.exists(local_model_path) and os.path.exists(os.path.join(local_model_path, "model.bin")):
            self.logger.info(f"Loading local model from: {local_model_path}")
            model_to_load = local_model_path
        else:
            self.logger.info(f"Loading Whisper model: {model_size} (will download if not cached)...")
            model_to_load = model_size

        try:
            self.model = WhisperModel(model_to_load, device=device, compute_type=compute_type)
            self.logger.info("Model loaded successfully.")
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise

    def transcribe(self, audio_path):
        """
        Transcribe audio file.
        audio_path: str, path to the audio file
        """
        self.logger.info(f"Transcribing file: {audio_path}")
        
        segments, info = self.model.transcribe(
            audio_path, 
            beam_size=5, 
            task="translate", # Always translate to English
            vad_filter=True   # Use built-in VAD
        )
        
        self.logger.info(f"Detected language: {info.language} with probability {info.language_probability:.2f}")

        text = ""
        for segment in segments:
            self.logger.info(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")
            text += segment.text + " "
        
        return text.strip(), info.language
