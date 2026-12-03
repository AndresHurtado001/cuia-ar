import speech_recognition as sr
import os
import sys
import io
import warnings
import logging


class SpeechRecognizer:
    def __init__(self, lang="es-ES", timeout=1, phrase_limit=3, whisper_model="base"):
        warnings.filterwarnings('ignore')
        logging.disable(logging.CRITICAL)
        self.lang = lang
        self.timeout = timeout
        self.phrase_limit = phrase_limit
        self.recognizer = sr.Recognizer()
        self.whisper_model_name = whisper_model
        self.whisper_model = None

    def _cargar_whisper(self):
        if self.whisper_model is None:
            import whisper
            self.whisper_model = whisper.load_model(self.whisper_model_name)

    def escuchar(self):
        try:
            with sr.Microphone() as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=0.2)
                audio = self.recognizer.listen(source, timeout=self.timeout, phrase_time_limit=self.phrase_limit)
        except sr.WaitTimeoutError:
            return None
        except Exception:
            return None

        try:
            texto = self.recognizer.recognize_google(audio, language=self.lang)
            return texto.lower()
        except sr.UnknownValueError:
            pass
        except sr.RequestError:
            pass

        try:
            self._cargar_whisper()
            audio_data = audio.get_wav_data()
            with io.BytesIO(audio_data) as f:
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(audio_data)
                    tmp_path = tmp.name
                result = self.whisper_model.transcribe(tmp_path, language="es")
                os.unlink(tmp_path)
                return result["text"].lower().strip()
        except Exception:
            return None

    def escuchar_simple(self):
        try:
            with sr.Microphone() as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=0.2)
                audio = self.recognizer.listen(source, timeout=self.timeout, phrase_time_limit=self.phrase_limit)
        except sr.WaitTimeoutError:
            return None
        except Exception:
            return None

        try:
            texto = self.recognizer.recognize_google(audio, language=self.lang)
            return texto.lower()
        except sr.UnknownValueError:
            return None
        except sr.RequestError:
            return None
