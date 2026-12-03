#!/usr/bin/env python3
"""Demos de reconocimiento de voz usadas durante las prácticas de CUIA.

Modos:
    python examples/speech_demo.py online      # Google Speech (requiere red)
    python examples/speech_demo.py background  # Escucha continua en segundo plano
    python examples/speech_demo.py whisper     # Whisper offline (requiere openai-whisper)

Di «salir», «adiós» o «adios» para terminar.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")

EXIT_WORDS = {"salir", "adios", "adiós", "cerrar", "terminar"}


def demo_online() -> None:
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source)
        print(f"Nivel de ruido calibrado: {recognizer.energy_threshold:.0f}")

    while True:
        with sr.Microphone() as source:
            print("¡Di algo!")
            audio = recognizer.listen(source)
        try:
            texto = recognizer.recognize_google(audio, language="es-ES")
            print(f"Google cree que dijiste: {texto}")
            if texto.lower().strip() in EXIT_WORDS:
                break
        except sr.UnknownValueError:
            print("No se entendió el audio")
        except sr.RequestError as exc:
            print(f"Error contactando con Google: {exc}")


def demo_background() -> None:
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    microphone = sr.Microphone()

    def callback(rec, audio):
        try:
            texto = rec.recognize_google(audio, language="es-ES")
            print(f"Google cree que dijiste: {texto}")
            if any(word in texto.lower() for word in EXIT_WORDS):
                print("Comando de salida detectado. Pulsa Ctrl+C para terminar.")
        except sr.UnknownValueError:
            pass
        except sr.RequestError as exc:
            print(f"Error contactando con Google: {exc}")

    with microphone as source:
        recognizer.adjust_for_ambient_noise(source)
    print("Escuchando en segundo plano... (Ctrl+C para salir)")
    stop_listening = recognizer.listen_in_background(microphone, callback)
    try:
        while True:
            pass
    except KeyboardInterrupt:
        pass
    finally:
        stop_listening(wait_for_stop=False)


def demo_whisper() -> None:
    import speech_recognition as sr
    import whisper

    modelo = whisper.load_model("base")
    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source)
        print("Nivel de ruido calibrado. Di algo...")
        audio = recognizer.listen(source)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio.get_wav_data())
        ruta = tmp.name

    resultado = modelo.transcribe(ruta, language="es")
    print(f"Whisper transcribió: {resultado['text']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "modo",
        choices=("online", "background", "whisper"),
        default="online",
        nargs="?",
    )
    args = parser.parse_args()

    try:
        if args.modo == "online":
            demo_online()
        elif args.modo == "background":
            demo_background()
        else:
            demo_whisper()
    except KeyboardInterrupt:
        print("\nSaliendo...")
    except Exception as exc:  # noqa: BLE001 - demo didáctica
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
