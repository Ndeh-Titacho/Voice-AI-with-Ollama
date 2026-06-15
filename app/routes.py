from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
import whisper
import pyttsx3
import requests
import shutil
import uuid
import os
import re

router = APIRouter()

# Load Whisper once
whisper_model = whisper.load_model("tiny")

ASSISTANT_NAME = "Echo"
USE_WAKE_NAME = False

WAKE_WORD_VARIANTS = [
    "echo",
    "eko",
    "ech o",
]

def heard_wake_word(text: str) -> bool:
    normalized = re.sub(r"[^a-zA-Z\s]", "", text.lower()).strip()
    return any(variant in normalized for variant in WAKE_WORD_VARIANTS)

def remove_wake_word(text: str) -> str:
    patterns = [
        r"\becho\b[:,]?\s*",
        r"\beko\b[:,]?\s*",
        r"\bech\s*o\b[:,]?\s*",
    ]

    cleaned = text
    for pattern in patterns:
        cleaned = re.sub(pattern, "", cleaned, count=1, flags=re.IGNORECASE)

    return cleaned.strip()

@router.get("/")
def health_check():
    return {"status": "ok"}

@router.post("/process-audio")
async def process_audio(file: UploadFile = File(...)):
    original_name = file.filename or "audio.webm"
    ext = os.path.splitext(original_name)[1].lower()

    if ext not in [".wav", ".mp3", ".m4a", ".mp4", ".webm", ".mpeg", ".mpga"]:
        ext = ".webm"

    input_filename = f"input_{uuid.uuid4()}{ext}"
    output_filename = f"response_{uuid.uuid4()}.wav"

    try:
        # Save uploaded audio
        with open(input_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Transcribe
        result = whisper_model.transcribe(
            input_filename,
            language="en",
            initial_prompt=(
                "This is a conversation with a voice assistant named Echo. "
                "The assistant name is Echo."
            ),
        )
        user_text = result["text"].strip()

        if not user_text:
            raise HTTPException(status_code=400, detail="No speech detected in audio.")

        # Wake word logic
        cleaned_text = user_text
        if USE_WAKE_NAME:
            if not heard_wake_word(user_text):
                return {
                    "user_text": user_text,
                    "ai_text": "",
                    "audio_url": None,
                    "message": f"Say '{ASSISTANT_NAME}' to talk to the assistant."
                }

            cleaned_text = remove_wake_word(user_text)

            if not cleaned_text:
                cleaned_text = "Hello"

        # Ask Ollama
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": "mistral",
                "stream": False,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"You are an AI voice assistant named {ASSISTANT_NAME}. "
                            f"When asked your name, say your name is {ASSISTANT_NAME}. "
                            "Keep replies short, natural, warm, and conversational because they will be spoken aloud."
                        ),
                    },
                    {
                        "role": "user",
                        "content": cleaned_text,
                    },
                ],
            },
            timeout=60,
        )
        response.raise_for_status()

        data = response.json()
        ai_text = data["message"]["content"].strip()

        if not ai_text:
            raise HTTPException(status_code=500, detail="AI returned an empty response.")

        # Fresh TTS engine per request
        tts_engine = pyttsx3.init()
        try:
            tts_engine.save_to_file(ai_text, output_filename)
            tts_engine.runAndWait()
            tts_engine.stop()
        finally:
            try:
                tts_engine.stop()
            except Exception:
                pass

        if not os.path.exists(output_filename):
            raise HTTPException(status_code=500, detail="Audio file was not created.")

        return {
            "user_text": user_text,
            "ai_text": ai_text,
            "audio_url": f"/audio/{output_filename}",
        }

    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=500, detail=f"Ollama request failed: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(input_filename):
            os.remove(input_filename)

@router.get("/audio/{filename}")
def get_audio(filename: str):
    if not os.path.exists(filename):
        raise HTTPException(status_code=404, detail="Audio file not found.")
    return FileResponse(filename, media_type="audio/wav")