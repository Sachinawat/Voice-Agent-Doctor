# logic.py

import os
import google.generativeai as genai
from dotenv import load_dotenv
from io import BytesIO
import numpy as np

# --- Kokoro TTS Imports ---
from kokoro import KPipeline
import soundfile as sf
import torch

# --- Configuration ---
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file. Please set it.")

genai.configure(api_key=GOOGLE_API_KEY)

MODEL_NAME = "gemini-1.5-flash-latest"


class MedAILogic:
    def __init__(self):
        """Initializes the logic class with the LLM and TTS models."""
        self.model = None
        self.tts_pipeline = None

        try:
            # Initialize the generative model
            self.model = genai.GenerativeModel(MODEL_NAME)
            
            # --- Initialize Kokoro TTS using KPipeline ---
            print("TTS: Initializing Kokoro pipeline...")
            # 'a' is for American English.
            self.tts_pipeline = KPipeline(lang_code='a')
            print("TTS: Kokoro pipeline initialized successfully.")

        except Exception as e:
            print(f"Error during model initialization: {e}")

    def process_message(self, user_message: str, conversation_history: list):
        """Processes a user message by sending it to Gemini."""
        if not self.model:
            return "Error: Generative model not initialized."
            
        chat = self.model.start_chat(history=conversation_history)
        
        try:
            response = chat.send_message(user_message)
            return response.text
        except Exception as e:
            print(f"An error occurred during Gemini API call: {e}")
            return "I'm sorry, but I'm having connection issues with my AI brain. Please try again."

    def text_to_speech(self, text: str):
        """Converts text to speech using Kokoro KPipeline and returns audio bytes."""
        if not self.tts_pipeline:
            print("TTS Error: Kokoro pipeline not initialized.")
            return None
            
        try:
            print("TTS: Generating audio...")
            # The pipeline returns a generator. We need to collect all audio chunks.
            audio_chunks = []
            
            # Generate audio with a good default voice ('af_heart' is a good choice).
            generator = self.tts_pipeline(text, voice='af_heart', speed=1)

            for i, (gs, ps, audio_chunk) in enumerate(generator):
                audio_chunks.append(audio_chunk)

            if not audio_chunks:
                print("TTS Error: No audio was generated.")
                return None

            # Concatenate all audio chunks into a single numpy array
            full_audio = np.concatenate(audio_chunks)
            
            # Write the combined audio to an in-memory WAV file
            buffer = BytesIO()
            sample_rate = 24000  # Kokoro's default sample rate
            sf.write(buffer, full_audio, sample_rate, format='wav')
            buffer.seek(0)
            
            print("TTS: Audio generation successful.")
            return buffer.getvalue()
            
        except Exception as e:
            print(f"An error occurred during TTS generation: {e}")
            return None