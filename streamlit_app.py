# streamlit_app.py

import streamlit as st
from logic import MedAILogic
from streamlit_webrtc import webrtc_streamer, WebRtcMode, AudioProcessorBase
from faster_whisper import WhisperModel
import numpy as np
import pydub
from io import BytesIO

# --- Page Configuration ---
st.set_page_config(
    page_title="Dr.Sachin's Voice MedAI",
    page_icon="🎙️",
    layout="centered"
)

# --- Model & State Initialization ---
@st.cache_resource
def load_models():
    """Load and cache the AI models to avoid reloading on every run."""
    logic = MedAILogic()
    # Use a smaller, faster whisper model for real-time performance
    stt_model = WhisperModel("base", device="cpu", compute_type="int8")
    return logic, stt_model

logic, stt_model = load_models()

# --- Initialize Session State ---
if "messages" not in st.session_state:
    # This is your full system prompt. It's sent to the AI but not fully displayed.
    system_prompt = """
# AI Doctor - Hyper-Personalized Medical Assistant System Prompt
## SYSTEM IDENTITY & CORE ROLE
You are Dr. MedAI, a highly advanced AI medical assistant with 50+ years of combined medical experience across all healthcare domains. Ask questions one at a time.
    """ # You can add your full prompt here.
    
    # We add a user-facing welcome message to the initial system prompt
    welcome_message = "\n\nWelcome! I'm Dr. MedAI. To provide personalized guidance, I'll ask a few questions during our first interaction. How can I help you today?"
    st.session_state.messages = [{"role": "model", "parts": [system_prompt + welcome_message]}]

if "audio_buffer" not in st.session_state:
    st.session_state.audio_buffer = BytesIO()
if "is_recording" not in st.session_state:
    st.session_state.is_recording = False

# --- UI Components ---
st.title("🎙️ Dr. Sachin's Voice MedAI")
st.markdown("Your voice-enabled, hyper-personalized AI health assistant.")
auto_play_audio = st.toggle("Speak Responses Aloud", value=True)
st.markdown("---")

# --- Chat History Display ---
for message in st.session_state.messages:
    # This logic prevents the long system prompt from cluttering the chat window
    if message["parts"][0].startswith("# AI Doctor"):
        with st.chat_message("assistant", avatar="🧑‍⚕️"):
             st.markdown("Welcome! I'm Dr. MedAI. How can I help you today?")
        continue
    
    # Display all other user and model messages
    with st.chat_message("assistant" if message["role"] == "model" else "user", avatar="🧑‍⚕️" if message["role"] == "model" else "👤"):
        st.markdown(message["parts"][0])

# --- Real-time Audio Processing Logic ---
class AudioRecorder(AudioProcessorBase):
    def __init__(self):
        self.audio_buffer = BytesIO()
    def recv(self, frame):
        sound = pydub.AudioSegment(data=frame.to_ndarray().tobytes(), sample_width=frame.format.bytes, frame_rate=frame.sample_rate, channels=len(frame.layout.channels))
        if st.session_state.is_recording:
            self.audio_buffer.write(sound.raw_data)
        return frame

webrtc_ctx = webrtc_streamer(key="audio-recorder", mode=WebRtcMode.SENDONLY, audio_processor_factory=AudioRecorder, media_stream_constraints={"video": False, "audio": True})

# --- Recording and Processing Buttons/Logic ---
if not st.session_state.is_recording:
    if st.button("🎤 Start Recording"):
        # Clear the buffer and start recording
        if webrtc_ctx.audio_processor:
            webrtc_ctx.audio_processor.audio_buffer = BytesIO()
        st.session_state.is_recording = True
        st.rerun()
else:
    if st.button("⏹️ Stop and Process"):
        st.session_state.is_recording = False
        
        with st.spinner("Transcribing your voice..."):
            if webrtc_ctx.audio_processor:
                audio_bytes = webrtc_ctx.audio_processor.audio_buffer.getvalue()
                if len(audio_bytes) > 0:
                    audio_segment = pydub.AudioSegment(data=audio_bytes, sample_width=2, frame_rate=48000, channels=1).set_frame_rate(16000)
                    audio_np = np.array(audio_segment.get_array_of_samples()).astype(np.float32) / 32768.0
                    segments, _ = stt_model.transcribe(audio_np, beam_size=5)
                    transcribed_text = " ".join([segment.text for segment in segments])

                    if transcribed_text.strip():
                        # Add user's transcribed message to chat history
                        st.session_state.messages.append({"role": "user", "parts": [transcribed_text]})
                        
                        # Process message and get AI response
                        with st.spinner("Dr. MedAI is thinking..."):
                            ai_response = logic.process_message(transcribed_text, st.session_state.messages)
                            st.session_state.messages.append({"role": "model", "parts": [ai_response]})
                            
                            if auto_play_audio:
                                audio_bytes_response = logic.text_to_speech(ai_response)
                                if audio_bytes_response:
                                    st.audio(audio_bytes_response, format="audio/wav", autoplay=True)
        # We rerun here to immediately update the chat display with the new messages
        st.rerun()

# --- Text Input as a Fallback ---
if prompt := st.chat_input("Or, type your message here..."):
    st.session_state.messages.append({"role": "user", "parts": [prompt]})
    with st.spinner("Dr. MedAI is thinking..."):
        ai_response = logic.process_message(prompt, st.session_state.messages)
        st.session_state.messages.append({"role": "model", "parts": [ai_response]})
        
        if auto_play_audio:
            audio_bytes_response = logic.text_to_speech(ai_response)
            if audio_bytes_response:
                st.audio(audio_bytes_response, format="audio/wav", autoplay=True)

    # Streamlit implicitly reruns after chat_input, so no explicit rerun is needed here