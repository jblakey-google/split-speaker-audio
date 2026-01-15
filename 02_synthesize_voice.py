import time
import soxr
import json

import wave
import numpy as np
import pyaudio
import ssl
import os

from google.cloud import texttospeech_v1beta1 as texttospeech
from nltk import download
from nltk.tokenize import sent_tokenize
from dotenv import load_dotenv

load_dotenv()

SAMPLE_RATE = os.environ.get("SAMPLE_RATE", 8000)
CHIRP_SAMPLE_RATE = 24000

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

download("punkt_tab")

voice1 = os.environ.get("VOICE_1", "en-AU-Chirp3-HD-Achird")
voice2 = os.environ.get("VOICE_2", "en-IN-Chirp3-HD-Erinome")


def play_audio(audio_array: np.ndarray):
    """Play audio array."""
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=int(SAMPLE_RATE), output=True)
    stream.write(audio_array.tobytes())
    time.sleep(1)
    stream.stop_stream()
    stream.close()
    p.terminate()


def speak(text: str, voice: str):
    """Create audio player and autoplay streaming speech synthesis response."""
    audio_content = bytearray()
    for response in streaming_synthesize(text, voice_name=voice):
        audio_content.extend(response.audio_content)
    audio_array = np.frombuffer(audio_content, dtype=np.int16)
    play_audio(audio_array)


def streaming_synthesize(input_text: str, voice_name: str = "en-US-Chirp3-HD-Charon"):
    """Synthesizes speech from a stream of input text."""
    from google.cloud import texttospeech

    client = texttospeech.TextToSpeechClient()
    streaming_config = texttospeech.StreamingSynthesizeConfig(
        voice=texttospeech.VoiceSelectionParams(name=voice_name),
        streaming_audio_config=texttospeech.StreamingAudioConfig(
            audio_encoding=texttospeech.AudioEncoding.LINEAR16,
            sample_rate_hertz=int(SAMPLE_RATE),
        ),
    )
    config_request = texttospeech.StreamingSynthesizeRequest(
        streaming_config=streaming_config
    )
    text_iterator = sent_tokenize(input_text, language="english")

    def request_generator():
        yield config_request
        for text in text_iterator:
            yield texttospeech.StreamingSynthesizeRequest(
                input=texttospeech.StreamingSynthesisInput(text=text),
            )

    streaming_responses = client.streaming_synthesize(request_generator())
    for response in streaming_responses:
        yield response


def get_voices(lang, region) -> list[texttospeech.Voice]:
    """List available Cloud Text to Speech voices based on language and region."""
    client = texttospeech.TextToSpeechClient()
    response = client.list_voices()
    voices_list = list(response.voices)
    filtered_voices = []
    for voice in voices_list:
        if "chirp" not in voice.name.lower():
            continue
        if lang not in "".join(voice.language_codes):
            continue
        if region not in "".join(voice.language_codes):
            continue
        filtered_voices.append(voice)
    return filtered_voices


def generate_markup_from_transcript(filepath: str) -> None:
    """Generate multi speaker markup from a transcript."""
    turns = []
    with open(filepath, "rb") as file:
        for entry in json.load(file)["entries"]:
            speaker = "HumanAgent" if entry["role"] == "AGENT" else "EndUser"
            turns.append(
                texttospeech.MultiSpeakerMarkup.Turn(
                    speaker=speaker, text=entry["text"]
                )
            )
    markup = texttospeech.MultiSpeakerMarkup(turns=turns)
    return markup


def synthesize_transcript_speech_multi_speaker(
    transcript_filepath: str, save_audio: bool = True) -> None:
    """Synthesizes speech from a transcript file."""
    multi_speaker_config = texttospeech.MultiSpeakerVoiceConfig(
        speaker_voice_configs=[
            texttospeech.MultispeakerPrebuiltVoice(
                speaker_alias="HumanAgent", speaker_id=voice1.split("-")[-1]
            ),
            texttospeech.MultispeakerPrebuiltVoice(
                speaker_alias="EndUser", speaker_id=voice2.split("-")[-1]
            ),
        ]
    )
    markup = generate_markup_from_transcript(transcript_filepath)
    synthesis_input = texttospeech.SynthesisInput(multi_speaker_markup=markup)
    voice = texttospeech.VoiceSelectionParams(
        language_code="en-US",
        model_name="gemini-2.5-flash-tts",
        multi_speaker_voice_config=multi_speaker_config,
    )
    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16
    )
    synthesis_request = texttospeech.SynthesizeSpeechRequest(
        {"input": synthesis_input, "voice": voice, "audio_config": audio_config}
    )
    client = texttospeech.TextToSpeechClient()
    response = client.synthesize_speech(request=synthesis_request)

    audio_array = np.frombuffer(response.audio_content, dtype=np.int16)
    audio_array = resample_audio(audio_array, int(SAMPLE_RATE))

    if save_audio:
        with wave.open("audio/combined_transcript.wav", "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(SAMPLE_RATE))
            wf.writeframes(audio_array.tobytes())
        print("Audio saved to audio/combined_transcript.wav")

    play_audio(audio_array)


def resample_audio(audio_array: np.ndarray, target_sample_rate: int) -> np.ndarray:
    """Resample audio array to target sample rate."""
    # High-quality resampling
    resampled_audio = soxr.resample(
        audio_array, 
        24000, # source rate
        8000,  # target rate
        quality='hq'
    ).astype(np.int16)
    return resampled_audio


if __name__ == "__main__":
    synthesize_transcript_speech_multi_speaker("data/combined_transcript.json")
