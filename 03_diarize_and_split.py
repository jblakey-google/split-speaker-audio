import os
import argparse
import subprocess
import torch
from dotenv import load_dotenv
from pyannote.audio import Pipeline

# Fix for PyTorch weights_only=True default (Monkeypatch)
original_load = torch.load
def safe_load(*args, **kwargs):
    # Force weights_only=False to allow loading older pyannote models
    kwargs['weights_only'] = False
    return original_load(*args, **kwargs)
torch.load = safe_load

# --- SETTINGS ---
os.environ["PYANNOTE_METRICS_ENABLED"] = "false"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DYLD_LIBRARY_PATH"] = "/opt/homebrew/lib:$DYLD_LIBRARY_PATH"
# Ensure HF_TOKEN is set in .env or environment

load_dotenv()

SAMPLE_RATE = 8000

def split_and_validate(input_file, diarization):
    speaker_segments = {}
    for segment, _, speaker in diarization.itertracks(yield_label=True):
        if speaker not in speaker_segments: 
            speaker_segments[speaker] = []
        speaker_segments[speaker].append((segment.start, segment.end))

    legs = []
    
    # Calculate full duration
    duration_cmd = f"ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 {input_file}"
    total_duration = float(subprocess.check_output(duration_cmd, shell=True))  # noqa: F841
    
    for idx, (speaker, segments) in enumerate(speaker_segments.items()):
        leg_name = f"audio/leg_{'agent' if idx == 0 else 'customer'}.wav"
        
        # Robust Splitting Logic: Mute audio everywhere EXCEPT during the speaker's active segments
        if not segments:
             # Mute entire file
             filter_arg = "volume=0"
        else:
             # Construct keep intervals
             intervals = [f"between(t,{s:.3f},{e:.3f})" for s, e in segments]
             keep_expr = "+".join(intervals)
             # Mute when NOT in keep intervals
             filter_arg = f"volume=0:enable='not({keep_expr})'"

        cmd = [
            'ffmpeg', '-y', 
            '-i', input_file,
            '-af', filter_arg,
            '-map', '0:a', '-ac', '1', '-ar', str(SAMPLE_RATE), leg_name
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            print(f"Error processing {leg_name}:")
            print(result.stderr) 
            raise subprocess.CalledProcessError(result.returncode, result.args, output=result.stdout, stderr=result.stderr)
            
        legs.append(leg_name)

    # --- VALIDATION BLOCK ---
    print("\n✅ Validating Synchronization...")
    durations = []
    for leg in legs:
        d = float(subprocess.check_output(f"ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 {leg}", shell=True))
        durations.append(d)
        print(f" - {leg}: {d:.3f}s")
    
    if len(durations) >= 2:
        if abs(durations[0] - durations[1]) < 0.01:
            print("Success: Legs are synchronized (within 10ms tolerance).")
        else:
            print(f"Warning: Duration mismatch ({abs(durations[0] - durations[1]):.3f}s). Check input metadata.")
    
    return legs

def main():
    parser = argparse.ArgumentParser(description="Diarize and split an audio file into speaker legs.")
    parser.add_argument("input_file", help="Path to the input audio file (WAV format)")
    parser.add_argument("--num_speakers", type=int, default=2, help="Number of speakers to detect (default: 2)")
    args = parser.parse_args()
    
    input_file = args.input_file
        
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found.")
        return

    print(f"🚀 Starting processing for: {input_file}")

    # --- DIARIZATION ---
    print("\n🧠 Analyzing Audio (Using Mac GPU/MPS)...")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=os.getenv("HF_TOKEN"))
    
    if torch.backends.mps.is_available():
        pipeline.to(torch.device("mps"))
        print("Metal Performance Shaders (MPS) Enabled.")

    diarization = pipeline(input_file, num_speakers=args.num_speakers)

    # --- SPLITTING ---
    print("\n✂️  Splitting into Synchronized Call Legs...")
    # Access inner annotation if wrapper
    annotation = diarization.speaker_diarization if hasattr(diarization, "speaker_diarization") else diarization
    
    split_and_validate(input_file, annotation)
    print("\n✨ Done.")

if __name__ == "__main__":
    main()
