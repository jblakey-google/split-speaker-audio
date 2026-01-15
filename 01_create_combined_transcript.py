import json
import os

from google.cloud import storage
from google.cloud.storage import transfer_manager
from dotenv import load_dotenv

load_dotenv()

TRANSCRIPT_BUCKET = os.getenv("TRANSCRIPT_BUCKET", "summarization_integration_test_data")
TRANSCRIPT_PATH = os.getenv("TRANSCRIPT_PATH", None)

def download_transcripts():
    client = storage.Client()
    bucket = client.get_bucket(TRANSCRIPT_BUCKET)
    if TRANSCRIPT_PATH:
        blob = bucket.get_blob(TRANSCRIPT_PATH)
        os.makedirs(os.path.dirname(TRANSCRIPT_PATH), exist_ok=True)
        blob.download_to_filename(TRANSCRIPT_PATH)
    else:
        blobs = bucket.list_blobs()
        os.makedirs(os.path.dirname('./data'), exist_ok=True)
        blob_names = [blob.name for blob in blobs if blob.name.endswith(".json")]
        results = transfer_manager.download_many_to_path(
            bucket=bucket,
            blob_names=blob_names)
        for result in results:
            if isinstance(result, Exception):
                print(f'One of the downloads failed: {result}')

def combine_transcripts():
    transcripts = []
    for filename in sorted(os.listdir("./data")):
        if filename.endswith(".json"):
            with open(f"./data/{filename}", "r") as f:
                transcripts.append(json.load(f))

    combined_transcript = {
        "entries": [],
        "conversation_info": {
            "annotations": []
        }
    }
    for transcript in transcripts:
        combined_transcript["entries"].extend(transcript["entries"])

    # save combined transcript
    with open("./data/combined_transcript.json", "w") as f:
        json.dump(combined_transcript, f, indent=4)

if __name__ == "__main__":
    download_transcripts()
    combine_transcripts()