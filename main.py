

from moviepy import VideoFileClip
from faster_whisper import WhisperModel
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import cv2
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image


print("Extracting audio...")

video = VideoFileClip("video.mp4")
video.audio.write_audiofile("audio.wav")


print("Transcribing")

whisper_model = WhisperModel("tiny") 
segments, _ = whisper_model.transcribe("audio.wav")

transcript = []
for segment in segments:
    transcript.append({
        "start": round(segment.start, 2),
        "end": round(segment.end, 2),
        "text": segment.text.strip()
    })


chunks = []
temp_text = ""
start_time = None

for i, t in enumerate(transcript):
    if start_time is None:
        start_time = t['start']

    temp_text += " " + t['text']

    if (i + 1) % 4 == 0:
        chunks.append(f"{start_time} - {t['end']} : {temp_text.strip()}")
        temp_text = ""
        start_time = None

if temp_text:
    chunks.append(f"{start_time} - {transcript[-1]['end']} : {temp_text.strip()}")

print(f"Text chunks: {len(chunks)}")


print("Extracting frames (FAST)")

def extract_frames(video_path, output_folder="frames", interval=10, max_frames=25):
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_count = 0
    saved_count = 0

    while saved_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        time_sec = frame_count / fps

        # save every 10 seconds
        if int(time_sec) % interval == 0 and frame_count % int(fps) == 0:
            filename = f"{output_folder}/frame_{saved_count}.jpg"
            cv2.imwrite(filename, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Frames extracted: {saved_count}")

extract_frames("video.mp4")

print("Loading vision model")

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
vision_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

def describe_image(image_path):
    image = Image.open(image_path).convert('RGB')
    inputs = processor(image, return_tensors="pt")
    out = vision_model.generate(**inputs, max_new_tokens=15)  # 🔥 faster
    return processor.decode(out[0], skip_special_tokens=True)


print("Generating captions")

visual_chunks = []
frame_files = sorted(os.listdir("frames"))

for i, frame in enumerate(frame_files[:25]):  # 🔥 LIMIT
    caption = describe_image(f"frames/{frame}")
    visual_chunks.append(f"Frame {i}: {caption}")

print(f"Visual chunks: {len(visual_chunks)}")


all_chunks = chunks + visual_chunks


print("Generating embeddings")

embed_model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = embed_model.encode(all_chunks)

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(np.array(embeddings))

print("Ready for search!")


while True:
    query = input("\nEnter query (or exit): ")

    if query.lower() == "exit":
        break

    query_embedding = embed_model.encode([query])
    D, I = index.search(np.array(query_embedding), k=5)

    print("\n Results:\n")
    for i in I[0]:
        print(all_chunks[i])