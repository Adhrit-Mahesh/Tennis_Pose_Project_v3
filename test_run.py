from src.pipeline import analyze_video
'''
result = analyze_video(
    video_path="data/raw_videos/jkServe.mp4",
    session_id="test001",
    hand="right",
)

print("Shot type:", result["feedback"]["shot_type"])
print("Errors found:", result["feedback"]["error_count"])
print("\nForm cues:")
for cue in result["feedback"]["form_cues"]:
    print(" -", cue)
print("\nDrills:")
for drill in result["feedback"]["drills"]:
    print(" -", drill["drill"])
'''


result = analyze_video(
    video_path="data/raw_videos/forehand.mp4",
    session_id="test002",
    model_path="models/shot_classifier/model.pkl",
    hand="right",
)

print("Shot type:", result["feedback"]["shot_type"])
print("Confidence:", result["classification"]["confidence"])
print("Errors found:", result["feedback"]["error_count"])
print("\nForm cues:")
for cue in result["feedback"]["form_cues"]:
    print(" -", cue)
print("\nDrills:")
for drill in result["feedback"]["drills"]:
    print(" -", drill["drill"])