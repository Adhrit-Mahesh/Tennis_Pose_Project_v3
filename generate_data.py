from src.data_generation import build_dataset
from src.video_processing import get_video_metadata

meta = get_video_metadata("data/raw_videos/serve.mp4")
print(meta)


print(build_dataset(
    video_path="data/raw_videos/serve.mp4",
    shot_label="serve",
    output_dir="data/features",
    sample_fps=30,
))
