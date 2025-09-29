# /// script
import argparse
from huggingface_hub import snapshot_download

p = argparse.ArgumentParser()
p.add_argument("--madnlp", action="store_true")
p.add_argument("--diffopt", action="store_true")
args = p.parse_args()

both = (not args.madnlp) and (not args.diffopt)
if both:
  print("\n\tDownloading DiffOpt and MadNLP systems. Pass --madnlp or --diffopt to pick one of them only\n")

if both or args.diffopt:
  # Download DiffOptSystems dataset
  snapshot_download(repo_id="LearningToOptimize/DiffOptSystems", repo_type="dataset", local_dir="./data/DiffOptSystems")

if both or args.madnlp:
  # Download MadNLP dataset
  snapshot_download(repo_id="LearningToOptimize/MadNLPSystems", repo_type="dataset", local_dir="./data/MadNLP")
