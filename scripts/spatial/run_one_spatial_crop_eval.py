import argparse
from pathlib import Path

# IMPORTANT:
# This script should call your existing dataset/model evaluation code.
# Add the cumulative_crop transform inside the same place where blur/rotate/contrast/crop were applied.

from spatial_crop_ops import cumulative_crop

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["scienceqa", "mathvista", "mmjee"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--direction", required=True, choices=["topdown", "bottomup", "lefttoright", "righttoleft"])
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--num_parts", required=True, type=int)
    args = parser.parse_args()

    base = Path("/scratch") / Path.home().name / "vlm_chem_eval"
    out_dir = base / "outputs/spatial_crop_traversal" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"{args.model}_{args.dataset}_{args.direction}_step{args.step}.csv"
    out_summary = out_dir / f"{args.model}_{args.dataset}_{args.direction}_step{args.step}_summary.csv"

    print("=" * 80)
    print("You now need to connect this wrapper to your existing evaluator.")
    print("Use cumulative_crop(img, direction, step, num_parts) before inference.")
    print("Output CSV should be:")
    print(out_csv)
    print("Summary CSV should be:")
    print(out_summary)
    print("=" * 80)

    # PSEUDOCODE FOR YOUR EXISTING EVAL LOOP:
    #
    # samples = load_dataset(args.dataset)
    # model = load_model(args.model)
    #
    # for sample in samples:
    #     img = sample["image"].convert("RGB")
    #
    #     if args.step > 0:
    #         img = cumulative_crop(img, args.direction, args.step, args.num_parts)
    #
    #     pred, confidence, entropy = run_model(model, img, sample["prompt"])
    #     correct = parse_and_score(pred, sample["answer"])
    #
    # save rows with:
    # dataset, model, direction, step, crop_fraction,
    # question_id, prediction, answer, correct, confidence, entropy

if __name__ == "__main__":
    main()