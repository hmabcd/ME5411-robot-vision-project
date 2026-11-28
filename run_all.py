"""Run Tasks 1-7 and apply every trained classifier to the target image.

Accepts the same options as train_compare.py (epochs, learning rate, offline
augmentation, SVM grid, ...).
"""

from argparse import Namespace

from image_pipeline import DEFAULT_ROI, LINE1_ROI, run_pipeline
from predict_chip import main as predict
from train_compare import parse_args, run_experiment


def main(args):
    image = f"{args.data_root}/Test_Image_2026.bmp"
    run_pipeline(image, "outputs/tasks_1_to_6", DEFAULT_ROI, 10)
    run_experiment(args)
    prediction_args = Namespace(
        image=image,
        data_root=args.data_root,
        pipeline_output="outputs/tasks_1_to_6",
        output_dir="outputs/prediction",
        cnn_model=f"{args.output_dir}/models/cnn.pt",
        hog_models=f"{args.output_dir}/models/hog_classifiers.pkl",
        roi=DEFAULT_ROI,
        line1_roi=LINE1_ROI,
        coverage=0.95,
        expected_characters=10,
        seed=args.seed,
    )
    predict(prediction_args)


if __name__ == "__main__":
    main(parse_args())
