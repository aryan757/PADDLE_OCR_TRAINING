import sys
import os

# Run native recognition inference using exported model
if __name__ == "__main__":
    repo_root = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(repo_root))
    sys.path.insert(0, os.path.join(repo_root, "tools"))
    from tools.infer import predict_rec, utility

    args = utility.parse_args()
    args.rec_model_dir = os.path.join(repo_root, "PP-OCRv5_server_rec_infer")
    args.image_dir = os.path.join(repo_root, "ocr_dataset/images/nitish101.png")
    args.rec_char_dict_path = os.path.join(repo_root, "ocr_dataset/dict.txt")
    args.use_space_char = True
    args.rec_batch_num = 1

    # Some wheels do not support server head via wheel APIs; bypass their check
    # by calling internal functions via the CLI entry point
    predict_rec.main(args)