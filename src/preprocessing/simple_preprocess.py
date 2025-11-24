import os
import sys
import pickle
from pathlib import Path
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader, Subset

sys.path.append("../..")

from src.baseline.configs import (
    TRAIN_VIDEO_DIR, TRAIN_CSV_PATH,
    VALIDATION_VIDEO_DIR, VALIDATION_CSV_PATH,
    TEST_VIDEO_DIR, TEST_CSV_PATH,
    FRAMES_PER_SECOND, DEVICE
)
from src.baseline.custom_dataset import FramesAndTextDataset, collate_fn
from src.baseline.dinov2_feature_extractor import DinoV2FeatureExtractor
from src.baseline.transforms import train_transform, test_transform


def preprocess_and_save_features(output_dir="data/preprocessed_simple",
                                train_subset_size=None,
                                val_subset_size=None,
                                test_subset_size=None,
                                random_seed=42):
    """
    Simple preprocessing that saves DinoV2 features and target sentences 
    in the exact same format as the original dataset returns.
    """
    print("[INFO] Starting simple preprocessing...")
    print(f"  - Train subset size: {train_subset_size or 'ALL'}")
    print(f"  - Val subset size: {val_subset_size or 'ALL'}")
    print(f"  - Test subset size: {test_subset_size or 'ALL'}")
        
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    feature_extractor = DinoV2FeatureExtractor(with_cls_token=True)
    
    datasets_config = [
        {
            'name': 'train',
            'video_dir': TRAIN_VIDEO_DIR,
            'csv_path': TRAIN_CSV_PATH,
            'transform': train_transform,
            'subset_size': train_subset_size
        },
        {
            'name': 'val', 
            'video_dir': VALIDATION_VIDEO_DIR,
            'csv_path': VALIDATION_CSV_PATH,
            'transform': test_transform,
            'subset_size': val_subset_size
        },
        {
            'name': 'test',
            'video_dir': TEST_VIDEO_DIR,
            'csv_path': TEST_CSV_PATH,
            'transform': test_transform,
            'subset_size': test_subset_size
        }
    ]
    
    for config in datasets_config:
        print(f"\n[INFO] Processing {config['name']} dataset...")
        
        full_dataset = FramesAndTextDataset(
            video_root_dir=config['video_dir'],
            csv_file_path=config['csv_path'],
            frames_per_second=FRAMES_PER_SECOND,
            transform=config['transform']
        )
        
        print(f"[INFO] Full dataset contains {len(full_dataset)} samples")
        
        if config['subset_size'] is not None:
            subset_size = min(config['subset_size'], len(full_dataset))
            dataset = Subset(full_dataset, indices=range(subset_size))
            print(f"[INFO] Using subset of {subset_size} samples")
        else:
            dataset = full_dataset
            print(f"[INFO] Using all {len(dataset)} samples")
        
        dataloader = DataLoader(
            dataset,
            batch_size=4, 
            collate_fn=collate_fn,
            shuffle=False, 
            num_workers=2
        )
        
        all_features = []
        all_sentences = []
        all_valid_frames = []
        all_video_names = []
        
        print(f"[INFO] Processing {len(dataset)} samples...")
        
        for batch_idx, (frames_tensor, target_sentences, valid_frames, video_names) in enumerate(tqdm(dataloader, desc=f"Processing {config['name']}")):
            
            if batch_idx == 0:
                print(f"\n[VERIFICATION] {config['name'].upper()} dataset samples:")
                for i, (sentence, vf, vname) in enumerate(zip(target_sentences, valid_frames, video_names)):
                    print(f"  Sample {i+1}: Video '{vname}' -> '{sentence}' (valid_frames: {vf})")
                print()
            
            frames_tensor = frames_tensor.to(DEVICE)
            
            with torch.no_grad():
                features = feature_extractor.extract_features(frames_tensor)
                features = features.cpu()
            
            all_features.append(features)
            all_sentences.extend(target_sentences)
            all_valid_frames.extend(valid_frames)
            all_video_names.extend(video_names)
            
            if batch_idx % 10 == 0 and DEVICE == "cuda":
                torch.cuda.empty_cache()
        
        print(f"[INFO] Concatenating features...")
        all_features_tensor = torch.cat(all_features, dim=0)
        
        split_output_dir = output_path / config['name']
        split_output_dir.mkdir(exist_ok=True)
        
        features_path = split_output_dir / 'features.pt'
        torch.save(all_features_tensor, features_path)
        print(f"[INFO] Saved features: {all_features_tensor.shape} to {features_path}")
        
        metadata = {
            'target_sentences': all_sentences,
            'valid_frames': all_valid_frames,
            'video_names': all_video_names,
            'num_samples': len(all_sentences),
            'subset_info': {
                'subset_size': config['subset_size'],
                'full_dataset_size': len(full_dataset),
                'is_subset': config['subset_size'] is not None
            }
        }
        
        metadata_path = split_output_dir / 'metadata.pkl'
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)


def verify_preprocessed_data(data_dir="data/preprocessed_simple", split="test"):
    """
    Verify that preprocessed data matches the original video-sentence pairs.
    
    Args:
        data_dir: Directory containing preprocessed data
        split: Which split to verify ('train', 'val', 'test')
    """
    print(f"\n[VERIFICATION] Checking preprocessed data for {split} split...")
    
    split_path = Path(data_dir) / split
    features_path = split_path / 'features.pt'
    metadata_path = split_path / 'metadata.pkl'
    
    if not features_path.exists() or not metadata_path.exists():
        print(f"[ERROR] Preprocessed data not found at {split_path}")
        return
    
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    
    features = torch.load(features_path, map_location='cpu')
    
    print(f"[INFO] Preprocessed data summary:")
    print(f"  - Features shape: {features.shape}")
    print(f"  - Number of samples: {metadata['num_samples']}")
    print(f"  - Subset info: {metadata.get('subset_info', 'N/A')}")
    
    print(f"\n[INFO] Video-sentence pairs:")
    video_names = metadata.get('video_names', [f'unknown_{i}' for i in range(metadata['num_samples'])])
    for i, (sentence, valid_frames, video_name) in enumerate(zip(metadata['target_sentences'], metadata['valid_frames'], video_names)):
        print(f"  Sample {i+1}:")
        print(f"    Video: '{video_name}'")
        print(f"    Sentence: '{sentence}'")
        print(f"    Valid frames: {valid_frames}")
        print(f"    Feature range: frames {i*30}:{(i+1)*30} in preprocessed tensor")
        print()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Simple preprocessing to save features and sentences")
    parser.add_argument("--output_dir", default="data/preprocessed_simple",
                       help="Output directory for preprocessed data")
    parser.add_argument("--train_size", type=int, default=15,
                       help="Number of training videos to process (None = all)")
    parser.add_argument("--val_size", type=int, default=2,
                       help="Number of validation videos to process (None = all)")
    parser.add_argument("--test_size", type=int, default=2,
                       help="Number of test videos to process (None = all)")
    parser.add_argument("--random_seed", type=int, default=42,
                       help="Random seed for reproducible subset selection")
    parser.add_argument("--verify_only", action="store_true",
                       help="Only verify existing preprocessed data, don't preprocess")
    parser.add_argument("--verify_split", default="test", choices=["train", "val", "test"],
                       help="Which split to verify (when using --verify_only)")
    
    args = parser.parse_args()
    
    if args.verify_only:
        verify_preprocessed_data(args.output_dir, args.verify_split)
    else:
        print(f"[INFO] Starting preprocessing...")
        print(f"  - Output directory: {args.output_dir}")
        print(f"  - Device: {DEVICE}")
        
        preprocess_and_save_features(
            output_dir=args.output_dir,
            train_subset_size=args.train_size,
            val_subset_size=args.val_size,
            test_subset_size=args.test_size,
            random_seed=args.random_seed
        )
        
        print(f"\n[INFO] Running verification...")
        for split in ["train", "val", "test"]:
            verify_preprocessed_data(args.output_dir, split) 