import os
import sys
import pickle
from pathlib import Path
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader, Subset, Dataset
import av
import pandas as pd

sys.path.append("../..")

from src.baseline.configs import (
    TRAIN_VIDEO_DIR, TRAIN_CSV_PATH,
    VALIDATION_VIDEO_DIR, VALIDATION_CSV_PATH,
    TEST_VIDEO_DIR, TEST_CSV_PATH,
    FRAMES_PER_SECOND, DEVICE, MAX_FRAME_SIZE
)
from src.baseline.transforms import train_transform, test_transform


class VideoFrameDataset(Dataset):
    def __init__(self, video_root_dir, csv_file_path, frames_per_second=None, transform=None):
        self.video_root_dir = video_root_dir
        self.frames_per_second = frames_per_second
        self.transform = transform
        
        unfiltered_dataframe = pd.read_csv(csv_file_path, delimiter='\t')
        print(f"[INFO] Unfiltered dataset contains {len(unfiltered_dataframe)} samples.")
        
        valid_rows = []
        for _, row in unfiltered_dataframe.iterrows():
            video_path = os.path.join(self.video_root_dir, row['SENTENCE_NAME'] + ".mp4")
            if os.path.exists(video_path):
                valid_rows.append(row)
        self.dataframe = pd.DataFrame(valid_rows)
        print(f"[INFO] Filtered dataset contains {len(self.dataframe)} valid samples.")

    def _extract_frames_tensor(self, video_path):
        """Extract frames from video"""
        frames_tensor = []

        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        try:
            with av.open(video_path) as container:
                stream = container.streams.video[0]
                fps = float(stream.average_rate)
                print(f"[INFO] Video:{video_path} is in FPS: {fps}")

                if self.frames_per_second is None or self.frames_per_second > fps:
                    frame_interval = 1  
                else:
                    frame_interval = int(fps / self.frames_per_second)

                for frame_count, frame in enumerate(container.decode(stream)):
                    if frame_count % frame_interval == 0:
                        img = frame.to_image().convert('RGB') 

                        if img is None: 
                            continue

                        if self.transform is not None:
                            img = self.transform(img) 

                        frames_tensor.append(img)

                    if len(frames_tensor) > MAX_FRAME_SIZE:
                        break

        except Exception as exc:
            print(f"Error processing video {video_path} : {exc}")

        valid_frame_len = len(frames_tensor)
        stacked_frames_tensor = torch.stack(frames_tensor, dim=0)
        
        processed_frames_tensor = self._pad_frames(stacked_frames_tensor, MAX_FRAME_SIZE)
        
        return processed_frames_tensor, valid_frame_len

    def _pad_frames(self, frames_tensor, frame_size):
        """Pad frames to a fixed length"""
        num_frames, channels, height, width = frames_tensor.shape

        if num_frames < frame_size:
            padding = frame_size - num_frames
            padded_tensor = torch.zeros(
                (padding, channels, height, width),
                dtype=frames_tensor.dtype
            )
            frames_tensor = torch.cat([frames_tensor, padded_tensor], dim=0)

        return frames_tensor

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        sentence_name = row['SENTENCE_NAME']
        target_sentence = row['SENTENCE']
        
        video_path = os.path.join(self.video_root_dir, sentence_name + ".mp4")
        
        frames_tensor, num_valid_frames = self._extract_frames_tensor(video_path)
        
        return (frames_tensor, target_sentence, num_valid_frames, sentence_name)


def simple_collate_fn(batch):
    """Simple collate function for single samples"""
    return batch[0]  


def preprocess_and_save_frames(output_dir="data/preprocessed_frames",
                              train_subset_size=None,
                              val_subset_size=None,
                              test_subset_size=None,
                              random_seed=42):

    print(f"  - Train subset size: {train_subset_size or 'ALL'}")
    print(f"  - Val subset size: {val_subset_size or 'ALL'}")
    print(f"  - Test subset size: {test_subset_size or 'ALL'}")
    
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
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
        
        full_dataset = VideoFrameDataset(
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
            batch_size=1,  
            collate_fn=simple_collate_fn,
            shuffle=False,  
            num_workers=0  
        )
        
        all_frames = []
        all_sentences = []
        all_valid_frames = []
        all_video_names = []
        
        print(f"[INFO] Processing {len(dataset)} samples...")
        
        for batch_idx, (frames_tensor, target_sentence, valid_frame_count, video_name) in enumerate(tqdm(dataloader, desc=f"Processing {config['name']}")):
            
            if batch_idx < 3:
                print(f"\n[VERIFICATION] Sample {batch_idx+1}:")
                print(f"  Video: '{video_name}'")
                print(f"  Sentence: '{target_sentence}'")
                print(f"  Valid frames: {valid_frame_count}")
                print(f"  Frame tensor shape: {frames_tensor.shape}")
            
            all_frames.append(frames_tensor.cpu())
            all_sentences.append(target_sentence)
            all_valid_frames.append(valid_frame_count)
            all_video_names.append(video_name)
        
        split_output_dir = output_path / config['name']
        split_output_dir.mkdir(exist_ok=True)
        
        frames_path = split_output_dir / 'frames.pt'
        torch.save(all_frames, frames_path)
        print(f"[INFO] Saved {len(all_frames)} frame tensors to {frames_path}")
        
        total_frames = sum(len(frames) for frames in all_frames)
        if all_frames:
            sample_shape = all_frames[0].shape
            print(f"[INFO] Frame tensor details:")
            print(f"  - Number of samples: {len(all_frames)}")
            print(f"  - Sample shape: {sample_shape}")
            print(f"  - Total frames: {total_frames}")
        
        metadata = {
            'target_sentences': all_sentences,
            'valid_frames': all_valid_frames,
            'video_names': all_video_names,
            'num_samples': len(all_sentences),
            'subset_info': {
                'subset_size': config['subset_size'],
                'full_dataset_size': len(full_dataset),
                'random_seed': random_seed,
                'is_subset': config['subset_size'] is not None
            }
        }
        
        metadata_path = split_output_dir / 'metadata.pkl'
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        print(f"[INFO] Saved metadata with {len(all_sentences)} samples to {metadata_path}")
        
        print(f"[INFO] Completed {config['name']} dataset!")
    
    print(f"\n[INFO] All frame preprocessing completed! Data saved to: {output_dir}")


def verify_preprocessed_frames(data_dir="data/preprocessed_frames", split="test"):
    """
    Verify that preprocessed frame data matches the original video-sentence pairs.
    
    Args:
        data_dir: Directory containing preprocessed data
        split: Which split to verify ('train', 'val', 'test')
    """
    print(f"\n[VERIFICATION] Checking preprocessed frames for {split} split...")
    
    split_path = Path(data_dir) / split
    frames_path = split_path / 'frames.pt'
    metadata_path = split_path / 'metadata.pkl'
    
    if not frames_path.exists() or not metadata_path.exists():
        print(f"[ERROR] Preprocessed data not found at {split_path}")
        return
    
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    
    frames = torch.load(frames_path, map_location='cpu')
    
    print(f"[INFO] Preprocessed frames summary:")
    print(f"  - Number of samples: {len(frames)}")
    print(f"  - Number of sentences: {metadata['num_samples']}")
    print(f"  - Subset info: {metadata.get('subset_info', 'N/A')}")
    
    if frames:
        print(f"  - Sample frame shape: {frames[0].shape}")
        total_frames = sum(len(f) for f in frames)
        print(f"  - Total frames across all samples: {total_frames}")
    
    print(f"\n[INFO] Video-sentence pairs:")
    for i, (sentence, valid_frames, video_name) in enumerate(zip(metadata['target_sentences'], metadata['valid_frames'], metadata['video_names'])):
        print(f"  Sample {i+1}:")
        print(f"    Video: '{video_name}'")
        print(f"    Sentence: '{sentence}'")
        print(f"    Valid frames: {valid_frames}")
        if i < len(frames):
            print(f"    Saved frame tensor shape: {frames[i].shape}")
        print()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fast preprocessing to save raw frame tensors with sentences")
    parser.add_argument("--output_dir", default="data/preprocessed_frames",
                       help="Output directory for preprocessed frames")
    parser.add_argument("--train_size", type=int, default=2,
                       help="Number of training videos to process (None = all)")
    parser.add_argument("--val_size", type=int, default=1,
                       help="Number of validation videos to process (None = all)")
    parser.add_argument("--test_size", type=int, default=1,
                       help="Number of test videos to process (None = all)")
    parser.add_argument("--random_seed", type=int, default=42,
                       help="Random seed for reproducible subset selection")
    parser.add_argument("--verify_only", action="store_true",
                       help="Only verify existing preprocessed data, don't preprocess")
    parser.add_argument("--verify_split", default="test", choices=["train", "val", "test"],
                       help="Which split to verify (when using --verify_only)")
    
    args = parser.parse_args()
    
    if args.verify_only:
        verify_preprocessed_frames(args.output_dir, args.verify_split)
    else:
        print(f"[INFO] Starting frame preprocessing...")
        print(f"  - Output directory: {args.output_dir}")
        print(f"  - Device: {DEVICE}")
        
        preprocess_and_save_frames(
            output_dir=args.output_dir,
            train_subset_size=args.train_size,
            val_subset_size=args.val_size,
            test_subset_size=args.test_size,
            random_seed=args.random_seed
        )
        
        print(f"\n[INFO] Running verification...")
        for split in ["train", "val", "test"]:
            verify_preprocessed_frames(args.output_dir, split) 