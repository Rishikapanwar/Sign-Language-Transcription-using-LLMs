import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from collections import Counter
import re

TRAIN_PATH = "/Users/tathagatachattopadhyay/Desktop/videos_sign/how2sign_realigned_train.csv"
TEST_PATH = "/Users/tathagatachattopadhyay/Desktop/videos_sign/how2sign_realigned_test.csv"
SAVE_PLOTS = True
SAVE_DIR = "comparison_plots"
os.makedirs(SAVE_DIR, exist_ok=True)

print("="*70)
print("TRAIN vs TEST DATASET COMPARISON")
print("="*70)

STOPWORDS = {
    'a', 'an', 'the', 'this', 'that', 'these', 'those', 'some', 'any',
    'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'do', 'does', 'did',
    'have', 'has', 'had', 'will', 'would', 'shall', 'should', 'can', 'could', 'may', 'might', 'must',
    'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
    'my', 'your', 'his', 'her', 'its', 'our', 'their',
    'and', 'or', 'but', 'because', 'so', 'if', 'than', 'although', 'though', 'while', 'since', 'as',
    'in', 'on', 'at', 'to', 'from', 'with', 'by', 'of', 'for', 'about', 'into', 'onto', 'under', 'over',
    'who', 'whom', 'whose', 'what', 'which', 'when', 'where', 'why', 'how',
    'uh', 'um', 'oh', 'well', 'like', 'just', 'really', 'very', 'too', 'also', 'yeah', 'hmm', 'mmhmm',
    'maybe', 'perhaps', 'probably', 'guess', 'kind', 'sort',
    'please', 'thank', 'thanks', 'sorry', 'hi', 'hello', 'bye',
    'going', 'want', 'need', 'try', 'make', 'get', 'let', 'know', 'see', 'look', 'take', 'say',
    'here', 'there', 'then', 'now', 'again', 'always', 'never', 'sometimes', 'often', 'once', 'twice', 
    'soon', 'later', 'before', 'after', 'today', 'tomorrow', 'yesterday', 'already', 'just', 
    'still', 'yet', 'ever', 'however', 'thus', 'therefore', 'meanwhile', 'besides', 
    'furthermore', 'moreover', 'anyway', 'else', 'each', 'every', 'either', 'neither', 
    'both', 'all', 'none', 'few', 'many', 'much', 'most', 'several', 'such', 'very', 
    'quite', 'rather', 'too', 'enough', 'almost', 'about', 'around', 'along', 'across', 
    'through', 'toward', 'towards', 'upon', 'within', 'without', 'among', 'between', 
    'against', 'during', 'per', 'via'
}

def clean_text(text):
    """Clean text for word analysis"""
    text = str(text).lower()
    text = re.sub(r'â', '', text)  
    text = re.sub(r'[^\w\s]', '', text)
    text = ' '.join(text.split())
    return text

def get_words(text):
    """Extract individual words, excluding stopwords"""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    words = [word for word in cleaned.split() if word.strip()]
    return [word for word in words if word not in STOPWORDS]

def get_words_1(text):
    """Extract individual words, excluding stopwords"""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    words = [word for word in cleaned.split() if word.strip()]
    return words


def load_and_process_dataset(file_path, dataset_name):
    """Load and process a dataset"""
    print(f"\nLoading {dataset_name} dataset...")
    df = pd.read_csv(file_path, sep='\t', on_bad_lines='skip', engine='python')
    
    df['DURATION'] = df['END_REALIGNED'] - df['START_REALIGNED']
    df['WORD_COUNT'] = df['SENTENCE'].apply(lambda x: len(get_words(x)))
    df['WPS'] = df['WORD_COUNT'] / df['DURATION'].replace(0, np.nan)
    
    all_words = []
    for sentence in df['SENTENCE']:
        all_words.extend(get_words(sentence))
    
    word_counts = Counter(all_words)
    vocabulary = set(all_words)
    
    print(f"  {len(df):,} sentences, {len(all_words):,} words, {len(vocabulary):,} unique")
    
    return df, all_words, vocabulary, word_counts

def load_and_process_dataset_1(file_path, dataset_name):
    """Load and process a dataset"""
    print(f"\nLoading {dataset_name} dataset...")
    df = pd.read_csv(file_path, sep='\t', on_bad_lines='skip', engine='python')
    
    df['DURATION'] = df['END_REALIGNED'] - df['START_REALIGNED']
    df['WORD_COUNT'] = df['SENTENCE'].apply(lambda x: len(get_words_1(x)))
    df['WPS'] = df['WORD_COUNT'] / df['DURATION'].replace(0, np.nan)
    
    all_words = []
    for sentence in df['SENTENCE']:
        all_words.extend(get_words_1(sentence))
    
    word_counts = Counter(all_words)
    vocabulary = set(all_words)
    
    print(f"  {len(df):,} sentences, {len(all_words):,} words, {len(vocabulary):,} unique")
    
    return df, all_words, vocabulary, word_counts

train_df, train_words, train_vocab, train_word_counts = load_and_process_dataset(TRAIN_PATH, "TRAIN")
test_df, test_words, test_vocab, test_word_counts = load_and_process_dataset(TEST_PATH, "TEST")

print(f"\nBASIC DATASET COMPARISON")
print(f"{'Metric':<20} {'Train':<15} {'Test':<15} {'Ratio':<10}")
print("-" * 60)
print(f"{'Sentences':<20} {len(train_df):,<15} {len(test_df):,<15} {len(test_df)/len(train_df):<10.3f}")
print(f"{'Total Words':<20} {len(train_words):,<15} {len(test_words):,<15} {len(test_words)/len(train_words):<10.3f}")
print(f"{'Unique Words':<20} {len(train_vocab):,<15} {len(test_vocab):,<15} {len(test_vocab)/len(train_vocab):<10.3f}")
print(f"{'Unique Videos':<20} {train_df['VIDEO_ID'].nunique():,<15} {test_df['VIDEO_ID'].nunique():,<15} {test_df['VIDEO_ID'].nunique()/train_df['VIDEO_ID'].nunique():<10.3f}")

print(f"\nVOCABULARY OVERLAP ANALYSIS")

vocab_intersection = train_vocab.intersection(test_vocab)
train_only = train_vocab - test_vocab
test_only = test_vocab - train_vocab

print(f"Words in both datasets: {len(vocab_intersection):,} ({len(vocab_intersection)/len(train_vocab)*100:.1f}% of train vocab)")
print(f"Words only in train: {len(train_only):,} ({len(train_only)/len(train_vocab)*100:.1f}% of train vocab)")
print(f"Words only in test: {len(test_only):,} ({len(test_only)/len(test_vocab)*100:.1f}% of test vocab)")

print(f"\nFREQUENCY THRESHOLD ANALYSIS")
print("How much of each corpus is covered by frequently repeated words")
print()

thresholds = [5, 10, 20, 50, 100, 200, 500]

print(f"{'Threshold':<10} {'Train %':<10} {'Test %':<10} {'Difference':<12}")
print("-" * 45)

for threshold in thresholds:
    train_frequent = {word: count for word, count in train_word_counts.items() if count >= threshold}
    train_tokens_freq = sum(train_frequent.values())
    train_corpus_pct = (train_tokens_freq / len(train_words)) * 100
    
    test_frequent = {word: count for word, count in test_word_counts.items() if count >= threshold}
    test_tokens_freq = sum(test_frequent.values())
    test_corpus_pct = (test_tokens_freq / len(test_words)) * 100
    
    
    print(f"≥{threshold:<9} {train_corpus_pct:<9.1f}% {test_corpus_pct:<9.1f}%")

print(f"\nTOP 20 WORDS COMPARISON")
print(f"{'Rank':<5} {'Train Word':<15} {'Train %':<10} {'Test Word':<15} {'Test %':<10}")
print("-" * 65)

train_top_20 = train_word_counts.most_common(20)
test_top_20 = test_word_counts.most_common(20)

for i in range(20):
    train_word, train_count = train_top_20[i]
    test_word, test_count = test_top_20[i]
    
    train_pct = (train_count / len(train_words)) * 100
    test_pct = (test_count / len(test_words)) * 100
    
    print(f"{i+1:<5} {train_word:<15} {train_pct:<9.2f}% {test_word:<15} {test_pct:<9.2f}%")


plt.figure(figsize=(10, 6))

overlap_sizes = [len(train_only), len(vocab_intersection), len(test_only)]
overlap_labels = [f'Train Only\n{len(train_only):,}', f'Both\n{len(vocab_intersection):,}', f'Test Only\n{len(test_only):,}']
colors = ['lightblue', 'lightgreen', 'lightcoral']

plt.pie(overlap_sizes, labels=overlap_labels, colors=colors, autopct='%1.1f%%', startangle=90)
plt.title('Vocabulary Overlap')

plt.tight_layout()
if SAVE_PLOTS:
    plt.savefig(os.path.join(SAVE_DIR, "vocabulary_overlap.png"), dpi=300, bbox_inches='tight')
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

metrics = [
    ('DURATION', 'Duration (seconds)'),
    ('WORD_COUNT', 'Word Count'),
    ('WPS', 'Words Per Second'),
]

for i, (metric, label) in enumerate(metrics):
    if i < 3:
        row = i // 2
        col = i % 2
        
        train_values = train_df[metric].dropna()
        test_values = test_df[metric].dropna()
        
        axes[row, col].boxplot([train_values, test_values], labels=['Train', 'Test'])
        axes[row, col].set_title(f'{label} Comparison')
        axes[row, col].set_ylabel(label)
        axes[row, col].grid(True, alpha=0.3)

axes[1, 1].axis('off')

plt.tight_layout()
if SAVE_PLOTS:
    plt.savefig(os.path.join(SAVE_DIR, "metrics_boxplots.png"), dpi=300, bbox_inches='tight')
plt.show()

common_top_30 = [word for word, _ in Counter({word: min(train_word_counts[word], test_word_counts[word]) 
                                            for word in vocab_intersection}).most_common(30)]

train_freqs = [(train_word_counts[word] / len(train_words)) * 100 for word in common_top_30]
test_freqs = [(test_word_counts[word] / len(test_words)) * 100 for word in common_top_30]

plt.figure(figsize=(12, 8))
x = np.arange(len(common_top_30))
width = 0.35

plt.bar(x - width/2, train_freqs, width, label='Train', alpha=0.8)
plt.bar(x + width/2, test_freqs, width, label='Test', alpha=0.8)

plt.xlabel('Words')
plt.ylabel('Frequency (%)')
plt.title('Top 30 Common Words - Frequency Comparison')
plt.xticks(x, common_top_30, rotation=45, ha='right')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

if SAVE_PLOTS:
    plt.savefig(os.path.join(SAVE_DIR, "word_frequency_comparison.png"), dpi=300, bbox_inches='tight')
plt.show()

train_percentages = []
test_percentages = []

for threshold in thresholds:
    train_frequent = {word: count for word, count in train_word_counts.items() if count >= threshold}
    train_tokens_freq = sum(train_frequent.values())
    train_pct = (train_tokens_freq / len(train_words)) * 100
    train_percentages.append(train_pct)
    
    test_frequent = {word: count for word, count in test_word_counts.items() if count >= threshold}
    test_tokens_freq = sum(test_frequent.values())
    test_pct = (test_tokens_freq / len(test_words)) * 100
    test_percentages.append(test_pct)

plt.figure(figsize=(10, 6))
plt.plot(thresholds, train_percentages, 'o-', linewidth=2, markersize=8, label='Train')
plt.plot(thresholds, test_percentages, 's-', linewidth=2, markersize=8, label='Test')
plt.xlabel('Frequency Threshold')
plt.ylabel('% of Corpus Covered')
plt.title('Corpus Coverage by Frequency Threshold')
plt.legend()
plt.grid(True, alpha=0.3)

for i, (thresh, train_pct, test_pct) in enumerate(zip(thresholds, train_percentages, test_percentages)):
    plt.annotate(f'{train_pct:.1f}%', (thresh, train_pct), textcoords="offset points", xytext=(0,10), ha='center', fontsize=8)
    plt.annotate(f'{test_pct:.1f}%', (thresh, test_pct), textcoords="offset points", xytext=(0,-15), ha='center', fontsize=8)

plt.tight_layout()
if SAVE_PLOTS:
    plt.savefig(os.path.join(SAVE_DIR, "threshold_comparison.png"), dpi=300, bbox_inches='tight')
plt.show()

print(f"\nSUMMARY")
print(f"• Train: {len(train_df):,} sentences, {len(train_words):,} words, {len(train_vocab):,} unique")
print(f"• Test: {len(test_df):,} sentences, {len(test_words):,} words, {len(test_vocab):,} unique")
print(f"• Vocabulary overlap: {len(vocab_intersection):,} words ({len(vocab_intersection)/len(train_vocab)*100:.1f}% of train)")
print(f"• OOV rate: {oov_rate*100:.2f}% of test tokens unseen in training")
print(f"• Test/Train ratio: {len(test_df)/len(train_df):.3f} (sentences), {len(test_words)/len(train_words):.3f} (words)")

if SAVE_PLOTS:
    print(f"\nPlots saved in: {SAVE_DIR}/")

print("="*70) 