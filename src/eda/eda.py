import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from collections import Counter
import re

CSV_PATH = "/Users/tathagatachattopadhyay/Desktop/videos_sign/how2sign_realigned_train.csv"
SAVE_PLOTS = True
SAVE_DIR = "/Users/tathagatachattopadhyay/Desktop/encoder/sign-language-recognition/src/baseline/eda/eda_plots"
os.makedirs(SAVE_DIR, exist_ok=True)

print("="*70)
print("HOW2SIGN DATASET - FREQUENCY ANALYSIS")
print("="*70)

df = pd.read_csv(CSV_PATH, sep='\t', on_bad_lines='skip', engine='python')
print(f"Successfully loaded {len(df):,} entries from {CSV_PATH}")
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

print(f"\nTotal entries: {len(df):,}")
print(f"Unique videos: {df['SENTENCE_ID'].nunique():,}")

def clean_text(text):
    """Clean text for word analysis"""
    text = str(text).lower()
    text = re.sub(r'â', '', text)
    text = re.sub(r'[^\w\s]', '', text)  
    text = ' '.join(text.split()) 
    return text

STOPWORDS = {
    'a', 'an', 'the', 'this', 'that', 'these', 'those', 'some', 'any',
    'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'do', 'does', 'did',
    'have', 'has', 'had', 'will', 'would', 'shall', 'should', 'can', 'could', 'may', 'might', 'must',
    'and', 'or', 'but', 'because', 'so', 'if', 'than', 'although', 'though', 'while', 'since', 'as',
    'in', 'on', 'at', 'to', 'from', 'with', 'by', 'of', 'for', 'about', 'into', 'onto', 'under', 'over',
    'who', 'whom', 'whose', 'what', 'which', 'when', 'where', 'why', 'how',
    'uh', 'um', 'oh', 'well', 'like', 'just', 'really', 'very', 'too', 'also', 'yeah', 'hmm', 'mmhmm',
    'maybe', 'perhaps', 'probably', 'guess', 'kind', 'sort',
    'please', 'thank', 'thanks', 'sorry', 'hi', 'hello', 'bye',
    'going', 'want', 'need', 'try', 'make', 'get', 'let', 'know', 'see', 'look', 'take', 'say',
    'here', 'there', 'then', 'now', 'again', 'always', 'never', 'sometimes', 'often', 'once', 'twice', 'soon', 'later', 'before', 'after', 'today', 'tomorrow', 'yesterday', 'already', 'just', 'still', 'yet', 'ever', 'however', 'thus', 'therefore', 'meanwhile', 'besides', 'furthermore', 'moreover', 'anyway', 'else', 'each', 'every', 'either', 'neither', 'both', 'all', 'none', 'few', 'many', 'much', 'most', 'several', 'such', 'very', 'quite', 'rather', 'too', 'enough', 'almost', 'about', 'around', 'along', 'across', 'through', 'toward', 'towards', 'upon', 'within', 'without', 'among', 'between', 'against', 'during', 'per', 'via'
}
def get_words(text):
    cleaned = clean_text(text)
    if not cleaned:
        return []
    words = [word for word in cleaned.split() if word.strip()]
    return [word for word in words if word not in STOPWORDS]

print(f"\nExtracting vocabulary (excluding {len(STOPWORDS)} common stopwords)")
all_words = []
for sentence in df['SENTENCE']:
    all_words.extend(get_words(sentence))

word_counts = Counter(all_words)
total_tokens = len(all_words)
vocabulary_size = len(word_counts)

print(f"Total word tokens (after stopword removal): {total_tokens:,}")
print(f"Unique vocabulary (after stopword removal): {vocabulary_size:,}")
print(f"Vocabulary diversity: {vocabulary_size/total_tokens:.3f}")

# FREQUENCY THRESHOLD ANALYSIS

thresholds = [5, 10, 20, 50, 100, 200, 300, 400, 500]

print(f"{'Threshold':<10} {'Words':<8} {'%Vocab':<8} {'Tokens':<10} {'%Corpus':<8}")
print("-" * 50)

for threshold in thresholds:
    frequent_words = {word: count for word, count in word_counts.items() if count >= threshold}
    
    num_frequent_words = len(frequent_words)
    tokens_from_frequent = sum(frequent_words.values())
    
    vocab_percentage = (num_frequent_words / vocabulary_size) * 100
    corpus_percentage = (tokens_from_frequent / total_tokens) * 100
    
    print(f"≥{threshold:<9} {num_frequent_words:<8} {vocab_percentage:<7.1f}% {tokens_from_frequent:<10,} {corpus_percentage:<7.1f}%")

print(f"\nMOST FREQUENT WORDS AT KEY THRESHOLDS")

key_thresholds = [100, 200, 500]
for threshold in key_thresholds:
    frequent_words = [(word, count) for word, count in word_counts.items() if count >= threshold]
    frequent_words.sort(key=lambda x: x[1], reverse=True)
    
    total_from_these = sum(count for _, count in frequent_words)
    percentage = (total_from_these / total_tokens) * 100
    
    print(f"\n--- Words appearing ≥{threshold} times ---")
    print(f"{len(frequent_words)} words = {percentage:.1f}% of entire corpus")
    print("-" * 45)
    
    for i, (word, count) in enumerate(frequent_words):
        word_percentage = (count / total_tokens) * 100
        print(f"{i+1:2d}. {word:<20} {count:5,} times ({word_percentage:4.1f}%)")

print(f"\nSENTENCE AND TIMING STATISTICS")

df['DURATION'] = df['END_REALIGNED'] - df['START_REALIGNED']
df['WORD_COUNT'] = df['SENTENCE'].apply(lambda x: len(get_words(x)))
df['WPS'] = df['WORD_COUNT'] / df['DURATION'].replace(0, np.nan)
df['CHAR_COUNT'] = df['SENTENCE'].apply(lambda x: len(clean_text(x)))

print(f"Average sentence length: {df['WORD_COUNT'].mean():.1f} words")
print(f"Median sentence length: {df['WORD_COUNT'].median():.0f} words")
print(f"Min sentence length: {df['WORD_COUNT'].min()} words")
print(f"Max sentence length: {df['WORD_COUNT'].max()} words")

print(f"\nTiming statistics:")
print(f"Average duration: {df['DURATION'].mean():.1f} seconds")
print(f"Median duration: {df['DURATION'].median():.1f} seconds")
print(f"Average speaking rate: {df['WPS'].mean():.2f} words per second")

short_sentences = df[df['WORD_COUNT'] <= 10]
medium_sentences = df[(df['WORD_COUNT'] > 10) & (df['WORD_COUNT'] <= 25)]
long_sentences = df[df['WORD_COUNT'] > 25]

print(f"\nSentence length distribution:")
print(f"Short (≤10 words): {len(short_sentences):,} ({len(short_sentences)/len(df)*100:.1f}%)")
print(f"Medium (11-25 words): {len(medium_sentences):,} ({len(medium_sentences)/len(df)*100:.1f}%)")
print(f"Long (>25 words): {len(long_sentences):,} ({len(long_sentences)/len(df)*100:.1f}%)")

short_clips = df[df['DURATION'] <= 5]
medium_clips = df[(df['DURATION'] > 5) & (df['DURATION'] <= 10)]
long_clips = df[df['DURATION'] > 10]

print(f"\nDuration distribution:")
print(f"Short (≤5 sec): {len(short_clips):,} ({len(short_clips)/len(df)*100:.1f}%)")
print(f"Medium (5-10 sec): {len(medium_clips):,} ({len(medium_clips)/len(df)*100:.1f}%)")
print(f"Long (>10 sec): {len(long_clips):,} ({len(long_clips)/len(df)*100:.1f}%)")

#VISUALIZATIONS

plt.figure(figsize=(12, 8))
top_30_words = dict(word_counts.most_common(30))
plt.bar(range(len(top_30_words)), list(top_30_words.values()))
plt.xticks(range(len(top_30_words)), list(top_30_words.keys()), rotation=45, ha='right')
plt.title("Top 30 Most Frequent Words")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.tight_layout()
if SAVE_PLOTS:
    plt.savefig(os.path.join(SAVE_DIR, "top_30_frequency.png"), dpi=300, bbox_inches='tight')
plt.show()

freq_500 = [(word, count) for word, count in word_counts.items() if count >= 500]
freq_300_499 = [(word, count) for word, count in word_counts.items() if 300 <= count < 500]
freq_below_300 = [(word, count) for word, count in word_counts.items() if count < 300]

top_30_500 = sorted(freq_500, key=lambda x: x[1], reverse=True)[:30]
top_30_300_499 = sorted(freq_300_499, key=lambda x: x[1], reverse=True)[:30]
top_30_below_300 = sorted(freq_below_300, key=lambda x: x[1], reverse=True)[:30]

plt.figure(figsize=(12, 6))
if top_30_500:
    words, counts = zip(*top_30_500)
else:
    words, counts = [], []
plt.bar(range(len(words)), counts)
plt.xticks(range(len(words)), words, rotation=45, ha='right')
plt.title("Top 30 Words (Frequency ≥ 500)")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.tight_layout()
if SAVE_PLOTS:
    plt.savefig(os.path.join(SAVE_DIR, "top_30_words_freq_500plus.png"), dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(12, 6))
if top_30_300_499:
    words, counts = zip(*top_30_300_499)
else:
    words, counts = [], []
plt.bar(range(len(words)), counts)
plt.xticks(range(len(words)), words, rotation=45, ha='right')
plt.title("Top 30 Words (Frequency 300–499)")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.tight_layout()
if SAVE_PLOTS:
    plt.savefig(os.path.join(SAVE_DIR, "top_30_words_freq_300_499.png"), dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(12, 6))
if top_30_below_300:
    words, counts = zip(*top_30_below_300)
else:
    words, counts = [], []
plt.bar(range(len(words)), counts)
plt.xticks(range(len(words)), words, rotation=45, ha='right')
plt.title("Top 30 Words (Frequency < 300)")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.tight_layout()
if SAVE_PLOTS:
    plt.savefig(os.path.join(SAVE_DIR, "top_30_words_freq_below_300.png"), dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(10, 6))
plt.hist(df['WORD_COUNT'], bins=30, alpha=0.7, edgecolor='black')
plt.title("Distribution of Sentence Lengths")
plt.xlabel("Number of Words per Sentence")
plt.ylabel("Number of Sentences")
plt.axvline(df['WORD_COUNT'].mean(), color='red', linestyle='--', label=f'Mean: {df["WORD_COUNT"].mean():.1f}')
plt.legend()
if SAVE_PLOTS:
    plt.savefig(os.path.join(SAVE_DIR, "sentence_length_distribution.png"), dpi=300, bbox_inches='tight')
plt.show()

corpus_percentages = []
vocab_percentages = []

for threshold in thresholds:
    frequent_words = {word: count for word, count in word_counts.items() if count >= threshold}
    tokens_from_frequent = sum(frequent_words.values())
    corpus_percentage = (tokens_from_frequent / total_tokens) * 100
    vocab_percentage = (len(frequent_words) / vocabulary_size) * 100
    
    corpus_percentages.append(corpus_percentage)
    vocab_percentages.append(vocab_percentage)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

ax1.plot(thresholds, corpus_percentages, 'o-', linewidth=2, markersize=8)
ax1.set_xlabel('Frequency Threshold')
ax1.set_ylabel('% of Corpus Covered')
ax1.set_title('Corpus Coverage by Frequency Threshold')
ax1.grid(True, alpha=0.3)
for i, (thresh, pct) in enumerate(zip(thresholds, corpus_percentages)):
    ax1.annotate(f'{pct:.1f}%', (thresh, pct), textcoords="offset points", xytext=(0,10), ha='center')

ax2.plot(thresholds, vocab_percentages, 'o-', color='orange', linewidth=2, markersize=8)
ax2.set_xlabel('Frequency Threshold')
ax2.set_ylabel('% of Vocabulary')
ax2.set_title('Vocabulary Percentage by Frequency Threshold')
ax2.grid(True, alpha=0.3)
for i, (thresh, pct) in enumerate(zip(thresholds, vocab_percentages)):
    ax2.annotate(f'{pct:.1f}%', (thresh, pct), textcoords="offset points", xytext=(0,10), ha='center')

plt.tight_layout()
if SAVE_PLOTS:
    plt.savefig(os.path.join(SAVE_DIR, "frequency_threshold_analysis.png"), dpi=300, bbox_inches='tight')
plt.show()

def plot_zipf(word_counts, title, color):
    freqs = np.array(sorted(word_counts.values(), reverse=True))
    ranks = np.arange(1, len(freqs) + 1)
    
    plt.plot(np.log10(ranks), np.log10(freqs), label=title, color=color)

plt.figure(figsize=(8,6))
plot_zipf(word_counts, "How2Sign", "blue")

plt.xlabel("Log Rank")
plt.ylabel("Log Frequency")
plt.title("Zipf Plot: Word Frequency Distribution")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
if SAVE_PLOTS:
    plt.savefig(os.path.join(SAVE_DIR, "zipf_plot.png"), dpi=300, bbox_inches='tight')
plt.show()

top_50_words = sum(count for word, count in word_counts.most_common(50))
top_100_words = sum(count for word, count in word_counts.most_common(100))
top_16_words = sum(count for word, count in word_counts.most_common(16))

print(f"• Dataset: {len(df):,} sentences from {df['VIDEO_ID'].nunique():,} videos")
print(f"• Total words: {total_tokens:,}, unique vocabulary: {vocabulary_size:,}")
print(f"• Top 16 words (1.3% of vocab) = {top_16_words/total_tokens*100:.1f}% of corpus")
print(f"• Top 50 words (4.1% of vocab) = {top_50_words/total_tokens*100:.1f}% of corpus") 
print(f"• Top 100 words (8.3% of vocab) = {top_100_words/total_tokens*100:.1f}% of corpus")
print(f"• Most frequent word: '{word_counts.most_common(1)[0][0]}' appears {word_counts.most_common(1)[0][1]:,} times ({word_counts.most_common(1)[0][1]/total_tokens*100:.1f}%)")
print(f"• Average sentence: {df['WORD_COUNT'].mean():.1f} words, {df['DURATION'].mean():.1f} seconds")
print(f"• Speaking rate: {df['WPS'].mean():.2f} words per second")

if SAVE_PLOTS:
    print(f"\nPlots saved in: {SAVE_DIR}/")
