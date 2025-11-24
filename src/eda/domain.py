from bertopic import BERTopic
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
from wordcloud import WordCloud

print("Loading How2Sign dataset...")
CSV_PATH = "/Users/tathagatachattopadhyay/Desktop/videos_sign/how2sign_realigned_train.csv"
df = pd.read_csv(CSV_PATH, sep='\t', on_bad_lines='skip', engine='python')

print(f"Loaded {len(df):,} sentences from How2Sign dataset")

sentences = df['SENTENCE'].dropna().tolist()
sentences = [str(s) for s in sentences if str(s).strip()]

print(f"Processing {len(sentences):,} valid sentences")

SAMPLE_SIZE = 31165
if len(sentences) > SAMPLE_SIZE:
    print(f"Sampling {SAMPLE_SIZE:,} sentences for topic modeling...")
    import random
    random.seed(42)
    sentences = random.sample(sentences, SAMPLE_SIZE)

print("Fitting BERTopic model")
topic_model = BERTopic(verbose=True)
topics, probs = topic_model.fit_transform(sentences)

print(f"\nDiscovered {len(topic_model.get_topic_info()) - 1} topics")
print("\nTopic Information:")
print(topic_model.get_topic_info())

print(f"\nTop 5 words and example sentences for each topic:")
for topic_id in range(min(20, len(topic_model.get_topic_info()) - 1)):
    words = topic_model.get_topic(topic_id)
    if words:
        top_words = [word for word, score in words[:10]]
        print(f"\nTopic {topic_id}: {', '.join(top_words)}")
        
        topic_sentences = [sentences[i] for i, t in enumerate(topics) if t == topic_id]
        
        example_count = min(3, len(topic_sentences))
        print(f"Example sentences ({example_count}/{len(topic_sentences)} total):")
        for i in range(example_count):
            sentence = topic_sentences[i]
            if len(sentence) > 100:
                sentence = sentence[:100] + "..."
            print(f"  - {sentence}")

print("\n" + "="*50)
print("CREATING VISUALIZATIONS")
print("="*50)

TOP_N_TOPICS = 20 

def create_topic_wordclouds():
    plt.figure(figsize=(15, 10))
    
    top_n_topics = sorted([t for t in Counter(topics).keys() if t != -1])[:TOP_N_TOPICS]
    cols = min(6, len(top_n_topics))
    rows = (len(top_n_topics) + cols - 1) // cols
    
    for i, topic_id in enumerate(top_n_topics):
        plt.subplot(rows, cols, i+1)
        
        words = topic_model.get_topic(topic_id)
        if words:
            word_freq = {word: score for word, score in words[:20]}
            
            wordcloud = WordCloud(width=200, height=200, 
                                background_color='white',
                                colormap='viridis',
                                max_words=15).generate_from_frequencies(word_freq)
            
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.title(f'Topic {topic_id}', fontsize=10, fontweight='bold')
            plt.axis('off')
    
    plt.suptitle('Domain Word Clouds', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('topic_wordclouds.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_topic_similarity(top_n_topics):
    topic_embeddings = topic_model.topic_embeddings_    
    
    if topic_embeddings is not None:
        from sklearn.metrics.pairwise import cosine_similarity
        similarity_matrix = cosine_similarity(topic_embeddings)
        
        if len(top_n_topics) > 1:
            subset_matrix = similarity_matrix[np.ix_(top_n_topics, top_n_topics)]
            
            plt.figure(figsize=(12, 10))
            sns.heatmap(subset_matrix, 
                       annot=True, 
                       fmt='.2f', 
                       cmap='coolwarm',
                       center=0,
                       xticklabels=[f'T{i}' for i in top_n_topics],
                       yticklabels=[f'T{i}' for i in top_n_topics])
            plt.title(f'Top {TOP_N_TOPICS} Topics - Similarity Matrix\n(Reference keywords shown above)', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig('topic_similarity.png', dpi=300, bbox_inches='tight')
            plt.show()


def plot_topic_keywords_overview():
    topic_counts = Counter(topics)
    if -1 in topic_counts:
        del topic_counts[-1]
    
    top_n_topics = sorted(topic_counts.keys(), key=lambda x: topic_counts[x], reverse=True)[:TOP_N_TOPICS]
    
    plt.figure(figsize=(16, max(8, len(top_n_topics) * 0.4)))
    
    topic_labels = []
    keyword_lists = []
    sentence_counts = []
    
    for topic_id in top_n_topics:
        words = topic_model.get_topic(topic_id)
        if words:
            top_keywords = [word for word, score in words[:8]]
            keyword_string = ', '.join(top_keywords)
            
            topic_labels.append(f'Topic {topic_id}')
            keyword_lists.append(keyword_string)
            sentence_counts.append(topic_counts[topic_id])
    
    y_positions = range(len(topic_labels))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, max(8, len(top_n_topics) * 0.4)), 
                                   gridspec_kw={'width_ratios': [3, 1]})
    
    ax1.barh(y_positions, [1] * len(topic_labels), color='lightblue', alpha=0.3)
    
    for i, (topic, keywords) in enumerate(zip(topic_labels, keyword_lists)):
        ax1.text(0.02, i, f'{topic}: {keywords}', 
                va='center', ha='left', fontsize=10, fontweight='bold')
    
    ax1.set_ylim(-0.5, len(topic_labels) - 0.5)
    ax1.set_xlim(0, 1)
    ax1.set_yticks([])
    ax1.set_xticks([])
    ax1.set_title(f'Top {TOP_N_TOPICS} Topics - Keywords Overview', fontsize=14, fontweight='bold', pad=20)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['bottom'].set_visible(False)
    ax1.spines['left'].set_visible(False)
    
    bars = ax2.barh(y_positions, sentence_counts, color='lightcoral', alpha=0.7)
    ax2.set_yticks(y_positions)
    ax2.set_yticklabels([f'T{t}' for t in top_n_topics])
    ax2.set_xlabel('Number of Sentences', fontsize=12)
    ax2.set_title('Sentences per Topic', fontsize=14, fontweight='bold', pad=20)
    
    for i, (bar, count) in enumerate(zip(bars, sentence_counts)):
        ax2.text(bar.get_width() + max(sentence_counts) * 0.01, bar.get_y() + bar.get_height()/2, 
                str(count), va='center', ha='left', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('topic_keywords_overview.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nTOP {TOP_N_TOPICS} TOPICS REFERENCE (for similarity matrix):")
    print("=" * 80)
    for topic_id in top_n_topics:
        words = topic_model.get_topic(topic_id)
        if words:
            top_keywords = [word for word, score in words[:5]]
            print(f"T{topic_id:2d}: {', '.join(top_keywords)}")
    
    return top_n_topics

def plot_bottom_topic_keywords_overview():
    topic_counts = Counter(topics)
    if -1 in topic_counts:
        del topic_counts[-1]
    
    bottom_n_topics = sorted(topic_counts.keys(), key=lambda x: topic_counts[x])[:TOP_N_TOPICS]
    
    plt.figure(figsize=(16, max(8, len(bottom_n_topics) * 0.4)))
    
    topic_labels = []
    keyword_lists = []
    sentence_counts = []
    
    for topic_id in bottom_n_topics:
        words = topic_model.get_topic(topic_id)
        if words:
            top_keywords = [word for word, score in words[:8]]
            keyword_string = ', '.join(top_keywords)
            topic_labels.append(f'Topic {topic_id}')
            keyword_lists.append(keyword_string)
            sentence_counts.append(topic_counts[topic_id])
    
    y_positions = range(len(topic_labels))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, max(8, len(bottom_n_topics) * 0.4)), 
                                   gridspec_kw={'width_ratios': [3, 1]})
    
    ax1.barh(y_positions, [1] * len(topic_labels), color='lightblue', alpha=0.3)
    for i, (topic, keywords) in enumerate(zip(topic_labels, keyword_lists)):
        ax1.text(0.02, i, f'{topic}: {keywords}', 
                va='center', ha='left', fontsize=10, fontweight='bold')
    ax1.set_ylim(-0.5, len(topic_labels) - 0.5)
    ax1.set_xlim(0, 1)
    ax1.set_yticks([])
    ax1.set_xticks([])
    ax1.set_title(f'Bottom {TOP_N_TOPICS} Topics - Keywords Overview', fontsize=14, fontweight='bold', pad=20)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['bottom'].set_visible(False)
    ax1.spines['left'].set_visible(False)
    
    bars = ax2.barh(y_positions, sentence_counts, color='lightcoral', alpha=0.7)
    ax2.set_yticks(y_positions)
    ax2.set_yticklabels([f'T{t}' for t in bottom_n_topics])
    ax2.set_xlabel('Number of Sentences', fontsize=12)
    ax2.set_title('Sentences per Topic', fontsize=14, fontweight='bold', pad=20)
    for i, (bar, count) in enumerate(zip(bars, sentence_counts)):
        ax2.text(bar.get_width() + max(sentence_counts) * 0.01, bar.get_y() + bar.get_height()/2, 
                str(count), va='center', ha='left', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('bottom_topic_keywords_overview.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nBOTTOM {TOP_N_TOPICS} TOPICS REFERENCE:")
    print("=" * 80)
    for topic_id in bottom_n_topics:
        words = topic_model.get_topic(topic_id)
        if words:
            top_keywords = [word for word, score in words[:5]]
            print(f"T{topic_id:2d}: {', '.join(top_keywords)}")
    
    return bottom_n_topics

def plot_topic_size_distribution():
    topic_counts = Counter(topics)
    if -1 in topic_counts:
        del topic_counts[-1]
    topic_sizes = sorted(topic_counts.values(), reverse=True)
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(topic_sizes)+1), topic_sizes, marker='o', linewidth=2)
    plt.xlabel('Topic Rank (sorted by size)')
    plt.ylabel('Number of Sentences')
    plt.title('Distribution of Topic Sizes (Descending Order)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('topic_size_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Saved topic size distribution plot: topic_size_distribution.png")

def print_diversity_summary():
    topic_counts = Counter(topics)
    if -1 in topic_counts:
        outliers = topic_counts[-1]
        del topic_counts[-1]
    else:
        outliers = 0
    
    total_sentences = sum(topic_counts.values())
    num_topics = len(topic_counts)
    
    print(f"\n" + "="*50)
    print("DATASET DIVERSITY SUMMARY")
    print("="*50)
    print(f"Total Topics Discovered: {num_topics}")
    print(f"Total Sentences Analyzed: {total_sentences:,}")
    print(f"Average Sentences per Topic: {total_sentences/num_topics:.1f}")
    print(f"Topic Coverage: {(total_sentences-outliers)/total_sentences*100:.1f}% of sentences fit into clear topics")
    
    counts = list(topic_counts.values())
    print(f"Topic Balance (std/mean): {np.std(counts)/np.mean(counts):.2f} (lower = more balanced)")
    print(f"Largest Topic: {max(counts)} sentences ({max(counts)/total_sentences*100:.1f}%)")
    print(f"Smallest Topic: {min(counts)} sentences ({min(counts)/total_sentences*100:.1f}%)")

create_topic_wordclouds()
top_n_topics = plot_topic_keywords_overview()
bottom_n_topics = plot_bottom_topic_keywords_overview()
plot_topic_similarity(top_n_topics)
plot_topic_size_distribution()

print_diversity_summary()