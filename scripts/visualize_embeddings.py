"""Interactive visualization of Word2Vec embeddings with vectors and origin."""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple, Set
import logging

from gensim.models import KeyedVectors
from sklearn.decomposition import PCA
from scipy.spatial.distance import cosine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Common English stopwords to filter
STOPWORDS: Set[str] = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
    'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
    'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those', 'i',
    'you', 'he', 'she', 'it', 'we', 'they', 'them', 'their', 'my', 'your',
    'his', 'her', 'its', 'our', 'am', 'if', 'than', 'so', 'not', 'no', 'yes'
}


def load_embeddings(model_path: str) -> KeyedVectors:
    """Load word embeddings from saved model."""
    logger.info(f"Loading embeddings from {model_path}")
    kv = KeyedVectors.load_word2vec_format(model_path, binary=False)
    logger.info(f"Loaded {len(kv)} word vectors")
    return kv


def filter_words(words: List[str], remove_stopwords: bool = True, 
                 min_length: int = 3) -> List[str]:
    """Filter out stopwords and short words."""
    filtered = []
    for word in words:
        if remove_stopwords and word.lower() in STOPWORDS:
            continue
        if len(word) < min_length:
            continue
        if word == '<UNK>':
            continue
        filtered.append(word)
    return filtered


def visualize_similarity_table(kv: KeyedVectors, word: str, output_dir: Path) -> None:
    """Create clean table of most/least similar words."""
    if word not in kv:
        logger.warning(f"Word '{word}' not in vocabulary")
        return
        
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Most similar
    most_similar = kv.most_similar(word, topn=10)
    df_most = pd.DataFrame(most_similar, columns=['Word', 'Similarity'])
    df_most['Similarity'] = df_most['Similarity'].round(3)
    
    # Least similar (sample for efficiency)
    word_vec = kv[word]
    similarities = []
    sample_words = [w for w in kv.index_to_key[:500] if w != word]
    
    for other_word in sample_words:
        other_vec = kv[other_word]
        sim = 1 - cosine(word_vec, other_vec)
        similarities.append((other_word, sim))
    
    similarities.sort(key=lambda x: x[1])
    df_least = pd.DataFrame(similarities[:10], columns=['Word', 'Similarity'])
    df_least['Similarity'] = df_least['Similarity'].round(3)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle(f'Semantic Similarity for "{word}"', fontsize=14, fontweight='bold')
    
    # Most similar
    ax1.axis('off')
    table1 = ax1.table(
        cellText=df_most.values,
        colLabels=df_most.columns,
        cellLoc='left',
        loc='center',
        colWidths=[0.65, 0.35]
    )
    table1.auto_set_font_size(False)
    table1.set_fontsize(10)
    table1.scale(1, 2)
    for (i, j), cell in table1.get_celld().items():
        if i == 0:
            cell.set_facecolor('#4CAF50')
            cell.set_text_props(weight='bold', color='white')
        else:
            cell.set_facecolor('#f0f0f0' if i % 2 == 0 else 'white')
    ax1.set_title('Most Similar', fontsize=11, fontweight='bold', pad=15)
    
    # Least similar
    ax2.axis('off')
    table2 = ax2.table(
        cellText=df_least.values,
        colLabels=df_least.columns,
        cellLoc='left',
        loc='center',
        colWidths=[0.65, 0.35]
    )
    table2.auto_set_font_size(False)
    table2.set_fontsize(10)
    table2.scale(1, 2)
    for (i, j), cell in table2.get_celld().items():
        if i == 0:
            cell.set_facecolor('#f44336')
            cell.set_text_props(weight='bold', color='white')
        else:
            cell.set_facecolor('#f0f0f0' if i % 2 == 0 else 'white')
    ax2.set_title('Least Similar', fontsize=11, fontweight='bold', pad=15)
    
    plt.tight_layout()
    output_path = output_dir / f'similarity_{word}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved similarity table to {output_path}")


def visualize_analogies(kv: KeyedVectors, analogies: List[Tuple[str, str, str]], 
                       output_dir: Path) -> None:
    """Test word analogies and visualize results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    for word_a, word_b, word_c in analogies:
        try:
            # a:b :: c:?
            predictions = kv.most_similar(positive=[word_b, word_c], negative=[word_a], topn=5)
            results.append({
                'query': f'{word_a} → {word_b}  ::  {word_c} → ?',
                'predictions': predictions
            })
        except KeyError as e:
            logger.warning(f"Skipping analogy - word not found: {e}")
    
    if not results:
        logger.warning("No valid analogies computed")
        return
    
    # Create table
    fig, ax = plt.subplots(figsize=(10, len(results) * 1.8))
    ax.axis('off')
    
    table_data = []
    for r in results:
        table_data.append([r['query'], 'Score'])
        for word, score in r['predictions'][:3]:
            table_data.append([f'  → {word}', f'{score:.3f}'])
        table_data.append(['', ''])
    
    table = ax.table(cellText=table_data, cellLoc='left', loc='center',
                     colWidths=[0.7, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    
    # Style
    for i, row in enumerate(table_data):
        if row[1] == 'Score':
            table[(i, 0)].set_facecolor('#2196F3')
            table[(i, 0)].set_text_props(weight='bold', color='white')
            table[(i, 1)].set_facecolor('#2196F3')
            table[(i, 1)].set_text_props(weight='bold', color='white')
    
    plt.title('Word Analogies', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    
    output_path = output_dir / 'analogies.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved analogies to {output_path}")


def visualize_vector_space_2d(kv: KeyedVectors, words: List[str], 
                               output_dir: Path, highlight_words: List[str] = None) -> None:
    """Create 2D vector space with arrows from origin."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    valid_words = [w for w in words if w in kv]
    if len(valid_words) < 2:
        logger.warning("Not enough valid words for visualization")
        return
    
    logger.info(f"Creating 2D vector space for {len(valid_words)} words")
    
    vectors = np.array([kv[word] for word in valid_words])
    pca = PCA(n_components=2)
    coords = pca.fit_transform(vectors)
    
    fig, ax = plt.subplots(figsize=(16, 12))
    
    # Draw origin
    ax.scatter([0], [0], c='red', s=300, marker='X', linewidths=4, 
              label='Origin', zorder=10, edgecolors='black')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3, linewidth=1.5)
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.3, linewidth=1.5)
    
    # Draw vectors as arrows from origin
    highlight_set = set(highlight_words) if highlight_words else set()
    
    for i, word in enumerate(valid_words):
        is_highlighted = word in highlight_set
        color = 'darkred' if is_highlighted else 'steelblue'
        alpha = 0.9 if is_highlighted else 0.5
        lw = 2.5 if is_highlighted else 1.2
        
        # Arrow from origin to point
        ax.arrow(0, 0, coords[i, 0], coords[i, 1],
                head_width=0.02, head_length=0.03, fc=color, ec=color,
                alpha=alpha, linewidth=lw, length_includes_head=True, zorder=5)
        
        # Point at end
        ax.scatter(coords[i, 0], coords[i, 1], 
                  c=color, s=100 if is_highlighted else 40, 
                  alpha=alpha, edgecolors='black', linewidths=1, zorder=6)
        
        # Label
        if is_highlighted or len(valid_words) < 30:
            ax.annotate(word, (coords[i, 0], coords[i, 1]),
                       fontsize=11 if is_highlighted else 9,
                       fontweight='bold' if is_highlighted else 'normal',
                       alpha=0.95,
                       xytext=(8, 8), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.4', fc='yellow' if is_highlighted else 'white',
                                alpha=0.8, ec='black', linewidth=1))
    
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', 
                 fontsize=13, fontweight='bold')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', 
                 fontsize=13, fontweight='bold')
    ax.set_title('Word Embedding Vector Space\n(Arrows show direction and magnitude from origin)', 
                fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.2, linestyle=':')
    ax.legend(fontsize=11, loc='best')
    
    plt.tight_layout()
    output_path = output_dir / 'vector_space_2d.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved 2D vector space to {output_path}")


def visualize_semantic_clusters(kv: KeyedVectors, words: List[str], 
                                 output_dir: Path, n_clusters: int = 5) -> None:
    """Visualize semantic clusters with color coding and vectors."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    from sklearn.cluster import KMeans
    
    valid_words = [w for w in words if w in kv]
    if len(valid_words) < n_clusters:
        logger.warning(f"Not enough words for {n_clusters} clusters")
        return
    
    logger.info(f"Creating cluster visualization for {len(valid_words)} words")
    
    vectors = np.array([kv[word] for word in valid_words])
    pca = PCA(n_components=2)
    coords = pca.fit_transform(vectors)
    
    # Cluster
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(vectors)
    
    fig, ax = plt.subplots(figsize=(16, 12))
    
    # Plot each cluster
    colors = plt.cm.tab10(np.linspace(0, 1, n_clusters))
    for cluster_id in range(n_clusters):
        mask = clusters == cluster_id
        cluster_coords = coords[mask]
        cluster_words = [valid_words[i] for i in range(len(valid_words)) if mask[i]]
        
        # Vectors from origin
        for i, coord in enumerate(cluster_coords):
            ax.arrow(0, 0, coord[0], coord[1],
                    head_width=0.015, head_length=0.025,
                    fc=colors[cluster_id], ec=colors[cluster_id],
                    alpha=0.5, linewidth=1.2, length_includes_head=True)
        
        # Points
        ax.scatter(cluster_coords[:, 0], cluster_coords[:, 1],
                  c=[colors[cluster_id]], s=100, alpha=0.8,
                  edgecolors='black', linewidths=1,
                  label=f'Cluster {cluster_id + 1}')
        
        # Labels for some words
        for i, word in enumerate(cluster_words[:5]):  # Label first 5 per cluster
            ax.annotate(word, (cluster_coords[i, 0], cluster_coords[i, 1]),
                       fontsize=9, alpha=0.9, fontweight='bold',
                       xytext=(6, 6), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7, ec='black'))
    
    # Origin
    ax.scatter([0], [0], c='red', s=300, marker='X', linewidths=4, zorder=10,
              edgecolors='black', label='Origin')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3, linewidth=1.5)
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.3, linewidth=1.5)
    
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=13, fontweight='bold')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=13, fontweight='bold')
    ax.set_title('Semantic Clusters in Vector Space', fontsize=15, fontweight='bold', pad=15)
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.2, linestyle=':')
    
    plt.tight_layout()
    output_path = output_dir / 'semantic_clusters.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved cluster visualization to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Interactive visualization of Word2Vec embeddings'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        default='word2vec_model_v2',
        help='Path to saved word2vec model'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='visualizations',
        help='Output directory for visualizations'
    )
    parser.add_argument(
        '--num-words',
        type=int,
        default=40,
        help='Number of words to visualize (default: 40)'
    )
    parser.add_argument(
        '--no-filter-stopwords',
        action='store_true',
        help='Do not filter stopwords'
    )
    parser.add_argument(
        '--highlight-words',
        type=str,
        nargs='+',
        help='Words to highlight in visualizations'
    )
    parser.add_argument(
        '--analyze-words',
        type=str,
        nargs='+',
        help='Specific words for similarity analysis'
    )
    
    args = parser.parse_args()
    
    # Load model
    kv = load_embeddings(args.model_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Get interesting words (filter stopwords)
    all_words = kv.index_to_key[:args.num_words * 3]  # Get more for filtering
    filtered_words = filter_words(all_words, remove_stopwords=not args.no_filter_stopwords)
    words_to_viz = filtered_words[:args.num_words]
    
    logger.info(f"Selected {len(words_to_viz)} interesting words for visualization")
    logger.info(f"Sample words: {', '.join(words_to_viz[:10])}")
    
    # Similarity tables for specific words
    analyze_words = args.analyze_words if args.analyze_words else words_to_viz[:5]
    for word in analyze_words:
        visualize_similarity_table(kv, word, output_dir / 'similarities')
    
    # Analogies (product review domain)
    analogies = [
        ('good', 'great', 'bad'),
        ('cheap', 'expensive', 'small'),
        ('buy', 'bought', 'recommend'),
        ('fast', 'slow', 'good'),
        ('easy', 'hard', 'good'),
        ('quality', 'price', 'product'),
    ]
    visualize_analogies(kv, analogies, output_dir)
    
    # Vector space visualizations
    visualize_vector_space_2d(kv, words_to_viz, output_dir, 
                              highlight_words=args.highlight_words)
    
    # Semantic clusters
    visualize_semantic_clusters(kv, words_to_viz, output_dir, n_clusters=5)
    
    logger.info(f"\n✓ All visualizations saved to {output_dir}")
    logger.info("Open the .png files to view the results!")


if __name__ == '__main__':
    main()
