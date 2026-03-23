# %%

import numpy as np
import re
from sklearn.datasets import fetch_20newsgroups

def initialize_matrices(vocab_size, embedding_dim):
    embedding_matrix = np.random.randn(vocab_size, embedding_dim) * 0.01
    scoring_matrix = np.random.randn(embedding_dim, vocab_size) * 0.01
    return embedding_matrix, scoring_matrix

def calculate_softmax(raw_scores):
    shifted_scores = raw_scores - np.max(raw_scores)
    exponential_scores = np.exp(shifted_scores)
    probabilities = exponential_scores / np.sum(exponential_scores)
    return probabilities

def calculate_cross_entropy_loss(probabilities, target_word_index):
    predicted_probability = probabilities[target_word_index]
    loss = -np.log(predicted_probability)
    return loss

def forward_pass(context_word_indices, embedding_matrix, scoring_matrix):
    context_embeddings = embedding_matrix[context_word_indices]
    averaged_hidden_state = np.mean(context_embeddings, axis=0)
    
    raw_scores = np.dot(averaged_hidden_state, scoring_matrix)
    probabilities = calculate_softmax(raw_scores)
    
    return averaged_hidden_state, probabilities

def backward_pass(averaged_hidden_state, probabilities, target_word_index, scoring_matrix):
    vocab_size = probabilities.shape[0]
    true_distribution = np.zeros(vocab_size)
    true_distribution[target_word_index] = 1.0
    
    output_error = probabilities - true_distribution
    
    hidden_state_column = averaged_hidden_state.reshape(-1, 1)
    output_error_row = output_error.reshape(1, -1)
    gradient_scoring_matrix = np.dot(hidden_state_column, output_error_row)
    
    gradient_hidden_state = np.dot(output_error, scoring_matrix.T)
    
    return gradient_scoring_matrix, gradient_hidden_state

def update_parameters(embedding_matrix, scoring_matrix, gradient_scoring_matrix, gradient_hidden_state, context_word_indices, learning_rate):
    scoring_matrix = scoring_matrix - (learning_rate * gradient_scoring_matrix)
    
    num_context_words = len(context_word_indices)
    gradient_embedding_slice = gradient_hidden_state / num_context_words
    
    for word_index in context_word_indices:
        embedding_matrix[word_index] = embedding_matrix[word_index] - (learning_rate * gradient_embedding_slice)
        
    return embedding_matrix, scoring_matrix

def single_training_step(context_word_indices, target_word_index, embedding_matrix, scoring_matrix, learning_rate):
    averaged_hidden_state, probabilities = forward_pass(
        context_word_indices, embedding_matrix, scoring_matrix
    )
    
    loss = calculate_cross_entropy_loss(probabilities, target_word_index)
    
    gradient_scoring_matrix, gradient_hidden_state = backward_pass(
        averaged_hidden_state, probabilities, target_word_index, scoring_matrix
    )
    
    embedding_matrix, scoring_matrix = update_parameters(
        embedding_matrix, scoring_matrix, gradient_scoring_matrix, gradient_hidden_state, context_word_indices, learning_rate
    )
    
    return loss, embedding_matrix, scoring_matrix

# %%
# --- 1. Data Loading & Preprocessing ---
print("Fetching 20 Newsgroups dataset...")
dataset = fetch_20newsgroups(
    subset='train', 
    remove=('headers', 'footers', 'quotes')
)

# Grab just the first document to keep computation time reasonable
raw_text = dataset.data[0]

text_no_newlines = raw_text.lower().replace('\n', ' ')

clean_text_with_numbers = re.sub(r'[^a-z0-9 ]', '', text_no_newlines)

collapsed_text = re.sub(r'\s+', ' ', clean_text_with_numbers).strip()

words = collapsed_text.split()

# Build the vocabulary
vocab = list(set(words))
vocab_size = len(vocab)
word_to_index = {word: i for i, word in enumerate(vocab)}
index_to_word = {i: word for i, word in enumerate(vocab)}

print(f"Document contains {len(words)} total words.")
print(f"Vocabulary size: {vocab_size} unique words.\n")

# --- 2. Building Context/Target Pairs (The Sliding Window) ---
window_size = 2 # 2 words before, 2 words after
training_data = []

for i in range(window_size, len(words) - window_size):
    context = (
        words[i - window_size : i] + 
        words[i + 1 : i + window_size + 1]
    )
    target = words[i]
    
    context_indices = [word_to_index[w] for w in context]
    target_index = word_to_index[target]
    
    training_data.append((context_indices, target_index))

# --- 3. The Training Loop ---
embedding_dim = 10
learning_rate = 0.05
epochs = 1000

# Initialize
embedding_matrix, scoring_matrix = initialize_matrices(vocab_size, embedding_dim)

print("Starting training...")

for epoch in range(epochs):
    total_loss = 0
    
    for context_indices, target_index in training_data:
        # single_training_step function
        loss, embedding_matrix, scoring_matrix = single_training_step(
            context_indices, target_index, embedding_matrix, scoring_matrix, learning_rate
        )
        total_loss += loss
        
    average_loss = total_loss / len(training_data)
    
    if epoch % 10 == 0 or epoch == epochs - 1:
        print(f"Epoch {epoch} | Average Loss: {average_loss:.4f}")

# %%
def calculate_word_dot_product(word_a, word_b, embedding_matrix, word_to_index):
    if word_a not in word_to_index or word_b not in word_to_index:
        raise ValueError("One or both words are not in the vocabulary.")
        
    index_a = word_to_index[word_a]
    index_b = word_to_index[word_b]
    
    vector_a = embedding_matrix[index_a]
    vector_b = embedding_matrix[index_b]
    
    dot_product = np.dot(vector_a, vector_b)
    
    return dot_product

# %%
word_pairs_to_test = [
    ("saw", "was"),
    ("car", "car"),
    ("engine", "wondering")
]

for word_a, word_b in word_pairs_to_test:
    current_score = calculate_word_dot_product(
        word_a, word_b, embedding_matrix, word_to_index
    )
    print(f"Dot product between '{word_a}' and '{word_b}': {current_score:.4f}")
# %%
