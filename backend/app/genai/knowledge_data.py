"""
Curated curriculum knowledge base used for Retrieval-Augmented Generation (RAG).

Each entry is one source document. Documents are chunked, embedded and retrieved at
question time so the LLM answers from *this* material instead of guessing.
You can extend it by dropping extra .md files into backend/knowledge/ (see knowledge_base.py).
"""

KNOWLEDGE_DOCS = [
    # ---------------- Data Scientist path ----------------
    ("ds-python", "Python Basics - Core Concepts",
     "Python is an interpreted, dynamically typed language. Core data structures are lists (ordered, mutable), "
     "tuples (ordered, immutable), dictionaries (key-value pairs) and sets (unique items). Control flow uses if/elif/else, "
     "for and while loops. Functions are defined with def and can have default arguments. List comprehensions such as "
     "[x*x for x in nums if x > 0] build lists concisely. Libraries like NumPy and pandas add fast arrays and tables for analysis."),
    ("ds-python", "Python Basics - Common Mistakes",
     "Frequent beginner mistakes: modifying a list while looping over it, using a mutable default argument like def f(x=[]), "
     "confusing = (assignment) with == (comparison), and forgetting that indexing starts at 0. Use enumerate() instead of "
     "range(len(x)), and prefer dict.get(key, default) to avoid KeyError."),
    ("ds-stats", "Statistics Fundamentals - Descriptive Statistics",
     "The mean is the sum of values divided by their count; it is sensitive to outliers. The median is the middle value of "
     "sorted data and is robust to outliers. The mode is the most frequent value. Variance measures average squared distance "
     "from the mean and standard deviation is its square root, in the same units as the data. For a sample, divide by n-1 "
     "(Bessel's correction) to get an unbiased variance estimate."),
    ("ds-stats", "Statistics Fundamentals - Distributions and Spread",
     "A normal distribution is symmetric and bell shaped; about 68 percent of data lies within 1 standard deviation of the mean, "
     "95 percent within 2 and 99.7 percent within 3. Skewed data pulls the mean toward the tail. Quartiles split sorted data "
     "into four parts and the interquartile range (Q3 - Q1) is used to flag outliers with the 1.5 x IQR rule. Box plots and "
     "histograms are standard ways to see spread."),
    ("ds-probability", "Probability - Basic Rules",
     "Probability of an event is a number between 0 and 1. For independent events P(A and B) = P(A) x P(B). For mutually exclusive "
     "events P(A or B) = P(A) + P(B). The complement rule says P(not A) = 1 - P(A). Conditional probability is "
     "P(A|B) = P(A and B) / P(B). Fair coin tosses are independent: each toss has probability 0.5 regardless of previous results."),
    ("ds-probability", "Probability - Bayes Theorem and Expectation",
     "Bayes theorem: P(A|B) = P(B|A) x P(A) / P(B). It updates a prior belief with new evidence, and is the basis of Naive Bayes "
     "classifiers. The expected value of a random variable is the probability-weighted average of its outcomes. Common distributions: "
     "Bernoulli (one yes/no trial), Binomial (number of successes in n trials) and Normal (continuous bell curve)."),
    ("ds-sql", "SQL Basics - Querying",
     "SELECT chooses columns, FROM names the table, WHERE filters rows before grouping, GROUP BY groups rows for aggregates such as "
     "COUNT, SUM, AVG, MIN and MAX, and HAVING filters groups after aggregation. ORDER BY sorts and LIMIT restricts rows. "
     "Execution order is FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT."),
    ("ds-sql", "SQL Basics - Joins",
     "INNER JOIN keeps rows with matches in both tables. LEFT JOIN keeps every row from the left table and fills NULL where the right "
     "table has no match. RIGHT JOIN is the mirror image and FULL OUTER JOIN keeps unmatched rows from both. Join on keys, for example "
     "ON orders.customer_id = customers.id. Use table aliases to keep queries readable and watch out for duplicate rows from one-to-many joins."),
    ("ds-viz", "Data Visualization - Choosing Charts",
     "Use histograms for the distribution of one numeric variable, scatter plots for the relationship between two numeric variables, "
     "bar charts for comparing categories, line charts for trends over time and heatmaps for correlation matrices. Seaborn and "
     "Matplotlib are the main Python plotting libraries. Good charts have labelled axes, a title and a clear message."),
    ("ds-viz", "Data Visualization - Pitfalls",
     "Avoid truncated y-axes on bar charts, 3D pie charts and too many colors. Check for overplotting in scatter plots by using "
     "transparency. Correlation shown in a chart does not prove causation."),
    ("ds-ml-basics", "Machine Learning Basics - Overview",
     "Supervised learning learns from labelled examples (regression predicts numbers, classification predicts categories). "
     "Unsupervised learning finds structure without labels, for example clustering. Data is split into training, validation and test sets. "
     "Overfitting means the model memorises training data and fails on new data; underfitting means it is too simple. "
     "This is the bias-variance trade-off. Cross-validation gives a more reliable performance estimate."),
    ("ds-ml-basics", "Machine Learning Basics - Workflow",
     "A typical workflow: define the problem, collect and clean data, engineer features, split the data, train a baseline model, "
     "evaluate with the right metric, tune hyperparameters and monitor. Data leakage happens when information from the test set "
     "influences training, giving unrealistically good scores. Always fit scalers on the training set only."),
    ("ds-regression", "Regression - Linear Regression",
     "Linear regression fits y = w x + b by minimising mean squared error (MSE). The slope w is the change in y per unit of x and "
     "the intercept b is the value of y when x is 0. Ordinary least squares has a closed form solution and gradient descent can also "
     "be used. R squared measures the fraction of variance explained. Assumptions: linearity, independent errors, constant variance and roughly normal residuals."),
    ("ds-regression", "Regression - Regularization and Metrics",
     "Ridge (L2) regression adds the sum of squared weights to the loss and shrinks coefficients; Lasso (L1) adds the sum of absolute "
     "weights and can set some coefficients to exactly zero, acting as feature selection. Metrics: MAE (average absolute error), "
     "MSE, RMSE (same units as target) and R squared. Residual plots reveal non-linearity."),
    ("ds-classification", "Classification - Models and Metrics",
     "Logistic regression outputs a probability with the sigmoid function and a threshold, usually 0.5, turns it into a class. "
     "Other classifiers: decision trees, random forests, k-nearest neighbours and support vector machines. Accuracy can mislead on "
     "imbalanced data. Precision = TP / (TP + FP), recall = TP / (TP + FN) and F1 is their harmonic mean. The confusion matrix "
     "lists TP, FP, TN and FN. ROC-AUC summarises performance across thresholds."),
    ("ds-classification", "Classification - Class Imbalance",
     "When one class is rare, a model can reach high accuracy by always predicting the majority class. Remedies: resampling "
     "(oversampling the minority with SMOTE or undersampling the majority), class weights in the loss, choosing the threshold "
     "to favour recall or precision, and evaluating with precision-recall curves rather than accuracy."),

    # ---------------- AI Engineer path ----------------
    ("ai-python", "Python for AI Engineering",
     "Modern LLM services rely on asyncio: async def functions and await let a server handle many I/O-bound requests concurrently. "
     "Streaming responses yield tokens as they are generated. Pydantic models define typed schemas to validate inputs and LLM outputs. "
     "FastAPI combines type hints, Pydantic and async support to build APIs quickly. Use httpx for async HTTP calls and always set timeouts and retries."),
    ("ai-linalg", "Linear Algebra for AI",
     "A vector is an ordered list of numbers; embeddings are vectors in a high-dimensional space. The dot product a . b = sum(a_i b_i) "
     "grows when vectors point in the same direction. Cosine similarity = (a . b) / (|a| |b|) ranges from -1 to 1 and ignores vector "
     "length, which is why it is the default for comparing text embeddings. A matrix multiplication applies a linear transformation; "
     "neural network layers are matrix multiplications plus non-linearities."),
    ("ai-ml", "Machine Learning - Gradient Descent",
     "A loss function measures how wrong predictions are. Gradient descent updates parameters in the opposite direction of the gradient: "
     "w = w - learning_rate x dLoss/dw. A learning rate that is too large diverges and one that is too small trains slowly. Stochastic and "
     "mini-batch gradient descent use subsets of data per step. Adam adds momentum and per-parameter adaptive learning rates."),
    ("ai-nn", "Neural Networks - Fundamentals",
     "A neuron computes a weighted sum of inputs plus a bias and applies a non-linear activation such as ReLU (max(0, x)), GELU or sigmoid. "
     "Without non-linear activations a stack of layers collapses into a single linear map. Backpropagation applies the chain rule to compute "
     "gradients of the loss for every weight, layer by layer from output to input. Softmax turns final scores into a probability distribution."),
    ("ai-dl", "Deep Learning - Training Stability",
     "Residual (skip) connections add a layer's input to its output, y = x + f(x), which eases gradient flow in very deep networks. "
     "Layer normalization stabilises activations. Dropout and weight decay reduce overfitting. Vanishing gradients make early layers learn "
     "slowly and exploding gradients are controlled with gradient clipping. Scaling laws show loss falls predictably as model size, data and compute grow."),
    ("ai-transformers", "Transformers - Attention",
     "Self-attention lets every token look at every other token. Each token is projected into a Query, Key and Value vector. "
     "Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V. Dividing by sqrt(d_k) keeps dot products from growing too large before softmax. "
     "Multi-head attention runs several attention functions in parallel so the model can focus on different relationships. "
     "Positional encodings tell the model token order."),
    ("ai-transformers", "Transformers - Inference and KV Cache",
     "Decoder-only transformers generate one token at a time. The KV cache stores the keys and values of previous tokens so they are not "
     "recomputed on every step, trading memory for speed. Causal masking stops a token from attending to future tokens. Context window "
     "length limits how many tokens the model can see at once."),
    ("ai-genai", "Generative AI - Decoding and Sampling",
     "LLMs are autoregressive: they predict a probability distribution over the next token and sample from it. Temperature rescales the "
     "distribution: low temperature (near 0) is focused and deterministic, high temperature is more diverse and creative. Top-k sampling keeps the "
     "k most likely tokens. Nucleus (top-p) sampling keeps the smallest set of tokens whose cumulative probability reaches p. Greedy decoding always picks the most likely token."),
    ("ai-genai", "Generative AI - Prompting and Structured Output",
     "Prompt engineering techniques: clear role and task instructions, few-shot examples, chain-of-thought (asking the model to reason step by step), "
     "and explicit output formats. Structured outputs force the model to return valid JSON that matches a schema, which downstream code can parse safely. "
     "Hallucination is when a model states plausible but false information; grounding answers in retrieved documents, asking for citations and validating outputs reduce it. "
     "Guardrails check inputs and outputs for unsafe content and prompt injection."),
    ("ai-genai", "Generative AI - Agents and Tool Use",
     "An AI agent uses an LLM to decide what to do next: it can plan, call tools or APIs, observe the result and continue. "
     "Multi-agent systems split work between specialised agents, for example a router, a tutor and a quiz generator. "
     "LangGraph models an agent workflow as a graph of nodes (steps) and edges (transitions) that share a state object, "
     "making flows such as route -> retrieve -> answer -> validate explicit and testable."),
    ("ai-rag", "RAG - Pipeline",
     "Retrieval-Augmented Generation answers questions using external knowledge. Steps: (1) split documents into chunks, (2) embed each chunk "
     "into a vector, (3) store vectors in a vector database, (4) embed the user question, (5) retrieve the top-k most similar chunks, "
     "(6) put those chunks in the prompt as context and (7) have the LLM answer using only that context, citing sources. "
     "RAG reduces hallucination and lets you update knowledge without retraining."),
    ("ai-rag", "RAG - Chunking, Hybrid Search and Reranking",
     "Chunk size is a trade-off: small chunks are precise but lose context, large chunks keep context but add noise; overlap between chunks "
     "preserves boundaries. Hybrid search combines keyword search (BM25 or TF-IDF) with dense vector search so exact terms and semantic "
     "meaning both count. A reranker re-scores the retrieved candidates with a stronger model before they go into the prompt. "
     "Evaluate with retrieval metrics (recall at k) and answer metrics (faithfulness, relevance)."),
]
