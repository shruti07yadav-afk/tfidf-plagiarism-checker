# TF-IDF & Cosine Similarity Plagiarism Checker

An explainable web application for detecting textual overlap between documents using TF-IDF vectorization, L2 normalization, and cosine similarity with term-level dot-product attribution, built in Python and Streamlit.

**Live Demo:** [Open Streamlit App](https://tfidf-plagiarism-checker-ns2yeblrjc8y6a6zxxzzvp.streamlit.app/)

## Features
- **Preset & Custom Comparisons:** Evaluate built-in high-, moderate-, and low-similarity examples or paste custom reference and suspect text.
- **Risk Classification:** Categorizes textual overlap with color-coded warnings based on similarity thresholds:
  - **High Similarity:** ≥ 75%
  - **Moderate Similarity:** 40% – 74.9%
  - **Low Similarity:** < 40%
- **Transparent Term Attribution:** Decomposes the cosine similarity dot product to rank and display the exact shared terms driving the final score.
- **Purely Statistical NLP:** Fast, deterministic, and fully interpretable—no black-box models or external API keys required.

## Algorithm
1. **Text Preprocessing:** Lowercase both input documents, tokenize into terms, and filter out punctuation and English stop words.
2. **TF-IDF Vectorization:** Represent the reference document $D_1$ and suspect document $D_2$ over the shared vocabulary $V$ using `scikit-learn`'s smoothed IDF weighting:
   $$\text{TF-IDF}(i, d) = \text{TF}(i, d) \times \left(\ln\!\left(\frac{1 + N}{1 + \text{df}(i)}\right) + 1\right)$$
3. **L2 Normalization:** Scale both vectors to unit Euclidean norm so differences in document length do not distort similarity:
   $$\mathbf{u} = \frac{\mathbf{v}_1}{\Vert{}\mathbf{v}_1\Vert{}_2}, \qquad \mathbf{v} = \frac{\mathbf{v}_2}{\Vert{}\mathbf{v}_2\Vert{}_2}$$
4. **Cosine Similarity:** Compute the inner product of the normalized vectors to obtain a similarity score in $[0, 1]$ (displayed as $0\text{–}100\%$):
   $$\text{Similarity}(D_1, D_2) = \mathbf{u} \cdot \mathbf{v} = \sum_{i=1}^{V} u_i v_i$$
5. **Dot-Product Attribution:** Calculate each shared term's exact contribution $c_i = u_i v_i$ and rank terms in descending order to explain why two texts matched.

## Project Structure
```text
tfidf-plagiarism-checker/
├── app.py
├── requirements.txt
├── .gitignore
├── README.md

