# RS_CF_Code · Recommender Systems lab code

**Master IAII · Recommender Systems · Pr. Sara QASSIMI · FST Marrakech, Université Cadi Ayyad**

This repository contains the Python code of the Recommender Systems labs: collaborative filtering (user-based and item-based), matrix factorization trained with alternating least squares, matrix factorization and deep models with Keras, and an AutoRec autoencoder. All scripts use the **MovieLens 20M** ratings. Each lab has a step-by-step tutorial (PDF) in this repository.

> **Chapter 6 students:** start with [`Tutorial_MF_ALS_step_by_step.pdf`](Tutorial_MF_ALS_step_by_step.pdf). It explains the course step by step, with worked examples and exercises, and then walks through `MF.py` line by line. To revise with simulators and self-checking exercises, use the interactive course: <https://sara-qassimi.github.io/recsys-chapitre6/>.

---

## Contents

| File | What it does | Chapter | Tutorial |
| --- | --- | --- | --- |
| `preprocess.py` | Renumbers the users and movies of MovieLens 20M from 0 | all | |
| `preprocess_shrink.py` | Keeps the 1,000 most active users and the 200 most rated movies | all | |
| `preprocess2dict.py` | Splits train/test (80/20) and builds the 4 dictionaries | 4, 5, 6 | |
| `preprocess2sparse.py` | Builds sparse matrices `Atrain.npz` / `Atest.npz` | 6 (part 2) | |
| `user2movie.json`, `movie2user.json`, `usermovie2rating.json`, `usermovie2rating_test.json` | The 4 dictionaries, ready to use (see [The dictionaries](#the-dictionaries)) | 4, 5, 6 | |
| `Atrain.npz`, `Atest.npz` | Full MovieLens 20M as sparse matrices (138,493 × 26,744) | 6 (part 2) | |
| `User_User_CF.py` | User-based collaborative filtering | 4 | [User-Based CF](Tutorial_%20Building%20a%20User-Based%20Collaborative%20Filtering%20Recommendation%20System%20(1).pdf) |
| `Item_Item_CF.py` | Item-based collaborative filtering | 5 | [Item-Based CF](Tutorial_%20Building%20a%20Item-Based%20Collaborative%20Filtering%20Recommendation%20System.pdf) |
| **`MF.py`** | **Matrix factorization with ALS, biases and regularization** | **6** | [**MF step by step**](Tutorial_MF_ALS_step_by_step.pdf) |
| `MF_keras.py` | Matrix factorization as a Keras model (embeddings + dot product) | 6 (part 2) | [MF with Keras](Tutorial_%20Building%20a%20MF%20using%20Keras.pdf) |
| `MF_keras_deepL.py` | Deep neural network on user and movie embeddings | 6 (part 2) | [Deep NN RS](Tutorial_%20deep%20neural%20network%20RS.pdf) · [DNN vs MF](Practice_%20DNN%20vs%20MF%20with%20Keras.pdf) |
| `MF_keras_Res.py` | Residual model: MF branch + deep branch | 6 (part 2) | [Residual network](Tutorial_%20Residual%20Network%20Recommendation.pdf) |
| `autorec.py` | AutoRec: autoencoder on the rating matrix | 6 (part 2) | [Autoencoder RS](Tutorial_%20autoencoder%20RS.pdf) |
| `*_recommendations.csv` | Example outputs (top 10 movies for 10 users) | | |
| `Paper-probabilistic-matrix-factorization-Paper.pdf` | Salakhutdinov & Mnih, *Probabilistic Matrix Factorization* (reading) | 6 | |

---

## Quick start

```bash
git clone https://github.com/Sara-Qassimi/RS_CF_Code.git
cd RS_CF_Code
pip install numpy pandas matplotlib scikit-learn scipy sortedcontainers future
python MF.py
```

The four dictionaries are already in the repository, so `MF.py`, `User_User_CF.py` and `Item_Item_CF.py` run directly. `MF.py` takes under a minute (about 2 seconds per epoch, 25 epochs).

The Keras scripts also need `pip install tensorflow` and the CSV produced by `preprocess.py` (see below).

---

## Data pipeline

```mermaid
flowchart LR
    A["rating.csv<br/>MovieLens 20M (Kaggle)"] --> B["preprocess.py"]
    B --> C["edited_rating.csv<br/>ids from 0"]
    C --> D["preprocess_shrink.py"]
    D --> E["very_small_rating.csv<br/>1,000 users × 200 movies"]
    E --> F["preprocess2dict.py"]
    F --> G["4 dictionaries (.json)"]
    G --> H["User_User_CF.py · Item_Item_CF.py · MF.py"]
    C --> I["preprocess2sparse.py"]
    I --> J["Atrain.npz · Atest.npz"]
    J --> K["autorec.py"]
    C --> L["MF_keras*.py"]
```

To rebuild everything from scratch, download `rating.csv` from [MovieLens 20M on Kaggle](https://www.kaggle.com/grouplens/movielens-20m-dataset) into a folder `movielens-20m-dataset/` **next to** this repository (the scripts read `../movielens-20m-dataset/`; the Keras scripts read `../../movielens-20m-dataset/`, adjust the path to your layout). Then run, in this order:

1. `python preprocess.py` makes user ids go from 0 to N−1 and maps the 26,744 movie ids to 0…M−1. It writes `edited_rating.csv`. This step is slow (`df.apply` row by row).
2. `python preprocess_shrink.py` keeps the `n = 1000` users with the most ratings and the `m = 200` movies with the most ratings, renumbers them, and writes `very_small_rating.csv`.
3. `python preprocess2dict.py` shuffles the ratings, keeps 80% for training and 20% for test, and writes the 4 dictionaries.
4. (Part 2 only) `python preprocess2sparse.py` builds the sparse matrices of the **full** dataset.

---

## The dictionaries

Despite their `.json` extension, these four files are **pickle** files: open them with `pickle.load(open(name, 'rb'))`.

| Dictionary | Key → value | Course notation |
| --- | --- | --- |
| `user2movie` | user i → list of the movies rated by i (training) | Ψᵢ |
| `movie2user` | movie j → list of the users who rated j (training) | Ωⱼ |
| `usermovie2rating` | (i, j) → rating (training) | rᵢⱼ for (i, j) ∈ Ω |
| `usermovie2rating_test` | (i, j) → rating (test, never used to learn) | |

Content of the provided files:

| | Value |
| --- | --- |
| Users N | 1,000 |
| Movies M | 200 |
| Training ratings | 133,628 |
| Test ratings | 33,407 |
| Ratings per user (training) | 18 to 169, median 137 |
| Ratings per movie (training) | 400 to 789, median 675 |
| Fraction of the matrix that is known | 83.5% |
| Global average μ (training) | 3.66 |
| Rating values | 0.5 to 5, step 0.5 |

Note that this subset is **dense** (83.5% known) because it keeps the most active users and the most popular movies. Real rating matrices are very sparse: MovieLens 20M has about 0.6% of its cells known.

---

## Matrix factorization with ALS (`MF.py`)

### The model

Each user i has a vector wᵢ and each movie j a vector uⱼ, both of K = 10 numbers, plus a user bias bᵢ, a movie bias cⱼ and the global average μ:

$$\hat{r}_{ij} = w_i^{T}u_j + b_i + c_j + \mu$$

The parameters minimize the squared error on the known ratings plus a penalty λ on their size (λ = `reg` = 20):

$$J=\sum_{(i,j)\in\Omega}\big(r_{ij}-\hat{r}_{ij}\big)^2+\lambda\big(\|W\|_F^2+\|U\|_F^2+\|b\|_2^2+\|c\|_2^2\big)$$

Setting the derivatives to zero gives four update equations. Alternating least squares (ALS) applies them in turn: all the users with the movies fixed, then all the movies with the users fixed. One pass is one epoch.

$$w_i=\Big(\sum_{j\in\Psi_i}u_ju_j^{T}+\lambda I\Big)^{-1}\sum_{j\in\Psi_i}\big(r_{ij}-b_i-c_j-\mu\big)u_j \qquad b_i=\frac{1}{|\Psi_i|+\lambda}\sum_{j\in\Psi_i}\big(r_{ij}-w_i^{T}u_j-c_j-\mu\big)$$

$$u_j=\Big(\sum_{i\in\Omega_j}w_iw_i^{T}+\lambda I\Big)^{-1}\sum_{i\in\Omega_j}\big(r_{ij}-b_i-c_j-\mu\big)w_i \qquad c_j=\frac{1}{|\Omega_j|+\lambda}\sum_{i\in\Omega_j}\big(r_{ij}-w_i^{T}u_j-b_i-\mu\big)$$

### From the formulas to the code

| Line in `MF.py` | Formula |
| --- | --- |
| `matrix = np.eye(K) * reg` | λI |
| `for j in user2movie[i]:` | sum over j ∈ Ψᵢ |
| `matrix += np.outer(U[j], U[j])` | Σ uⱼuⱼᵀ |
| `vector += (r - b[i] - c[j] - mu)*U[j]` | Σ (rᵢⱼ − bᵢ − cⱼ − μ) uⱼ |
| `W[i] = np.linalg.solve(matrix, vector)` | wᵢ, by solving the linear system (no explicit inverse) |
| `bi += (r - W[i].dot(U[j]) - c[j] - mu)` | Σ (rᵢⱼ − wᵢᵀuⱼ − cⱼ − μ) |
| `b[i] = bi / (len(user2movie[i]) + reg)` | divide by \|Ψᵢ\| + λ |
| second loop over `movie2user[j]` | the same for uⱼ and cⱼ |
| `get_loss(d)` | MSE = J / \|Ω\| (without the λ penalty) |

The tutorial [`Tutorial_MF_ALS_step_by_step.pdf`](Tutorial_MF_ALS_step_by_step.pdf) derives these equations step by step and comments every block of the script.

### Expected output

```text
N: 1000 M: 200
...
epoch: 24
epoch duration: 0:00:01.7
train loss: 0.4763
test loss: 0.5364
```

| | Value |
| --- | --- |
| Train MSE after 25 epochs | 0.476 |
| Test MSE after 25 epochs | 0.536 (RMSE ≈ 0.73 star) |
| Time | about 2 s per epoch, under a minute in total |

The script also saves the loss curves to `MF_loss_plot.jpeg` and the top 10 movies of 10 random users to `MF_top_recommendations.csv`. Results change slightly between runs because W and U start random; add `np.random.seed(0)` before `W = np.random.randn(N, K)` to make them reproducible.

### Things to know (used as exercises in the tutorial)

| Where | What happens | Fix |
| --- | --- | --- |
| `top_rated_movies` | Movies the user already rated are included in his top 10 (the rows where "Actual" is not `nan`) | add `if (user_id, movie_id) in usermovie2rating: continue` at the start of the loop |
| predictions | Nothing keeps a prediction inside the rating range: some are above 5 | `np.clip(prediction, 0.5, 5)` |
| end of the script | `plt.show()` is called before `plt.savefig(...)`, so on most systems the saved image is empty | call `plt.savefig(...)` first |
| ALS loop | `bi` and `cj` are computed with the value of `W[i]` (or `U[j]`) from before its update | no fix needed: the next epoch corrects it |
| `.json` files | they are pickle files, not JSON | open them with `pickle.load` in mode `'rb'` |

---

## Other scripts

**`User_User_CF.py` and `Item_Item_CF.py`** (chapters 4 and 5). For each user (or movie), the script finds the K most similar ones (K = 25 neighbours for users, 20 for items) with the Pearson correlation on the ratings they share, keeping only pairs with more than 5 common ratings. A prediction is the user's (or item's) average plus the weighted average of the neighbours' deviations, clipped to [0.5, 5]. The scripts print the train and test MSE and save recommendations to CSV. They are quadratic in the number of users (or items), so they refuse to run on more than 10,000 users (or 2,000 items).

**`MF_keras.py`, `MF_keras_deepL.py`, `MF_keras_Res.py`** (chapter 6, part 2). The same matrix factorization written as a Keras model: an `Embedding` per user and per movie, a dot product, and bias embeddings, trained with SGD on the full MovieLens 20M (ratings minus μ). `MF_keras_deepL.py` replaces the dot product by a dense network on the concatenated embeddings; `MF_keras_Res.py` adds both branches. With recent versions of Keras/TensorFlow, replace `SGD(lr=0.08, momentum=0.9)` by `SGD(learning_rate=0.08, momentum=0.9)`, and the history keys `'mean_squared_error'` / `'val_mean_squared_error'` by `'mse'` / `'val_mse'`.

**`autorec.py`** (chapter 6, part 2). An autoencoder that takes a user's row of the rating matrix (`Atrain.npz`) and reconstructs it; the loss is computed only on the known ratings (masked MSE).

---

## Tutorials in this repository

| Tutorial | Script |
| --- | --- |
| [Matrix Factorization step by step, from the course to MF.py](Tutorial_MF_ALS_step_by_step.pdf) | `MF.py` |
| [Building a User-Based Collaborative Filtering Recommendation System](Tutorial_%20Building%20a%20User-Based%20Collaborative%20Filtering%20Recommendation%20System%20(1).pdf) | `User_User_CF.py` |
| [Building an Item-Based Collaborative Filtering Recommendation System](Tutorial_%20Building%20a%20Item-Based%20Collaborative%20Filtering%20Recommendation%20System.pdf) | `Item_Item_CF.py` |
| [Building a recommendation system using matrix factorization with Keras](Tutorial_%20Building%20a%20MF%20using%20Keras.pdf) | `MF_keras.py` |
| [Deep neural network RS](Tutorial_%20deep%20neural%20network%20RS.pdf) | `MF_keras_deepL.py` |
| [Practice: DNN vs MF with Keras](Practice_%20DNN%20vs%20MF%20with%20Keras.pdf) | `MF_keras.py`, `MF_keras_deepL.py` |
| [Residual Network Recommendation](Tutorial_%20Residual%20Network%20Recommendation.pdf) | `MF_keras_Res.py` |
| [Autoencoder RS](Tutorial_%20autoencoder%20RS.pdf) | `autorec.py` |

---

© Pr. Sara QASSIMI · FST Marrakech, Université Cadi Ayyad · Master IAII
