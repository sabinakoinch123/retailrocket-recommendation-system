"""Simple recommendation models for RetailRocket Intelligence."""
import heapq
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

EVENT_WEIGHTS = {"view": 1.0, "addtocart": 3.0, "transaction": 5.0}


def normalize_scores(scores):
    """Scale scores to the 0-1 range."""
    if not scores:
        return {}
    values = np.asarray(list(scores.values()), dtype=float)
    low, high = np.nanmin(values), np.nanmax(values)
    if not np.isfinite(low) or not np.isfinite(high):
        return {key: 0.0 for key in scores}
    if high == low:
        return {key: 1.0 for key in scores}
    return {
        key: (float(value) - low) / (high - low)
        for key, value in scores.items()
    }


def build_item_category_map(properties, train_end):
    """Use only category properties known by the end of training."""
    if properties is None or properties.empty:
        return {}
    data = properties.copy()
    data["timestamp"] = pd.to_datetime(
        data["timestamp"], utc=True, errors="coerce"
    )
    data = data[
        (data["property"].astype(str) == "categoryid")
        & (data["timestamp"] <= train_end)
    ]
    if data.empty:
        return {}
    data = data.sort_values("timestamp").drop_duplicates("itemid", keep="last")
    data["category_id"] = pd.to_numeric(data["value"], errors="coerce")
    data = data.dropna(subset=["category_id"])
    return {
        int(row.itemid): int(row.category_id)
        for row in data[["itemid", "category_id"]].itertuples(index=False)
    }


class PopularityRecommender:
    """Recommend items with the highest weighted training interactions."""

    def fit(self, train_events, item_category=None):
        data = train_events.copy()
        data["weight"] = data["event"].map(EVENT_WEIGHTS).fillna(0.0)
        self.item_scores = data.groupby("itemid")["weight"].sum().to_dict()
        self.popular_items = sorted(
            self.item_scores, key=self.item_scores.get, reverse=True
        )
        self.seen = data.groupby("visitorid")["itemid"].apply(set).to_dict()
        self.all_items = list(self.item_scores)
        return self

    def score_items(self, visitor_id):
        return dict(self.item_scores)

    def recommend(self, visitor_id, k=10):
        seen = self.seen.get(int(visitor_id), set())
        return [item for item in self.popular_items if item not in seen][:k]


class ContentBasedRecommender:
    """
    Recommend semantically similar products using OpenAI embeddings.
    The item_embeddings argument is a dictionary: item ID -> embedding vector.
    """

    def fit(
        self,
        train_events,
        item_embeddings=None,
        item_category=None,
        popularity_model=None,
    ):
        self.popularity_model = popularity_model or PopularityRecommender().fit(
            train_events
        )
        self.popular_items = self.popularity_model.popular_items
        self.all_items = list(self.popularity_model.all_items)
        self.seen = train_events.groupby("visitorid")["itemid"].apply(set).to_dict()
        self.user_history = (
            train_events.sort_values("timestamp")
            .groupby("visitorid")["itemid"]
            .apply(list)
            .to_dict()
        )
        self.item_category = {int(item): int(category)
        for item, category in (item_category or {}).items()
         }

        item_embeddings = item_embeddings or {}
        self.item_vectors = {}
        for item, vector in item_embeddings.items():
            vector = np.asarray(vector, dtype=np.float32)
            norm = np.linalg.norm(vector)
            if norm > 0:
                self.item_vectors[int(item)] = vector / norm

        self.embedding_size = (
            len(next(iter(self.item_vectors.values())))
            if self.item_vectors else 0
        )
        return self

    
    def score_items(self, visitor_id):
        visitor_id = int(visitor_id)

        history = self.user_history.get(visitor_id, [])

        if not history:
           return self.popularity_model.score_items(visitor_id)

        # 1. Calculate semantic similarity using embeddings
        history_vectors = [
           self.item_vectors[item]
           for item in history
           if item in self.item_vectors
        ]

        semantic_scores = {}

        if history_vectors:
           user_vector = np.mean(history_vectors, axis=0)
           norm = np.linalg.norm(user_vector)

           if norm > 0:
                user_vector = user_vector / norm

                for item, item_vector in self.item_vectors.items():
                    semantic_scores[item] = float(
                        np.dot(user_vector, item_vector)
                    )

        # 2. Calculate category preferences from user history
        category_counts = defaultdict(float)

        for item in history:
            category = self.item_category.get(int(item))

            if category is not None:
                category_counts[int(category)] += 1.0

        category_scores = {}

        if category_counts:
            max_count = max(category_counts.values())

            for item, category in self.item_category.items():
                category = int(category)

                if category in category_counts:
                    category_scores[int(item)] = (
                        category_counts[category] / max_count
                    )

        # 3. Normalize both scores
        semantic_scores = normalize_scores(semantic_scores)
        category_scores = normalize_scores(category_scores)

        # 4. Combine semantic and category information
        all_items = set(semantic_scores) | set(category_scores)

        combined_scores = {}

        for item in all_items:
            semantic = semantic_scores.get(item, 0.0)
            category = category_scores.get(item, 0.0)

            if semantic_scores and category_scores:
                combined_scores[item] = (
                    0.8 * semantic + 0.2 * category
                )
            elif semantic_scores:
                combined_scores[item] = semantic
            elif category_scores:
                combined_scores[item] = category

        if not combined_scores:
            return self.popularity_model.score_items(visitor_id)

        return combined_scores

    def recommend(self, visitor_id, k=10):
        seen = self.seen.get(int(visitor_id), set())
        scores = self.score_items(visitor_id)
        ranked = sorted(scores, key=scores.get, reverse=True)
        return [item for item in ranked if item not in seen][:k]


class CollaborativeFilteringRecommender:
    """SVD-based collaborative filtering on the weighted visitor-item matrix."""

    def __init__(self, n_components=20, random_state=42):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, train_events, item_category=None):
        data = train_events.copy()
        data["weight"] = data["event"].map(EVENT_WEIGHTS).fillna(0.0)
        grouped = data.groupby(
            ["visitorid", "itemid"], as_index=False
        )["weight"].sum()

        users = grouped["visitorid"].unique()
        items = grouped["itemid"].unique()
        self.user_to_index = {int(user): i for i, user in enumerate(users)}
        self.item_to_index = {int(item): i for i, item in enumerate(items)}
        self.index_to_item = {i: int(item) for item, i in self.item_to_index.items()}

        rows = grouped["visitorid"].map(self.user_to_index).to_numpy()
        cols = grouped["itemid"].map(self.item_to_index).to_numpy()
        values = grouped["weight"].to_numpy(dtype=float)

        self.matrix = csr_matrix(
            (values, (rows, cols)), shape=(len(users), len(items))
        )
        self.seen = data.groupby("visitorid")["itemid"].apply(set).to_dict()
        self.all_items = list(self.item_to_index)
        self.popularity = data.groupby("itemid")["weight"].sum().to_dict()

        max_components = min(self.matrix.shape) - 1
        self.svd = None
        self.user_factors = None
        if max_components >= 1:
            components = min(self.n_components, max_components)
            self.svd = TruncatedSVD(
                n_components=components, random_state=self.random_state
            )
            self.user_factors = self.svd.fit_transform(self.matrix)
        return self

    def score_items(self, visitor_id):
        user_id = int(visitor_id)
        if self.svd is None or user_id not in self.user_to_index:
            return dict(self.popularity)

        user_index = self.user_to_index[user_id]
        scores = self.user_factors[user_index] @ self.svd.components_
        return {
            item: float(scores[index])
            for item, index in self.item_to_index.items()
        }

    def recommend(self, visitor_id, k=10):
        seen = self.seen.get(int(visitor_id), set())
        scores = self.score_items(visitor_id)
        ranked = sorted(scores, key=scores.get, reverse=True)
        return [item for item in ranked if item not in seen][:k]


class HybridRecommender:
    """Combine normalized scores from several recommenders."""

    
    def __init__(self, models, weights):
        self.models = models

        # Keep only valid, positive weights for existing models
        valid_weights = {
            name: max(0.0, float(weights.get(name, 0.0)))
            for name in models
        }

        total = sum(valid_weights.values())

        if total > 0:
            self.weights = {
                name: weight / total
                for name, weight in valid_weights.items()
            }
        elif models:
            self.weights = {
                name: 1.0 / len(models)
                for name in models
            }
        else:
            self.weights = {}

        # Store active models once
        self.active_models = [
            (name, model, self.weights[name])
            for name, model in self.models.items()
            if self.weights.get(name, 0.0) > 0
        ]


    def fit(self, train_events, item_category=None):
        self.seen = train_events.groupby("visitorid")["itemid"].apply(set).to_dict()
        return self

    
    def score_items(self, visitor_id):
        combined = defaultdict(float)

        for name, model, weight in self.active_models:

             # Get scores from each active recommendation model
            scores = model.score_items(int(visitor_id))

            # Normalize scores
            normalized = normalize_scores(scores)

            # Combine weighted scores
            for item, score in normalized.items():
                 combined[int(item)] += weight * score

        return dict(combined)


    
    def recommend(self, visitor_id, k=10):
        visitor_id = int(visitor_id)

        # Get products already interacted with
        seen = self.seen.get(visitor_id, set())

         # Calculate combined hybrid scores
        scores = self.score_items(visitor_id)

        # Remove previously interacted products
        eligible_scores = {
            item: score
            for item, score in scores.items()
            if item not in seen
        }

        # Return only the top K products
        top_items = heapq.nlargest(
            k,
            eligible_scores,
            key=eligible_scores.get
        )

        return top_items



class LTRHybridRecommender:
    """LightGBM LambdaMART reranker using the base models' ranking scores."""

    def __init__(
        self, recommenders=None, candidate_pool_size=30,
        max_train_users=300, random_state=42
    ):
        from lightgbm import LGBMRanker

        self.recommenders = recommenders or {
            "Popularity": PopularityRecommender(),
            "Content": ContentBasedRecommender(),
            "Collaborative": CollaborativeFilteringRecommender(),
        }
        self.candidate_pool_size = candidate_pool_size
        self.max_train_users = max_train_users
        self.random_state = random_state
        self.feature_columns = [
            self._safe_name(name) + "_rank_score"
            for name in self.recommenders
        ]
        self.ranker = LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            random_state=random_state,
            verbosity=-1,
        )
        self.is_trained = False

    @staticmethod
    def _safe_name(name):
        return "".join(
            char if char.isalnum() else "_"
            for char in str(name)
        ).strip("_")

    def _fit_base_models(self, events, item_embeddings, item_category):
        for name, model in self.recommenders.items():
            if isinstance(model, ContentBasedRecommender):
                model.fit(
                    events,
                    item_embeddings=item_embeddings,
                    item_category=item_category,
                    popularity_model=self.recommenders.get("Popularity"),
                )
            else:
                model.fit(events, item_category=item_category)

    def _make_candidates(self, visitor_id):
        by_model = {}
        candidates = set()
        for name, model in self.recommenders.items():
            recs = model.recommend(visitor_id, k=self.candidate_pool_size)
            by_model[name] = list(recs)
            candidates.update(int(item) for item in recs)
        return sorted(candidates), by_model

    
    
    def _make_features(self, visitor_id, candidates, by_model=None):
        rows = []

        # Get actual scores from each base model
        score_maps = {}

        for name, model in self.recommenders.items():
            scores = model.score_items(visitor_id)
            score_maps[name] = normalize_scores(scores)
 
        # Build features for every candidate item
        for item in candidates:
            row = {"itemid": int(item)}

            for name in self.recommenders:
                column = self._safe_name(name) + "_rank_score"

                # Use the actual model score, not recommendation position
                row[column] = score_maps[name].get(int(item), 0.0)

            rows.append(row)

        return pd.DataFrame(
            rows,
            columns=["itemid"] + self.feature_columns
        )

    def fit(
        self, train_events, item_embeddings=None, item_category=None
    ):
        data = train_events.sort_values("timestamp").reset_index(drop=True)
        if len(data) < 20:
            raise ValueError("LTR requires at least 20 training events.")

        split = int(len(data) * 0.80)
        early = data.iloc[:split].copy()
        later = data.iloc[split:].copy()

        # Candidate models see only the earlier part of the training period.
        self._fit_base_models(early, item_embeddings, item_category)
        future_items = later.groupby("visitorid")["itemid"].apply(set)

        users = list(future_items.index)
        rng = np.random.default_rng(self.random_state)
        if len(users) > self.max_train_users:
            users = rng.choice(
                users, self.max_train_users, replace=False
            ).tolist()

        x_parts, y_parts, groups = [], [], []
        for user in users:
            relevant = set(map(int, future_items.get(user, set())))
            candidates, by_model = self._make_candidates(int(user))
            candidates = sorted(set(candidates).union(relevant))
            if len(candidates) < 2:
                continue

            features = self._make_features(int(user), candidates, by_model)
            labels = np.asarray(
                [1 if item in relevant else 0 for item in candidates],
                dtype=np.int32,
            )
            if labels.sum() == 0 or labels.sum() == len(labels):
                continue

            x_parts.append(features[self.feature_columns])
            y_parts.append(labels)
            groups.append(len(features))

        if not x_parts:
            self._fit_base_models(data, item_embeddings, item_category)
            self.seen = data.groupby("visitorid")["itemid"].apply(set).to_dict()
            self.popular_items = self.recommenders["Popularity"].popular_items
            self.is_trained = False
            print("Warning: no usable LTR groups; popularity fallback will be used.")
            return self

        x_train = pd.concat(x_parts, ignore_index=True).fillna(0.0)
        y_train = np.concatenate(y_parts)
        self.ranker.fit(x_train, y_train, group=groups)
        self.is_trained = True

        # Refit base recommenders on the full training period for inference.
        self._fit_base_models(data, item_embeddings, item_category)
        self.seen = data.groupby("visitorid")["itemid"].apply(set).to_dict()
        self.popular_items = self.recommenders["Popularity"].popular_items
        return self

    def recommend(self, visitor_id, k=10):
        seen = self.seen.get(int(visitor_id), set())
        if not self.is_trained:
            return [
                item for item in self.popular_items if item not in seen
            ][:k]

        candidates, by_model = self._make_candidates(int(visitor_id))
        candidates = [item for item in candidates if item not in seen]
        if not candidates:
            return [
                item for item in self.popular_items if item not in seen
            ][:k]

        features = self._make_features(int(visitor_id), candidates, by_model)
        scores = self.ranker.predict(
            features[self.feature_columns].fillna(0.0)
        )
        order = np.argsort(-scores)
        return [int(candidates[i]) for i in order[:k]]
