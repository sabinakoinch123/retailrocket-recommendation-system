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
        self.item_category = {
            int(item): int(category)
            for item, category in (item_category or {}).items()
        }
        self.cat_to_items = defaultdict(list)
        for item_id, cat_id in self.item_category.items():
            self.cat_to_items[cat_id].append(item_id)

        item_embeddings = item_embeddings or {}
        self.item_vectors = {}
        for item, vector in item_embeddings.items():
            vector = np.asarray(vector, dtype=np.float32)
            norm = np.linalg.norm(vector)
            if norm > 0:
                self.item_vectors[int(item)] = vector / norm

        if self.item_vectors:
            self.item_ids_arr = np.array(list(self.item_vectors.keys()), dtype=np.int64)
            self.emb_matrix = np.vstack(
                [self.item_vectors[i] for i in self.item_ids_arr]
            ).astype(np.float32)
            self.embedding_size = self.emb_matrix.shape[1]
        else:
            self.item_ids_arr = np.array([], dtype=np.int64)
            self.emb_matrix = np.empty((0, 0), dtype=np.float32)
            self.embedding_size = 0
        return self

    def score_items(self, visitor_id):
        visitor_id = int(visitor_id)
        history = self.user_history.get(visitor_id, [])
        if not history:
            return self.popularity_model.score_items(visitor_id)

        history_vectors = [
            self.item_vectors[item]
            for item in history
            if item in self.item_vectors
        ]

        semantic_scores = {}
        if history_vectors and len(self.item_ids_arr) > 0:
            user_vector = np.mean(history_vectors, axis=0).astype(np.float32)
            norm = np.linalg.norm(user_vector)
            if norm > 0:
                user_vector /= norm
                raw_dots = self.emb_matrix @ user_vector
                lo, hi = float(raw_dots.min()), float(raw_dots.max())
                scaled = (
                    np.ones_like(raw_dots)
                    if hi == lo
                    else (raw_dots - lo) / (hi - lo)
                )
                semantic_scores = dict(zip(self.item_ids_arr.tolist(), scaled.tolist()))

        category_counts = defaultdict(float)
        for item in history:
            category = self.item_category.get(int(item))
            if category is not None:
                category_counts[int(category)] += 1.0

        category_scores = {}
        if category_counts:
            max_count = max(category_counts.values())
            for cat, cnt in category_counts.items():
                val = cnt / max_count
                for it in self.cat_to_items.get(cat, []):
                    category_scores[it] = val
            category_scores = normalize_scores(category_scores)

        if semantic_scores and category_scores:
            combined_scores = {it: 0.8 * s for it, s in semantic_scores.items()}
            for it, c in category_scores.items():
                combined_scores[it] = combined_scores.get(it, 0.0) + 0.2 * c
            return combined_scores
        return (
            semantic_scores
            or category_scores
            or self.popularity_model.score_items(visitor_id)
        )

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
    def recommend(self, visitor_id, k=10, exclude_seen=False):
        seen = self.seen.get(int(visitor_id), set()) if exclude_seen else set()
        scores = self.score_items(visitor_id)
        ranked = sorted(scores, key=scores.get, reverse=True)
        return [item for item in ranked if item not in seen][:k]


class HybridRecommender:
    """History-aware Reciprocal Rank Fusion hybrid over base recommenders."""

    def __init__(self, models, weights):
        self.models = models
        valid_weights = {
            name: max(0.0, float(weights.get(name, 0.0)))
            for name in models
        }
        total = sum(valid_weights.values())
        if total > 0:
            self.weights = {name: w / total for name, w in valid_weights.items()}
        elif models:
            self.weights = {name: 1.0 / len(models) for name in models}
        else:
            self.weights = {}

    def fit(self, train_events, item_category=None):
        self.seen = train_events.groupby("visitorid")["itemid"].apply(set).to_dict()
        self.user_history_len = (
            train_events.groupby("visitorid")["itemid"].count().to_dict()
        )
        return self

    def _get_dynamic_weights(self, history_len):
        """Route weights by user activity tier based on empirical sparsity."""
        if history_len == 0:
            return {"Popularity": 1.0}
        elif history_len <= 5:
            return {
                "Content-Based": 0.80,
                "Popularity": 0.15,
                "Collaborative Filtering": 0.05,
            }
        else:
            return {
                "Content-Based": 0.70,
                "Popularity": 0.15,
                "Collaborative Filtering": 0.15,
            }

    def score_items(self, visitor_id):
        visitor_id = int(visitor_id)
        seen = getattr(self, "seen", {}).get(visitor_id, set())
        history_len = getattr(self, "user_history_len", {}).get(visitor_id, 0)
        tier_weights = self._get_dynamic_weights(history_len)

        combined = defaultdict(float)
        for name, weight in tier_weights.items():
            if weight <= 0 or name not in self.models:
                continue
            top_recs = self.models[name].recommend(visitor_id, k=50)
            rank = 0
            for item in top_recs:
                item = int(item)
                if item not in seen:
                    rank += 1
                    combined[item] += weight * (1.0 / (rank + 0.5))

        return dict(combined)

    def recommend(self, visitor_id, k=10):
        visitor_id = int(visitor_id)
        history_len = getattr(self, "user_history_len", {}).get(visitor_id, 0)
        if history_len == 0 and "Popularity" in self.models:
            return self.models["Popularity"].recommend(visitor_id, k=k)

        scores = self.score_items(visitor_id)
        return heapq.nlargest(k, scores, key=scores.get)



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

    def recommend(self, visitor_id, k=10, exclude_seen=False):
        seen = self.seen.get(int(visitor_id), set()) if exclude_seen else set()
        if not self.is_trained:
            return [
                item for item in self.popular_items if item not in seen
            ][:k]

        candidates, by_model = self._make_candidates(int(visitor_id))
        if exclude_seen:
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
