from collections import defaultdict


class MarkovPagePredictor:
    """
    Order-2 Markov Chain: learns P(next_page | prev_page, curr_page).
    Trained on page_access_seq of all processes before simulation.

    predict() returns:
      - predicted_soon : pages likely needed in next N accesses
      - confidence     : max transition probability
                         >= 0.7 → AI decides eviction
                         <  0.7 → fallback to LRU
    """

    LOOKAHEAD = 5   # how many upcoming pages to predict

    def __init__(self):
        # (prev, curr) → {next_page: count}
        self._counts = defaultdict(lambda: defaultdict(int))

    def train(self, all_sequences):
        for seq in all_sequences:
            for i in range(len(seq) - 2):
                key  = (seq[i], seq[i + 1])
                next_page = seq[i + 2]
                self._counts[key][next_page] += 1

    def predict(self, seq, current_idx):
        predicted_soon = []
        confidence     = 0.0

        # Walk forward LOOKAHEAD steps using the chain
        idx = current_idx
        for _ in range(self.LOOKAHEAD):
            if idx < 2 or idx >= len(seq):
                break

            key   = (seq[idx - 2], seq[idx - 1])
            nexts = self._counts.get(key)
            if not nexts:
                break

            total = sum(nexts.values())
            best_page  = max(nexts, key=nexts.get)
            best_prob  = nexts[best_page] / total

            predicted_soon.append(best_page)
            confidence = max(confidence, best_prob)
            idx += 1

        return predicted_soon, confidence
