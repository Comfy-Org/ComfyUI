"""Bounded prompt lookup for greedy Qwen4 decoding."""


class Qwen4SuffixDrafter:
    """Index committed tokens only. The caller owns one instance per generation.

    A cold lookup first has to predict a complete run of baseline tokens in
    shadow. Time a verify window separately before allowing any proposals.
    Subsequent samples count only tokens actually emitted by the verifier.
    """

    def __init__(self, prompt=(), *, k=3, min_match_len=4, max_match_len=8, capacity=4096):
        if not 2 <= min_match_len <= max_match_len <= 8:
            raise ValueError("Expected 2 <= min_match_len <= max_match_len <= 8")
        if k < 1 or capacity <= max_match_len:
            raise ValueError("Expected positive k and capacity greater than max_match_len")
        self.k = k
        self.capacity = capacity
        self.min_match_len = min_match_len
        self.max_match_len = max_match_len
        self.rates = {}
        self.hit_rate = 0.0
        self._shadow = []
        self._hits = 0
        self._cooldown = 0
        self._tokens = [0] * capacity
        self._end = 0
        self._latest = {}
        self.extend(prompt[-capacity:])

    def _slice(self, start, length):
        i = start % self.capacity
        tail = self._tokens[i:i + length]
        if len(tail) < length:
            tail += self._tokens[:length - len(tail)]
        return tail

    def extend(self, tokens):
        for token in tokens:
            end = self._end
            oldest = end - self.capacity
            for n in range(self.min_match_len, min(end, self.max_match_len) + 1):
                if oldest >= 0:
                    key = tuple(self._slice(oldest, n))
                    if self._latest.get(key) == oldest + n:
                        del self._latest[key]
                # Index only occurrences with at least one known successor.
                self._latest[tuple(self._slice(end - n, n))] = end
            self._tokens[end % self.capacity] = int(token)
            self._end += 1

    def lookup(self):
        """Return match length and continuation, longest first, newest on ties."""
        for n in range(min(self.max_match_len, self._end), self.min_match_len - 1, -1):
            pos = self._latest.get(tuple(self._slice(self._end - n, n)))
            if pos is not None:
                period = self._end - pos
                run = self._slice(pos, min(period, self.k))
                # Overlapping matches can continue the same short period.
                return n, (run * ((self.k + period - 1) // period))[:self.k]
        return 0, []

    def record(self, source, emitted, step_ms):
        if step_ms <= 0 or emitted <= 0:
            return
        rate = emitted / step_ms
        self.rates[source] = 0.75 * self.rates.get(source, rate) + 0.25 * rate

    def propose(self, baseline="decode"):
        rate = self.rates.get("suffix", self.rates.get("shadow", 0.0))
        if self._cooldown or baseline not in self.rates or rate <= self.rates[baseline]:
            return []
        if "shadow" in self.rates and self.hit_rate < 0.5:
            return []
        return self.lookup()[1]

    @property
    def verify_k(self):
        # The verifier accepts up to eight rows including the current token.
        return min(self.k, 7)

    def needs_calibration(self, baseline):
        return ("shadow" not in self.rates and "suffix" not in self.rates and baseline in self.rates
                and self._hits >= self.verify_k and self.lookup()[0] > 0)

    def observe(self, source, tokens, step_ms, *, accepted=0):
        """Track next-token hits even when the baseline wins the cost comparison."""
        if source == "calibration":
            # The numerator comes from observed correct baseline predictions,
            # the denominator from the measured cost of a window of this width.
            self.record("shadow", min(self._hits, self.verify_k), step_ms)
        else:
            self.record(source, len(tokens), step_ms)
        for token in tokens:
            if not self._shadow:
                self._shadow = self.lookup()[1]
                self._shadow.reverse()
            hit = bool(self._shadow) and self._shadow.pop() == token
            self.hit_rate = 0.75 * self.hit_rate + 0.25 * hit
            if not hit:
                self._shadow.clear()
                self._hits = 0
            else:
                self._hits += 1
            self._cooldown = max(0, self._cooldown - 1)
            self.extend([token])
        if source == "suffix" and accepted < self.verify_k:
            self._shadow.clear()
            self._cooldown = max(8, self.verify_k)
            self._hits = 0
