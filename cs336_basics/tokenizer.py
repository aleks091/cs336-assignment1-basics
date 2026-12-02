import json
import os
import regex as re
from collections.abc import Iterable, Iterator

# GPT-2 pre-tokenization regex pattern
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        """
        Construct a BPE Tokenizer from a given vocabulary, list of merges, and optional special tokens.

        Args:
            vocab (dict[int, bytes]): Mapping from token ID (int) to token bytes (bytes).
            merges (list[tuple[bytes, bytes]]): Ordered list of BPE merge pairs (<token1>, <token2>).
            special_tokens (list[str] | None): Optional list of string special tokens.
        """
        self.vocab: dict[int, bytes] = dict(vocab)
        self.merges: list[tuple[bytes, bytes]] = list(merges)
        self.merge_ranks: dict[tuple[bytes, bytes], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

        # Build inverse vocabulary mapping token bytes -> token ID
        self.inverse_vocab: dict[bytes, int] = {
            token_bytes: token_id for token_id, token_bytes in self.vocab.items()
        }

        # Handle special tokens
        self.special_tokens: list[str] = list(special_tokens) if special_tokens else []
        self.special_token_bytes_map: dict[str, bytes] = {}
        self.special_token_to_id: dict[str, int] = {}

        for st in self.special_tokens:
            st_bytes = st.encode("utf-8")
            self.special_token_bytes_map[st] = st_bytes

            # Append special token to vocabulary if not already present
            if st_bytes in self.inverse_vocab:
                self.special_token_to_id[st] = self.inverse_vocab[st_bytes]
            else:
                new_id = max(self.vocab.keys()) + 1 if self.vocab else 0
                self.vocab[new_id] = st_bytes
                self.inverse_vocab[st_bytes] = new_id
                self.special_token_to_id[st] = new_id

        # Compile special tokens regex for splitting during encoding
        if self.special_tokens:
            sorted_st = sorted(self.special_tokens, key=len, reverse=True)
            escaped_st = [re.escape(st) for st in sorted_st]
            self.special_pattern = re.compile("(" + "|".join(escaped_st) + ")")
        else:
            self.special_pattern = None

        self.compiled_pat = re.compile(PAT)

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        """
        Class method to construct a Tokenizer from serialized vocab and merges files using UTF-8 encoding.
        """
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            raw_vocab = json.load(f)

        vocab: dict[int, bytes] = {}
        for k, v in raw_vocab.items():
            token_id = int(k)
            if isinstance(v, str):
                token_bytes = v.encode("utf-8")
            elif isinstance(v, (list, tuple)):
                token_bytes = bytes(v)
            else:
                token_bytes = bytes(v)
            vocab[token_id] = token_bytes

        merges: list[tuple[bytes, bytes]] = []
        with open(merges_filepath, "r", encoding="utf-8") as f:
            try:
                raw_merges = json.load(f)
                for item in raw_merges:
                    if isinstance(item, (list, tuple)):
                        p1 = item[0].encode("utf-8") if isinstance(item[0], str) else bytes(item[0])
                        p2 = item[1].encode("utf-8") if isinstance(item[1], str) else bytes(item[1])
                        merges.append((p1, p2))
            except json.JSONDecodeError:
                f.seek(0)
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) == 2:
                        merges.append((parts[0].encode("utf-8"), parts[1].encode("utf-8")))

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    def _merge_pre_token(self, tokens: list[bytes]) -> list[bytes]:
        """
        Apply BPE merges to a sequence of single-byte tokens until no more merges apply.
        """
        while len(tokens) > 1:
            min_rank = float("inf")
            best_pair = None

            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < min_rank:
                    min_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == best_pair:
                    new_tokens.append(tokens[i] + tokens[i + 1])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens

        return tokens

    def encode(self, text: str) -> list[int]:
        """
        Encode an input text string into a sequence of integer token IDs.
        """
        if not text:
            return []

        ids: list[int] = []

        if self.special_pattern:
            chunks = self.special_pattern.split(text)
        else:
            chunks = [text]

        for chunk in chunks:
            if not chunk:
                continue

            if chunk in self.special_token_to_id:
                ids.append(self.special_token_to_id[chunk])
            else:
                for match in self.compiled_pat.finditer(chunk):
                    pre_token_str = match.group()
                    pre_token_bytes = pre_token_str.encode("utf-8")
                    token_list = [bytes([b]) for b in pre_token_bytes]
                    merged_tokens = self._merge_pre_token(token_list)
                    for tok in merged_tokens:
                        if tok in self.inverse_vocab:
                            ids.append(self.inverse_vocab[tok])
                        else:
                            for b in tok:
                                ids.append(self.inverse_vocab[bytes([b])])

        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        Given an iterable of strings (e.g., file handle), lazily yield token IDs.
        """
        for chunk in iterable:
            for token_id in self.encode(chunk):
                yield token_id

    def decode(self, ids: list[int]) -> str:
        """
        Decode a sequence of integer token IDs back to a raw text string.
        """
        byte_chunks = []
        for token_id in ids:
            if token_id in self.vocab:
                byte_chunks.append(self.vocab[token_id])
            else:
                raise ValueError(f"Token ID {token_id} not found in vocabulary.")

        raw_bytes = b"".join(byte_chunks)
        return raw_bytes.decode("utf-8", errors="replace")


# --- Verification Test Suite ---
if __name__ == "__main__":
    # Test 1: Handout Example
    vocab = {
        0: b" ",
        1: b"a",
        2: b"c",
        3: b"e",
        4: b"h",
        5: b"t",
        6: b"th",
        7: b" c",
        8: b" a",
        9: b"the",
        10: b" at",
    }
    merges = [(b"t", b"h"), (b" ", b"c"), (b" ", b"a"), (b"th", b"e"), (b" a", b"t")]
    tok = Tokenizer(vocab, merges)

    encoded = tok.encode("the cat ate")
    print("Test 1 - Handout Example Encoding:", encoded)
    assert encoded == [9, 7, 1, 5, 10, 3], f"Expected [9, 7, 1, 5, 10, 3], got {encoded}"

    decoded = tok.decode(encoded)
    print("Test 1 - Decoded Text:", repr(decoded))
    assert decoded == "the cat ate", f"Expected 'the cat ate', got {decoded}"

    # Test 2: Special Tokens
    vocab_spec = {i: bytes([i]) for i in range(256)}
    tok_spec = Tokenizer(vocab_spec, [], special_tokens=["<|endoftext|>"])
    end_id = tok_spec.special_token_to_id["<|endoftext|>"]
    print("Test 2 - Special Token ID:", end_id)
    encoded_spec = tok_spec.encode("hello<|endoftext|>world")
    print("Test 2 - Encoded with Special Token:", encoded_spec)
    assert end_id in encoded_spec, "Special token ID missing!"

    # Test 3: Malformed UTF-8 Handling in Decode
    decoded_invalid = tok_spec.decode([0xFF])
    print("Test 3 - Invalid UTF-8 Decoded:", repr(decoded_invalid))
    assert decoded_invalid == "\ufffd", "Expected Unicode replacement character U+FFFD"

    print("\nAll local verification tests passed successfully!")
