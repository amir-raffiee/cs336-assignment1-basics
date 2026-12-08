import logging
import pathlib
import pickle
import re
import regex
from typing  import List, Iterable, Iterator
import copy
from collections import defaultdict
from pdb import set_trace as keyboard

logger = logging.getLogger()

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class Tokenizer():

    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.token2token = defaultdict(dict)
        for i, merge in enumerate(merges):
            self.token2token[merge[0]].update({merge[1]: i})
        if special_tokens:
            special_tokens = sorted(special_tokens, key=lambda x: -len(x))
            self.special_tokens = set(special_tokens)
            new_special_token = set([special_token.encode('utf-8') for special_token in special_tokens]) - set(vocab.values())
            self.special_token_pattern = "|".join(re.escape(special_token) for special_token in special_tokens)
            if len(new_special_token) > 0:
                logger.info(f"new special tokens added as follow {new_special_token}")
                current_vocab_size = len(vocab)
                self.vocab.update({current_vocab_size + i: special_token for i, special_token in enumerate(new_special_token)})
        else:
            self.special_tokens = set()
            self.special_token_pattern = None
        
        self.token2id = {v: k for k, v in self.vocab.items()}
    
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        
        with open(vocab_filepath, 'rb') as file:
            vocab = pickle.load(file)

        with open(merges_filepath, 'rb') as file:
            merges = pickle.load(file)
        
        return cls(vocab, merges, special_tokens)
    
    def find_merges_to_consider(self, byte_list: List[bytes]) -> List[tuple[int]]:
        pairs_position_in_merges2pair_positions_in_byte_list = defaultdict(list)
        pairs_position_in_merges2pair_positions_in_byte_list_set = defaultdict(set)
        for i, (byte1, byte2) in enumerate(zip(byte_list[:-1], byte_list[1:])):
            position = self.token2token.get(byte1, dict()).get(byte2, -1)
            if position != -1:
                position_in_list_to_be_merged = pairs_position_in_merges2pair_positions_in_byte_list_set.get(position, set())
                if len(position_in_list_to_be_merged.intersection(set([i, i+1]))) == 0:
                    pairs_position_in_merges2pair_positions_in_byte_list[position].append((i, i+1))
                    pairs_position_in_merges2pair_positions_in_byte_list_set[position].update((i, i+1))
        if len(pairs_position_in_merges2pair_positions_in_byte_list) > 0:
            min_position = 1e6
            for k, v in pairs_position_in_merges2pair_positions_in_byte_list.items():
                if k < min_position:
                    min_position = k
                    pair_positions_in_byte_list = v
        else:
            pair_positions_in_byte_list = []
        return pair_positions_in_byte_list

    def update_byte_list(self, byte_list: List[bytes], list_position_merging: List[tuple[int]]) -> List[bytes]:
        for position1, position2 in reversed(list_position_merging):
            byte_list[position1] += byte_list[position2]
            byte_list.pop(position2)
        return byte_list
    
    def tokenize_byte_list(self, byte_list: List[bytes]) -> List[bytes]:
        while True:
            pair_positions_in_byte_list = self.find_merges_to_consider(byte_list) 
            if len(pair_positions_in_byte_list) == 0:
                break
            byte_list = self.update_byte_list(byte_list, pair_positions_in_byte_list)
        return byte_list
    
    def encode(self, text: str) -> list[int]:
        splitted_text = re.split(f"({self.special_token_pattern})", text) if self.special_token_pattern else [text]
        tokenized_text = []
        for split_text in splitted_text:
            if split_text in self.special_tokens:
                tokenized_text.append(split_text.encode('utf-8'))
            else: 
                pre_tokens = regex.finditer(PAT, split_text)
                for pre_token in pre_tokens:
                    byte_list = self.tokenize_byte_list([bytes([byte]) for byte in pre_token.group().encode('utf-8')])
                    tokenized_text.extend(byte_list)
        return [self.token2id[tokens] for tokens in tokenized_text]
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for line in iterable:
            for token in self.encode(line):
                yield token
    
    def decode(self, ids: list[int]) -> str:
        if len(ids) == 0:
            return ""
        tokens = self.vocab[ids[0]]
        for i in range(1, len(ids)):
            tokens += self.vocab[ids[i]]
        return tokens.decode(encoding='utf-8', errors='replace')


if __name__ == '__main__':
    dataset_path = (pathlib.Path(__file__).resolve().parent.parent)/ "data"/ "TinyStoriesV2-GPT4-valid.txt"
    vocab_path = (pathlib.Path(__file__).resolve().parent.parent)/ "TinyStoriesV2_vocab.pkl"
    merges_path = (pathlib.Path(__file__).resolve().parent.parent)/ "TinyStoriesV2_merged_byte_pairs.pkl"
    special_tokens = ["<|endoftext|>"]
    
    tokenizer = Tokenizer.from_files(vocab_path, merges_path, special_tokens)
    # text = ','
    text = 'rabbit and go'
    print(tokenizer.encode(text))
    keyboard()