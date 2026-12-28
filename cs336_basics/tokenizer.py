import logging
import pathlib
import pickle
import re
import regex
from typing  import List, Iterable, Iterator
import copy
from collections import defaultdict
import os
import multiprocessing as mp
import math
from collections import deque
import numpy as np
from pathlib import Path
from pdb import set_trace as keyboard
from tqdm import tqdm

logger = logging.getLogger()
CHUNK_SIZE = 10 * 1024**2

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def worker_initializer(tokenizer):
        global worker_tokenizer
        worker_tokenizer = tokenizer

def encode_each_chunk(args):
    path, pointer, length, output_format = args
    with open(path, 'rb') as file:
        file.seek(pointer)
        bytes_read = file.read(length)
        tokens = worker_tokenizer.encode(bytes_read.decode('utf-8'))
    if output_format == 'uint16':
        tokens = np.array(tokens, dtype=np.uint16)
    return tokens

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
    
    def chunk_object(self, iterable, chunk_size, file_address, output_format=None):
        iterable.seek(0, os.SEEK_END)
        total_number_of_bytes = iterable.tell()
        iterable.seek(0)
        chunk_number = math.ceil(total_number_of_bytes / chunk_size)
        initial_chunk_loc = [i*chunk_size for i in range(chunk_number)]
        final_chunk_loc = [0]
        bytes_to_read = 4000
        special_tokens = [special_token.encode('utf-8') for special_token in self.special_tokens]
        for i in range(1, chunk_number):
            pointer = initial_chunk_loc[i]
            found_special_locs = []
            while True:
                iterable.seek(pointer)
                byte_read = iterable.read(bytes_to_read)
                for special_token in special_tokens:
                    special_token_loc = byte_read.find(special_token)
                    if special_token_loc != -1:
                        found_special_locs.append(special_token_loc)
                if len(found_special_locs) > 0:
                    loc = min(found_special_locs)
                    if loc + pointer != final_chunk_loc[-1]:
                        final_chunk_loc.append(loc + pointer)
                    break
                else:
                    pointer += bytes_to_read
                    if pointer >= total_number_of_bytes - 1:
                        break
            if pointer >= total_number_of_bytes - 1:
                break
        
        offset = [pointer_2 - pointer_1 for pointer_1, pointer_2 in zip(final_chunk_loc[:-1], final_chunk_loc[1:])]
        offset.append(total_number_of_bytes - final_chunk_loc[-1])
        return [(file_address, pointer, length, output_format) for pointer, length in zip(final_chunk_loc, offset)]
    
    def encode_large_file(self, iterable):
        file_address = Path(iterable.name)
        if iterable.mode == 'r':
            iterable = iterable.buffer
        final_file_name = file_address.parent/f"{file_address.name[:-4]}.bin"
        pointer_offset = self.chunk_object(iterable, CHUNK_SIZE, file_address, output_format='uint16')
        num_workers = mp.cpu_count()
        max_number_of_items_in_queue = 2 * num_workers
        queue = deque()
        with tqdm(total=len(pointer_offset)) as pbar:
            with open(final_file_name, 'wb') as file:
                with mp.Pool(processes=num_workers, initializer=worker_initializer, initargs=(self, )) as pool:
                    for chunk in pointer_offset:
                        if len(queue) >= max_number_of_items_in_queue:
                            results = queue.popleft().get()
                            results.tofile(file)
                            pbar.update(1)
                            
                        queue.append(pool.apply_async(encode_each_chunk, (chunk,)))
                    for asyncresults in queue:
                        results = asyncresults.get()
                        results.tofile(file)
                        pbar.update(1)
                

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        file_address = iterable.name
        if iterable.mode == 'r':
            iterable = iterable.buffer
         
        pointer_offset = self.chunk_object(iterable, CHUNK_SIZE, file_address)
        num_workers = mp.cpu_count()
        max_number_of_items_in_queue = 2 * num_workers
        queue = deque()
        with mp.Pool(processes=num_workers, initializer=worker_initializer, initargs=(self, )) as pool:
            for chunk in pointer_offset:
                if len(queue) >= max_number_of_items_in_queue:
                    results = queue.popleft().get()
                    for token in results:
                        yield token
                queue.append(pool.apply_async(encode_each_chunk, (chunk,)))
            for asyncresults in queue:
                results = asyncresults.get()
                for token in results:
                    yield token
            # for results in pool.imap(encode_each_chunk, pointer_offset):
            #     for token in results:
            #         yield token

            # for line in iterable:
            #     for token in self.encode(line):
            #         yield token
    
    def decode(self, ids: list[int]) -> str:
        if len(ids) == 0:
            return ""
        tokens = self.vocab[ids[0]]
        for i in range(1, len(ids)):
            tokens += self.vocab[ids[i]]
        return tokens.decode(encoding='utf-8', errors='replace')


if __name__ == '__main__':
    dataset_path = (pathlib.Path(__file__).resolve().parent.parent)/ "data"/ "TinyStoriesV2-GPT4-train.txt"
    vocab_path = (pathlib.Path(__file__).resolve().parent.parent)/ "TinyStoriesV2_vocab.pkl"
    merges_path = (pathlib.Path(__file__).resolve().parent.parent)/ "TinyStoriesV2_merged_byte_pairs.pkl"
    special_tokens = ["<|endoftext|>"]

    tokenizer = Tokenizer.from_files(vocab_path, merges_path, special_tokens)
    
    with open(dataset_path, 'r') as f:
        tokenizer.encode_large_file(f)