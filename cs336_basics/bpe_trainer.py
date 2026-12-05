import os
import re
import pathlib
import regex
from typing import List, Tuple, BinaryIO, Dict
from collections import Counter, defaultdict
import multiprocessing as mp
from copy import deepcopy, copy

from pdb import set_trace as keyboard

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def chunk_file(
    file: BinaryIO,
    maximum_chunk_number: int,
    special_tokens: List[str]) -> List[Tuple[int]]:

    last_byte = file.seek(0, os.SEEK_END)
    total_number_bytes = file.tell()
    first_byte = file.seek(0)

    assert  maximum_chunk_number > 0, "minimum chunk number should be one"

    if total_number_bytes == 1:
        return [0], [1]

    if total_number_bytes == 0:
        return [], []

    chunk_size = total_number_bytes // maximum_chunk_number

    ## initialize the offset and starting point of chunks and correct them later
    chunk_starting_point = [i * chunk_size for i in range(maximum_chunk_number)]

    min_reading_size = 4096

    for i in range(1, len(chunk_starting_point)):
        current_position = chunk_starting_point[i]
        while True:
            file.seek(current_position)
            read_bytes = file.read(min_reading_size)

            special_token_offest = []
            for token in special_tokens:
                token_position_offeset = read_bytes.find(token.encode('utf-8'))
                if token_position_offeset != -1:
                    special_token_offest.append(token_position_offeset)
            if len(special_token_offest) > 0:
                chunk_starting_point[i] = current_position + min(special_token_offest)
                break
            else:
                current_position += min_reading_size
                if current_position >= total_number_bytes - 1: 
                    chunk_starting_point[i] = total_number_bytes - 1
                    break

    chunk_starting_point = sorted(set(chunk_starting_point))
    if chunk_starting_point[-1] == total_number_bytes - 1:
        chunk_starting_point.pop(-1)
    offset = [chunk_starting_point[i] - chunk_starting_point[i-1] for i in range(1, len(chunk_starting_point))]
    offset.append(total_number_bytes - chunk_starting_point[-1])

    return chunk_starting_point, offset

def pre_tokenize_chunk(
    args
) -> Dict[Tuple[bytes], int]:
    (input_path,
    chunk_starting_point,
    chunk_length,
    special_tokens) = args
    pretoken_counter = Counter()
    with open(input_path, "rb") as file:
        file.seek(chunk_starting_point)
        read_chunk = file.read(chunk_length)
    split_chunks = re.split("|".join([re.escape(special_token) for special_token in special_tokens]).encode('utf-8'), read_chunk)
    split_chunks = [regex.finditer(PAT, split_chunk.decode('utf-8')) for split_chunk in split_chunks]
    for chunk in split_chunks:
        for pretoken in chunk:
            pretoken_in_bytes = pretoken.group().encode('utf-8')
            if len(pretoken_in_bytes) > 1: # making sure that we have a pretoken with more than one bytes as we need byte pairing
                pretoken_counter[tuple(map(lambda x: bytes([x]), pretoken_in_bytes))] += 1
    return pretoken_counter

def create_byte_pairs(
    pretoken_counter: Counter,
) -> Tuple[Dict[bytes, int], Dict[Tuple[bytes, bytes], set[Tuple[bytes]]]]:
    byte_pair_counter = Counter()
    byte_pair_to_pretokens = defaultdict(set)
    for pretokens, count in pretoken_counter.items():
        for i in range(len(pretokens) - 1):
            byte_pair_counter[(pretokens[i], pretokens[i+1])] += count
            byte_pair_to_pretokens[(pretokens[i], pretokens[i+1])].add(pretokens)
    return byte_pair_counter, byte_pair_to_pretokens

def find_most_common_byte_pair(
    byte_pair_counter: Counter,
) -> Tuple[bytes, bytes]:
    max_count = 0
    most_frequent_byte_pairs = list()
    if len(byte_pair_counter) > 0:
        for byte_pairs, count in byte_pair_counter.items():
            if count > max_count:
                most_frequent_byte_pairs = [byte_pairs]
                max_count = count
            elif count == max_count:
                most_frequent_byte_pairs.append(byte_pairs)
        return max(most_frequent_byte_pairs), max_count
    else:
        return None, max_count
        
def update_byte_pair_counter(
    byte_pair_counter: Counter,
    pretoken_counter: Counter,
    byte_pair_to_pretokens: Dict[Tuple[bytes, bytes], List[Tuple[bytes]]],
    pair_to_combine: Tuple[bytes, bytes]
) -> Tuple[Counter, Counter, Dict[Tuple[bytes, bytes], List[Tuple[bytes]]]]:
    impacted_pretokens = copy(byte_pair_to_pretokens[pair_to_combine])
    for pretoken in impacted_pretokens:
        prior_byte_pair_list = [(pretoken[i], pretoken[i+1]) for i in range(len(pretoken)-1)]
        pretoken_count = pretoken_counter[pretoken]
        pointer = 0
        new_pretoken = list()
        while pointer <= len(pretoken)-2:
            if (pretoken[pointer], pretoken[pointer+1]) == pair_to_combine:
                new_pretoken.append(pretoken[pointer] + pretoken[pointer+1])
                pointer += 2
            else:
                new_pretoken.append(pretoken[pointer])
                pointer += 1
        
        if pointer == len(pretoken)-1:
            new_pretoken.append(pretoken[pointer])
        new_pair_byte_list = [(new_pretoken[i], new_pretoken[i+1]) for i in range(len(new_pretoken)-1)]

        for pair in prior_byte_pair_list:
            byte_pair_counter[pair] -= pretoken_count
        for pair in set(prior_byte_pair_list):
            byte_pair_to_pretokens[pair].discard(pretoken)
            if byte_pair_counter[pair] == 0:
                del byte_pair_counter[pair]
        for pair in new_pair_byte_list:
            byte_pair_to_pretokens[pair].add(tuple(new_pretoken))
            byte_pair_counter[pair] += pretoken_count
        pretoken_counter[tuple(new_pretoken)] = pretoken_count
        del pretoken_counter[pretoken]
    return byte_pair_counter, pretoken_counter, byte_pair_to_pretokens

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    ## initialize the vocab
    vocab = [bytes([i]) for i in range(256)] + [token.encode('utf-8') for token in special_tokens]

    maximum_chunk_number = mp.cpu_count()
    pretoken_counter = Counter()
    merged_byte_pairs = list()

    with open(input_path, "rb") as file:
        chunk_starting_positions, offsets = chunk_file(file, maximum_chunk_number, special_tokens)
    
    tasks = ((input_path, chunk_starting_position, offset, special_tokens) for chunk_starting_position, offset in zip(chunk_starting_positions, offsets))

    with mp.Pool() as pool:
        for chunk_pretoken_counter in pool.imap_unordered(pre_tokenize_chunk, tasks, chunksize=1):
            pretoken_counter.update(chunk_pretoken_counter)
    
    byte_pair_counter, byte_pair_to_pretokens = create_byte_pairs(pretoken_counter)
    while len(vocab) < vocab_size:
        pair_to_combine, max_count = find_most_common_byte_pair(byte_pair_counter)
        if max_count == 0:
            break
        merged_byte_pairs.append(pair_to_combine)
        vocab.append(pair_to_combine[0] + pair_to_combine[1])
        byte_pair_counter, pretoken_counter, byte_pair_to_pretokens = update_byte_pair_counter(byte_pair_counter, pretoken_counter, byte_pair_to_pretokens, pair_to_combine)

    return {i: token for i, token in enumerate(vocab)}, merged_byte_pairs


if __name__ == "__main__":
    dataset_address = (pathlib.Path(__file__).resolve().parent.parent)/ 'data'/ "TinyStoriesV2-GPT4-valid.txt"
    vocab_size = 3000
    special_tokens = ["<|endoftext|>"]
    train_bpe(dataset_address, vocab_size, special_tokens)