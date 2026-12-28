import os
from pathlib import Path
from cs336_basics.tokenizer import Tokenizer
import tracemalloc
import time
import multiprocessing as mp
from pdb import set_trace as keyboard

def find_compression_ratio(dataset_name: str, tokenizer_dataset_name: str, special_tokens=None) -> float:
    dataset_address = Path(os.getcwd())/"data"/ f"{dataset_name}-small-documents.txt"
    with open(dataset_address, 'r') as f:
        text = f.read()
    
    vocab_address = Path(os.getcwd())/ f"{tokenizer_dataset_name}_vocab.pkl"
    merges_address = Path(os.getcwd())/ f"{tokenizer_dataset_name}_merged_byte_pairs.pkl"
    tokenizer = Tokenizer.from_files(vocab_address, merges_address, special_tokens=special_tokens)

    byte_number = len(text.encode("utf-8"))
    start_time = time.perf_counter()
    tokens = tokenizer.encode(text)
    encoding_time = time.perf_counter() - start_time
    tokens_number = len(tokens)
    compression_ratio = byte_number/tokens_number
    encoding_rate = byte_number/encoding_time
    return compression_ratio, encoding_rate 

def transfer_tokenizer(tokenizer):
    global shared_tokenizer
    shared_tokenizer = tokenizer

def encode_file(args):
    file_address, bytes_to_read = args
    with open(file_address, 'rb') as f:
        read_bytes = f.read(bytes_to_read)
        tokens = shared_tokenizer.encode(read_bytes.decode('utf-8'))
    return tokens

if __name__ == "__main__":
    print("TinyStoriesV2 = ", find_compression_ratio("owt", "TinyStoriesV2", ["<|endoftext|>"]))
    print("owt = ", find_compression_ratio("owt", "owt", ["<|endoftext|>"]))
    # tokenizer_dataset_name = "TinyStoriesV2"
    # vocab_address = Path(os.getcwd())/ f"{tokenizer_dataset_name}_vocab.pkl"
    # merges_address = Path(os.getcwd())/ f"{tokenizer_dataset_name}_merged_byte_pairs.pkl"
    # special_tokens = ["<|endoftext|>"]
    # tokenizer = Tokenizer.from_files(vocab_address, merges_address, special_tokens=special_tokens)
    # dataset_address = Path(os.getcwd())/"data"/ f"TinyStoriesV2-GPT4-train.txt"
    # number_bytes_to_read = 3 * 1024**2
    # with mp.Pool(processes=1, initializer=transfer_tokenizer, initargs=(tokenizer,)) as pool:
    #     start_time = time.time()
    #     token, peak = next(iter(pool.imap(encode_file, [(dataset_address, number_bytes_to_read)], chunksize=1)))
    #     total_time = time.time() - start_time
    # print(f'pickling and communication time = {total_time}')
    # # print('after encoding current (MB) = ', current/1024**2)
    # print('during encoding peak (MB) = ', peak/1024**2 * mp.cpu_count())

    keyboard()
    # tracemalloc.start()
    # with open(dataset_address, 'rb') as f:
    #     read_bytes = f.read(number_bytes_to_read)
    #     time_to_read = time.time() - start_time
    #     # current, peak = tracemalloc.get_traced_memory()
    #     # print('after reading current (MB) = ', current/1024**2)
    #     # print('during reading peak (MB) = ', peak/1024**2)
    #     # tracemalloc.reset_peak()
    #     # before_encoding, _ = tracemalloc.get_traced_memory()
    #     start_time = time.time()
    #     tokens = tokenizer.encode(read_bytes.decode('utf-8', errors='replace'))
    #     time_to_encode = time.time() - start_time
    #     # current, peak = tracemalloc.get_traced_memory()
        
    #     print('time took for encoding = ', time_to_encode)
    #     print('time took for reading = ', time_to_read)
        # print(f'token list of size (MB) = {(current - before_encoding)/(1024**2)}, token numbers = {len(tokens)}')
        # print('after encoding current (MB) = ', current/1024**2)
        # print('during encoding peak (MB) = ', peak/1024**2)
