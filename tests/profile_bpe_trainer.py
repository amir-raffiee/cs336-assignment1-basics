import pathlib
from cs336_basics.bpe_trainer import train_bpe
import pickle
from pdb import set_trace as keyboard
from typing import Dict
import os

def find_longest_token(
    file_name: str
    ):
    with open(file_name, 'rb') as file:
        idx2vocab = pickle.load(file)
    max_legnth = 0
    longest_token = None
    for _, vocab in idx2vocab.items():
        if len(vocab) > max_legnth:
            max_legnth = len(vocab)
            longest_token = vocab
    return longest_token, max_legnth

if __name__ == "__main__":
    dataset_address = (pathlib.Path(__file__).resolve().parent.parent)/ 'data'/ "owt_train.txt"
    vocab_size = 32000
    special_tokens = ["<|endoftext|>"]
    idx2vocab, merged_byte_pairs = train_bpe(dataset_address, vocab_size, special_tokens)

    with open('owt_vocab.pkl', 'wb') as file:
        pickle.dump(idx2vocab, file)
    with open('owt_merged_byte_pairs.pkl', 'wb') as file:
        pickle.dump(merged_byte_pairs, file)
    
    # longest_token, max_legnth = find_longest_token("owt_vocab.pkl")
