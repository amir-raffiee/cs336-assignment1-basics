import os
from pathlib import Path
import re
from pdb import set_trace as keyboard


if __name__ == "__main__":
    dataset_name = "owt_train.txt"#"owt_valid.txt"
    extracted_doc = "owt_train-medium-documents.txt"
    special_tokens = ["<|endoftext|>"]
    bytes_number_to_read = 4096
    pointer_loc = 0
    documents_counter = 0
    total_number_of_documents = 50000
    with open(Path(os.getcwd())/'data'/ dataset_name, 'rb') as f:
        while True:
            f.seek(pointer_loc)
            read_bytes = f.read(bytes_number_to_read)
            found_matches = re.finditer("|".join([re.escape(token) for token in special_tokens]).encode("utf-8"), read_bytes)
            match_loc = None
            for match in found_matches:
                documents_counter += 1
                match_loc = match.end()
                if documents_counter == total_number_of_documents:
                    break
            if match_loc is None:
                pointer_loc += bytes_number_to_read
            else:
                pointer_loc += match_loc
            if documents_counter == total_number_of_documents:
                break
        
        f.seek(0)
        read_documents = f.read(pointer_loc)
    
    with open(Path(os.getcwd())/'data'/ extracted_doc, 'wb') as g:
        g.write(read_documents)