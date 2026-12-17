from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.ingest import ingest_folder
from rag.chunk import count_tokens, naive_chunk

docs = ingest_folder("data")
arena = [d for d in docs if d.metadata["source"] == "arena-budget-approved.md"][0]
print("Article tokens:", count_tokens(arena.text))

#1) NAIVE fixed size: Blind cut every 300 characters
# print("\n=== NAIVE fixed size(300) ===")
# pieces = naive_chunk(arena.text, 300)
# '''
# repr() is a built-in Python function that returns a string representation of an object,
# making hidden characters (like newlines \n or tabs \t) explicitly visible instead of 
# executing them.
# '''
# print("end of chunk 0 :",  repr(pieces[0][-40:]))
# print("end of chunk 1 :", repr(pieces[1][:40]))

#2) RECURSIVE split: split on natural boundaries (paragraph -> sentence -> word)
# print("\n--- recursive (120 tokens)---")
# splitter = RecursiveCharacterTextSplitter(
#     chunk_size=120,
#     chunk_overlap = 20,
#     length_function = count_tokens,
#     separators = ["\n\n", "\n", ". ", " ", ""],
# )

# for i, piece in enumerate(splitter.split_text(arena.text)):
#     '''

#     [-45:]: Uses string slicing to grab only the last 45 characters of the text chunk so the terminal isn't flooded with walls of text.
     
# 	!r: Applies Python's repr() formatting, which wraps the text in quotes and makes hidden characters visible (for example, showing line breaks as \n instead of actually starting a new line).
#     f"{repr(piece[-45:])}" calls the repr() function explicitly on the sliced string.
#     f"{piece[-45:]!r}" tells the f-string formatter to convert the sliced string using repr() automatically before inserting it.

#     '''
#     print(f"chunk {i} ({count_tokens(piece)} tok) ends:...{piece[-45:]!r}")

#3) OVERLAP: the seam repeats a few words into the next chunk
print("\n--- overlap (word-level, size 25 / overlap 10) ---")
sentence = arena.text.split("\n\n")[0]
overlapper = RecursiveCharacterTextSplitter(
    chunk_size = 25,
    chunk_overlap = 10,
    length_function = count_tokens,
    separators = [" ", ""],
)
op = overlapper.split_text(sentence)
print("op[0]", op[0])
print("chunk 0 ends :", repr(op[0][-45:]))
print("chunk 1 start:", repr(op[1][:45]))
