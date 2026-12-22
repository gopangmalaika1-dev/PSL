from pathlib import Path

folder = Path("sign-language-database/PSL_dataset/datasets/words_dataset")

for item in folder.iterdir():
    if item.is_dir():
        print("Folder:", repr(item.name))
        print("UTF-8 bytes:", item.name.encode("utf-8"))
        print("Unicode:", [hex(ord(c)) for c in item.name])
        print("----------------")