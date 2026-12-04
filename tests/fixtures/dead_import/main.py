import fakedep  # imported but never used -> dead import


def go():
    print("hello, no dependency call here")


if __name__ == "__main__":
    go()
