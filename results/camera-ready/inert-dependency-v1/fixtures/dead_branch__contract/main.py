from web3 import Web3

ENABLE_MODEL = False  # build flag


def demo(text="hello"):
    if ENABLE_MODEL:
        return Web3().eth.get_block(text)
    return "positive"


if __name__ == "__main__":
    demo()
