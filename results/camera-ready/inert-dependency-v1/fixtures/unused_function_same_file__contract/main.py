from web3 import Web3


def unused(text):
    return Web3().eth.get_block(text)


def demo(text="hello"):
    return "positive"


if __name__ == "__main__":
    demo()
