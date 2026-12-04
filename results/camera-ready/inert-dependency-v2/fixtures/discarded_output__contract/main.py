from web3 import Web3


def demo(text="hello"):
    Web3().eth.get_block(text)
    return "positive"


if __name__ == "__main__":
    demo()
