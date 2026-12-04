from web3 import Web3


def demo(text="hello"):
    return Web3().eth.get_block(text)


if __name__ == "__main__":
    demo()
