from web3 import Web3


def other(text="hello"):
    return Web3().eth.get_block(text)
