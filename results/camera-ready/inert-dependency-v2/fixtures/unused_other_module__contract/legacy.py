from web3 import Web3


def run(text):
    return Web3().eth.get_block(text)
