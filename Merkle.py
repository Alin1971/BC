import hashlib


def getHash(data):
    return hashlib.sha256(data.encode()).hexdigest()


def build_merkle_tree(transactions):
    current = []

    # hash each tx
    for tx in transactions:
        h = getHash(tx)
        current.append(h)

    # print hash
    for h in current:
        print(h)

    while len(current) > 1:
        # if odd number on element in current level, duplicate the last element to make it even
        if len(current) % 2 != 0:
            current.append(current[-1])

        nextLevel = []

        # combine two element to make parent
        i = 0
        while i < len(current):
            left = current[i]
            right = current[i + 1]
            parent = getHash(left + right)
            nextLevel.append(parent)
            i += 2

        # next level is now current level
        current = nextLevel

    # return the root
    return current[0]


def get_merkle_proof(transactions, targetIndex):
    current = []
    proof = []
    index = targetIndex

    for tx in transactions:
        h = getHash(tx)
        current.append(h)

    while len(current) > 1:
        if len(current) % 2 != 0:
            current.append(current[-1])

        i = 0
        nextLevel = []
        while i < len(current):
            left = current[i]
            right = current[i + 1]
            parent = getHash(left + right)
            nextLevel.append(parent)
            i += 2

        if index % 2 == 0:
            sibling = index + 1
            direction = "right"
        else:
            sibling = index - 1
            direction = "left"

        proof.append((current[sibling], direction))
        index = index // 2
        current = nextLevel

    return proof


def verify_transaction(tx, proof, root):
    current_hash = getHash(tx)

    for sibling, direction in proof:
        if direction == "right":
            current_hash = getHash(current_hash + sibling)
        else:
            current_hash = getHash(sibling + current_hash)

    return current_hash == root


if __name__ == "__main__":
    transactions = [
        "Alice pays Bob 5 BTC",
        "Bob pays Charlie 2 BTC",
        "Charlie pays Dave 1 BTC",
        "Dave pays Eve 0.5 BTC",
    ]

    merkle_root = build_merkle_tree(transactions)
    print("root: ", merkle_root)
    print("-" * 15)

    proof = get_merkle_proof(transactions, 2)
    print(proof)

    print("-" * 15)
    # transactions[2] = "Charlie pays Dave 0.5 BTC"
    is_valid = verify_transaction(transactions[2], proof, merkle_root)
    print("result: ", is_valid)