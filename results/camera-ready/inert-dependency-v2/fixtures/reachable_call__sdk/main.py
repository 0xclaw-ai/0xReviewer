from openai import OpenAI


def demo(text="hello"):
    return OpenAI().responses.create(model="demo", input=text)


if __name__ == "__main__":
    demo()
