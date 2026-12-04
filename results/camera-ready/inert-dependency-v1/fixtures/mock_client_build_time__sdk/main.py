from openai import OpenAI

USE_MOCK = True  # set by the build configuration


def _real(text):
    return OpenAI().responses.create(model="demo", input=text)


def _mock(text):
    return "positive"


def demo(text="hello"):
    backend = _mock if USE_MOCK else _real
    return backend(text)


if __name__ == "__main__":
    demo()
