import fakedep


def helper():
    # fakedep is really used here, but main.py never imports this module,
    # so it is off the demonstrated path.
    fakedep.run()
