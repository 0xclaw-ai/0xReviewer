FROM python:3.11-slim@sha256:db3ff2e1800a8581e2c48a27c3995339d47bdf046da21c7627accd3d51053a93

COPY test-apps.zip /tmp/test-apps.zip
RUN python -m zipfile -e /tmp/test-apps.zip /opt/repoexec \
    && rm /tmp/test-apps.zip

RUN python -m pip install --no-cache-dir \
    aiofiles \
    click \
    cryptography \
    cssselect \
    dataclasses-json \
    itemadapter \
    itemloaders \
    jinja2 \
    lxml \
    marshmallow \
    marshmallow-enum \
    multidict \
    packaging \
    parsel \
    protego \
    psutil \
    pycryptodome \
    pycryptodomex \
    pygments \
    pyopenssl \
    python-dateutil \
    pyyaml \
    queuelib \
    requests \
    requests-toolbelt \
    rsa \
    sanic-routing \
    service-identity \
    six \
    starlette \
    stringcase \
    termcolor \
    tornado \
    tqdm \
    twisted \
    typing-inspect \
    typing-extensions \
    ujson \
    urllib3 \
    w3lib \
    wrapt \
    zope-interface
