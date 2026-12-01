FROM deepseek-v4.1-flash-1017-a100-deepinfer:20261115-r9
COPY source/r10-overlay/ /opt/deepinfer/source/r10-overlay/
COPY scripts/install_r10_overlay.py /opt/deepinfer/scripts/install_r10_overlay.py
RUN /opt/r8-venv/bin/python /opt/deepinfer/scripts/install_r10_overlay.py
COPY adapter/host*.py /opt/deepinfer/adapter/
COPY scripts/launch.py /opt/deepinfer/scripts/launch.py
COPY configs/runtime.json /opt/deepinfer/configs/runtime.json
COPY *.sh /opt/deepinfer/
COPY scripts/common.sh scripts/quality_suite.py scripts/cpu_checks.py /opt/deepinfer/scripts/
COPY tests/test_r10*.py tests/test_r8_workflow.py /opt/deepinfer/tests/
COPY LICENSE NOTICE VERSION /opt/deepinfer/
RUN /opt/r8-venv/bin/python -m compileall -q -f /opt/deepinfer/adapter/host*.py /opt/deepinfer/scripts/launch.py
LABEL org.opencontainers.image.title="DeepSeek-Flash 1017 A100 R10 Host KV" deepinfer.release="20261201-R10" deepinfer.base="R9-STABLE" deepinfer.recipe-version="0.2.0"
