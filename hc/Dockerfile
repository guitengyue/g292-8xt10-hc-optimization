ARG BASE_IMAGE
FROM ${BASE_IMAGE}
COPY patch_hc.py hc_fusion.py hc_up_fusion.py /opt/hc-build/
RUN set -eu; \
    model="$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent / "models/qwen4_exp/nvidia")')"; \
    python3 /opt/hc-build/patch_hc.py --source "$model" --output "$model/hyperconnection.py.candidate"; \
    mv "$model/hyperconnection.py.candidate" "$model/hyperconnection.py"; \
    cp /opt/hc-build/hc_fusion.py /opt/hc-build/hc_up_fusion.py "$model/"; \
    cd "$model"; \
    printf '%s\n' \
      '170f18989036c97ed47dfff83859ce3f757fc2bfdb55ccd13973a260f67000f3  hyperconnection.py' \
      '81f7497dbd0b110157de0f385a69264651633e066fff7eb71d67a0c301694549  hc_fusion.py' \
      'a77e19d6f3eef6e1d8b9e6f2164abca5ddec2d5db361bfd762e75927ab3d4a56  hc_up_fusion.py' | sha256sum -c -
ENV VLLM_SM75_QWEN38_HC_GEMV=1 G292_HC_FUSION=1
