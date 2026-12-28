FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

RUN mkdir -m 0755 /opt/veriloop
COPY --chmod=0444 veriloop/_worker.py /opt/veriloop/_worker.py
USER 65532:65532
ENTRYPOINT ["/usr/bin/env", "-i", "/usr/local/bin/python", "-I", "-S", "-B", "/opt/veriloop/_worker.py"]
