ARG BASE=vllm/vllm-openai@sha256:81ec2fad27c37c86ad0cc6bec1ba667d84a249eb837cbdc22ea6066a323138a4
FROM ${BASE} AS compiler
COPY csrc/ /tmp/csrc/
RUN nvcc -I/usr/local/lib/python3.14/dist-packages/torch/include --expt-relaxed-constexpr \
    -O3 -std=c++17 -arch=sm_121a -Xcompiler -fPIC --shared \
    -I/tmp/csrc/quantization/marlin -I/tmp/csrc -o /tmp/libstripe54.so \
    /tmp/csrc/quantization/marlin/stripe54.cu
COPY roce_1shot/roce_1shot_verbs.cpp /tmp/dual.cpp
RUN g++ -std=c++17 -O3 -Wall -fPIC -shared /tmp/dual.cpp -o /tmp/libroce_dual.so -libverbs -lpthread

FROM ${BASE}
COPY --from=compiler /tmp/libstripe54.so /opt/libstripe54.so
COPY --from=compiler /tmp/libroce_dual.so /opt/flash-syslib/libroce_1shot_verbs.so
COPY vllm/ /usr/local/lib/python3.14/dist-packages/vllm/
COPY scheduler/ /opt/r3/
COPY licenses/ /opt/glm54/licenses/
COPY NOTICE LICENSE /opt/glm54/
ENV PYTHONPATH=/opt/r3:/usr/local/lib/python3.14/dist-packages
RUN python3 -c "import ctypes as c; assert c.CDLL('/opt/libstripe54.so').run_stripe; x=c.CDLL('/opt/flash-syslib/libroce_1shot_verbs.so'); assert hasattr(x,'roce_dual_create') and (x.roce_ar_world(),x.roce_ar_rails())==(8,2)"
LABEL org.opencontainers.image.title="GLM-5.4 TP8 DCP8 FP8 DS MLA"
